'''
    """
    自定义数据集类，支持任意输入通道数的低分辨率数据 (LR) ,用于前向输出

    参数:
        lr_data (Tensor): 低分辨率数据，形状为 (N, C_in, H, W)，N为样本数量，C_in为输入通道数，H和W为图像高度和宽度。
    
    方法:
        __getitem__(index): 返回指定索引的低分辨率和高分辨率数据
        __len__(): 返回数据集的总长度
    """
'''
import os
from torch.utils import data as data
# from torchvision.transforms.functional import normalize

from collections import defaultdict
import numpy as np
import os.path as osp
import torch.nn.functional as F
import torch
from basicsr.data.data_util import paired_paths_from_folder, paired_paths_from_lmdb, paired_paths_from_meta_info_file,paired_paths_from_meta_info_file_mask
from basicsr.data.transforms import augment, paired_random_crop
from basicsr.utils import FileClient,  img2tensor
from basicsr.utils.matlab_functions import rgb2ycbcr
from basicsr.utils.registry import DATASET_REGISTRY


@DATASET_REGISTRY.register()
class InferDynamicChansDataset:
    def __init__(self, opt):
        self.opt = opt
        self.channel = opt['channel']
        self.lq_folder = opt['dataroot_lq']
        self.paths = defaultdict(list)  
        for channel in self.channel:
            channel_folder = osp.join(self.lq_folder, channel)
            if not osp.exists(channel_folder):
                raise ValueError(f"Not exist: {channel_folder}")

            for root, _, files in os.walk(channel_folder):  
                npy_files = sorted([f for f in files if f.endswith('.npy')])
                full_paths = [osp.join(root, f) for f in npy_files]
                self.paths[channel].extend(full_paths)

        if 'extra_chan' in self.opt and self.opt['extra_chan'] is not None:
            self.extra_chan = self.opt['extra_chan']
            for ex_ch in self.extra_chan:
                ex_folder = osp.join(self.lq_folder, ex_ch)
                if not osp.exists(ex_folder):
                    raise ValueError(f"Not exist: {ex_folder}")

                for root, _, files in os.walk(ex_folder):
                    npy_files = sorted([f for f in files if f.endswith('.npy')])
                    full_paths = [osp.join(root, f) for f in npy_files]
                    self.paths[ex_ch].extend(full_paths)

        # Keep the existing file order while ensuring each channel refers to the same samples.
        reference = None
        for channel in [*self.channel, *self.opt.get('extra_chan', [])]:
            channel_root = osp.join(self.lq_folder, channel)
            names = [osp.relpath(path, channel_root) for path in self.paths[channel]]
            if not names:
                raise ValueError(f"No .npy files found in {channel_root}")
            if reference is None:
                reference = names
            elif names != reference:
                raise ValueError(f"Input filenames or order differ in {channel_root}")


    def __getitem__(self, index):
            scale = self.opt['scale']
            normalize = self.opt['normalize']
            if 'extra_chan' in self.opt and self.opt['extra_chan'] is not None: 
                if 'extra_norm' in self.opt and self.opt['extra_norm'] is not None: 
                    extra_norm = self.opt['extra_norm']
                else:
                    raise ValueError("Error: 'extra_norm' must be provided when 'extra_chan' is specified.")

            lq_list = []
            for channel, norm in zip(self.channel, normalize):
                lq_path = self.paths[channel][index]
                if not os.path.exists(lq_path):
                    raise FileNotFoundError(f"Not exists: {lq_path}")
                data_lq = np.load(lq_path)
                data_lq = data_lq.astype(np.float32)
                data_lq = np.ascontiguousarray(data_lq, dtype=np.float32)
                # normalization
                min_val, max_val = norm
                data_lq = (data_lq - min_val) / (max_val - min_val)
                lq_list.append(data_lq)
            # Load extra_chan data
            if 'extra_chan' in self.opt and self.opt['extra_chan'] is not None:
                for extra_ch, norm in zip(self.extra_chan, extra_norm):
                    extra_path = self.paths[extra_ch][index]
                    data_extra = np.load(extra_path)
                    data_extra = data_extra.astype(np.float32)
                    data_extra = np.ascontiguousarray(data_extra, dtype=np.float32)
                    # normalization
                    min_val, max_val = norm
                    data_extra = (data_extra - min_val) / (max_val - min_val)
                    lq_list.append(data_extra)
            try:
                lq_list = np.stack(lq_list, axis=-1)
            except ValueError:
                # 尺寸不一致时统一裁剪/填充到 32x32
                TARGET_H, TARGET_W = 32, 32
                lq_list_fixed = []
                for data in lq_list:
                    h, w = data.shape
                    new_data = np.zeros((TARGET_H, TARGET_W), dtype=np.float32)
                    crop_h = min(h, TARGET_H)
                    crop_w = min(w, TARGET_W)
                    # 先裁剪到可用大小
                    new_data[:crop_h, :crop_w] = data[:crop_h, :crop_w]

                    # 边缘复制填充
                    # 填充下方
                    if crop_h < TARGET_H:
                        new_data[crop_h:, :crop_w] = np.tile(data[crop_h-1:crop_h, :crop_w], (TARGET_H-crop_h, 1))
                    # 填充右侧
                    if crop_w < TARGET_W:
                        new_data[:, crop_w:] = np.tile(new_data[:, crop_w-1:crop_w], (1, TARGET_W-crop_w))
                    lq_list_fixed.append(new_data)
                lq_list = np.stack(lq_list_fixed, axis=-1)
            if lq_list.ndim == 2:  # 如果变成了二维
                lq_list = np.expand_dims(lq_list, axis=-1)
  
            lq_list = img2tensor(lq_list, bgr2rgb=False, float32=True)

            result = {
                'lq': lq_list,
                'lq_path': lq_path,
            }

            return result

    def __len__(self):
        return len(self.paths[self.channel[0]])
