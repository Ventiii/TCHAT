'''
    """
    自定义数据集类，支持任意输入通道数的低分辨率数据 (LR) 和高分辨率数据 (HR)。

    参数:
        lr_data (Tensor): 低分辨率数据，形状为 (N, C_in, H, W)，N为样本数量，C_in为输入通道数，H和W为图像高度和宽度。
        hr_data (Tensor): 高分辨率数据，形状为 (N, C_out, H, W)，N为样本数量，C_out为输出通道数，H和W为图像高度和宽度。
    
    方法:
        __getitem__(index): 返回指定索引的低分辨率和高分辨率数据
        __len__(): 返回数据集的总长度
    """
'''
import os
from torch.utils import data as data
# from torchvision.transforms.functional import normalize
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
class PairedDynamicChansDataset(data.Dataset):
    """Paired image dataset for image restoration.

    Read LQ (Low Quality, e.g. LR (Low Resolution), blurry, noisy, etc) and GT image pairs.

    There are three modes:
    1. 'lmdb': Use lmdb files.
        If opt['io_backend'] == lmdb.
    2. 'meta_info_file': Use meta information file to generate paths.
        If opt['io_backend'] != lmdb and opt['meta_info_file'] is not None.
    3. 'folder': Scan folders to generate paths.
        The rest.

    Args:
        opt (dict): Config for train datasets. It contains the following keys:
            dataroot_gt (str): Data root path for gt.
            dataroot_lq (str): Data root path for lq.
            meta_info_file (str): Path for meta information file.
            io_backend (dict): IO backend type and other kwarg.
            filename_tmpl (str): Template for each filename. Note that the template excludes the file extension.
                Default: '{}'.
            gt_size (int): Cropped patched size for gt patches.
            use_hflip (bool): Use horizontal flips.
            use_rot (bool): Use rotation (use vertical flip and transposing h and w for implementation).

            scale (bool): Scale, which will be added automatically.
            phase (str): 'train' or 'val'.
    """

    def __init__(self, opt):
        super(PairedDynamicChansDataset, self).__init__()
        self.opt = opt  
        # file client (io backend)
        self.file_client = None
        self.io_backend_opt = opt['io_backend']
        self.mean = opt['mean'] if 'mean' in opt else None
        self.std = opt['std'] if 'std' in opt else None
        self.channel = opt['channel']
        self.gt_folder, self.lq_folder = opt['dataroot_gt'], opt['dataroot_lq']
        if 'filename_tmpl' in opt:
            self.filename_tmpl = opt['filename_tmpl']
        else:
            self.filename_tmpl = '{}'
        self.paths = {}
        if self.io_backend_opt['type'] == 'lmdb':
            self.io_backend_opt['db_paths'] = [self.lq_folder, self.gt_folder]
            self.io_backend_opt['client_keys'] = ['lq', 'gt']
            self.paths = paired_paths_from_lmdb([self.lq_folder, self.gt_folder], ['lq', 'gt'])
        elif 'meta_info_file' in self.opt and self.opt['meta_info_file'] is not None:
            for channel in self.channel:
                lq_fold = osp.join(self.lq_folder, channel)
                gt_fold = osp.join(self.gt_folder, channel)
                self.paths[channel] = paired_paths_from_meta_info_file([lq_fold, gt_fold], ['lq', 'gt'],
                                                          self.opt['meta_info_file'], self.filename_tmpl)
            if 'lon_lat_cen' in self.opt and self.opt['lon_lat_cen'] is not None:
                self.lon_lat_cen = opt['lon_lat_cen']
                for cen in self.lon_lat_cen:
                    with open(self.opt['meta_info_file'], 'r') as fin:
                        self.paths[cen] = [osp.join(self.gt_folder,cen, line.strip()) for line in fin]
            if 'extra_chan' in self.opt and self.opt['extra_chan'] is not None:
                self.extra_chan = opt['extra_chan']
                for ex_ch in self.extra_chan:
                    with open(self.opt['meta_info_file'], 'r') as fin:
                        self.paths[ex_ch] = [osp.join(self.lq_folder,ex_ch, line.strip()) for line in fin]
            if 'chan_gan_need' in self.opt and self.opt['chan_gan_need'] is not None:
                self.chan_gan_need = opt['chan_gan_need']
                for gan_ch in self.chan_gan_need:
                    with open(self.opt['meta_info_file'], 'r') as fin:
                        self.paths[gan_ch] = [osp.join(self.gt_folder,gan_ch, line.strip()) for line in fin]
        else:
            # 形成一个列表，列表包含若干个元组，每一个元组为:('lq.png','gt.png')
            self.paths = paired_paths_from_folder([self.lq_folder, self.gt_folder], ['lq', 'gt'], self.filename_tmpl)

    def __getitem__(self, index):
        if self.file_client is None:
            self.file_client = FileClient(self.io_backend_opt.pop('type'), **self.io_backend_opt) 

        scale = self.opt['scale']
        normalize = self.opt['normalize']
        if 'extra_chan' in self.opt and self.opt['extra_chan'] is not None: 
            if 'extra_norm' in self.opt and self.opt['extra_norm'] is not None: 
                extra_norm = self.opt['extra_norm']
            else:
                raise ValueError("Error: 'extra_norm' must be provided when 'extra_chan' is specified.")
        if 'chan_gan_need' in self.opt and self.opt['chan_gan_need'] is not None:
            chan_gan_need = self.opt['chan_gan_need']
        # Load gt and lq images. Dimension order: HWC; channel order: BGR;
        # image range: [0, 1], float32.
        lq_list, gt_list = [], []
        for channel, norm in zip(self.channel, normalize):
            gt_path = self.paths[channel][index]['gt_path']
            lq_path = self.paths[channel][index]['lq_path']
            if not os.path.exists(lq_path):
                raise FileNotFoundError(f"No file: {lq_path}")
            # mask_path = self.maskpath[index]['mask_path']
            data_gt = np.load(gt_path)
            data_lq = np.load(lq_path)
            data_gt = data_gt.astype(np.float32)
            data_lq = data_lq.astype(np.float32)
            # modcrop
            # gt
            size_h, size_w = data_gt.shape
            size_h = size_h - size_h % scale
            size_w = size_w - size_w % scale
            data_gt = data_gt[0:size_h, 0:size_w]
            # lq
            size_h, size_w = size_h//scale, size_w//scale
            data_lq = data_lq[0:size_h, 0:size_w]

            data_gt = np.ascontiguousarray(data_gt, dtype=np.float32) 
            data_lq = np.ascontiguousarray(data_lq, dtype=np.float32)
            # normalization
            min_val, max_val = norm
            data_gt, data_lq = (data_gt - min_val) / (max_val - min_val), (data_lq - min_val) / (max_val - min_val)
            lq_list.append(data_lq)
            gt_list.append(data_gt)
        # Load extra_chan data
        if 'extra_chan' in self.opt and self.opt['extra_chan'] is not None:
            for extra_ch, norm in zip(self.extra_chan, extra_norm):
                extra_path = self.paths[extra_ch][index]
                data_extra = np.load(extra_path)
                data_extra = data_extra.astype(np.float32)
                # modcrop
                size_h, size_w = lq_list[0].shape
                # lq
                data_extra = data_extra[0:size_h, 0:size_w]
                data_extra = np.ascontiguousarray(data_extra, dtype=np.float32)
                # normalization
                min_val, max_val = norm
                data_extra = (data_extra - min_val) / (max_val - min_val)
                lq_list.append(data_extra)
        # load gan_need data
        if 'chan_gan_need' in self.opt and self.opt['chan_gan_need'] is not None:
            for chan_gan in chan_gan_need:
                gan_path = self.paths[chan_gan][index]
                data_gan = np.load(gan_path)
                data_gan = data_gan.astype(np.float32)
        # augmentation for training
        if self.opt['phase'] == 'train':
            if 'lon_lat_cen' in self.opt and self.opt['lon_lat_cen'] is not None:
                cen_data = {}
                for cen in self.lon_lat_cen[:2]:
                    cen_path = self.paths[cen][index]
                    data_cen = np.load(cen_path)
                    # gt
                    size_h, size_w = data_cen.shape
                    size_h = size_h - size_h % scale
                    size_w = size_w - size_w % scale
                    data_cen = data_cen[0:size_h, 0:size_w]
                    def pad_lat_lon(arr, kind='lat', target_h=160, target_w=160):
                        arr = arr.astype(float)
                        H, W = arr.shape
                        pad_h = max(0, target_h - H)
                        pad_w = max(0, target_w - W)
                        
                        if kind == 'lat':
                            if pad_h > 0:
                                step_h = arr[-1, 0] - arr[-2, 0]
                                extra_rows = np.array([arr[-1, :] + step_h * (i+1) for i in range(pad_h)])
                                arr = np.vstack([arr, extra_rows])
                            if pad_w > 0:
                                extra_cols = np.repeat(arr[:, -1:], pad_w, axis=1)
                                arr = np.hstack([arr, extra_cols])
                        
                        elif kind == 'lon':
                            if pad_h > 0:
                                extra_rows = np.repeat(arr[-1:, :], pad_h, axis=0)
                                arr = np.vstack([arr, extra_rows])
                            if pad_w > 0:
                                step_w = arr[:, -1] - arr[:, -2]
                                extra_cols = np.array([arr[:, -1] + step_w * (i+1) for i in range(pad_w)]).T
                                arr = np.hstack([arr, extra_cols])
                        return arr
                    cen_data[cen] = pad_lat_lon(data_cen, cen)
                    data_cen = np.ascontiguousarray(data_cen, dtype=np.float32) 
                    
                    gt_list.append(data_cen)
            if 'chan_gan_need' in self.opt and self.opt['chan_gan_need'] is not None:
                gt_list.append(data_gan)
            lq_list = np.stack(lq_list, axis=-1)
            gt_list = np.stack(gt_list, axis=-1)
            gt_size =  self.opt['gt_size']
            # random crop
            gt_list, lq_list = paired_random_crop(gt_list, lq_list, gt_size, scale, gt_path)
            # flip, rotation
            gt_list, lq_list = augment([gt_list, lq_list], self.opt['use_hflip'], self.opt['use_rot'])
            if 'chan_gan_need' in self.opt and self.opt['chan_gan_need'] is not None:
                gan_mask = gt_list[:, :, -1]  
                gt_list = gt_list[:, :, :-1]
            if 'lon_lat_cen' in self.opt and self.opt['lon_lat_cen'] is not None:
                # find center
                gt_lon, gt_lat = gt_list[:, :, -2], gt_list[:, :, -1] 
                gt_list = gt_list[:, :, :-2]
                cen_path = self.paths['center'][index]
                gt_cen = np.load(cen_path)
                cen_lon, cen_lat = gt_cen[0], gt_cen[1]
                dist = (gt_lat - cen_lat) ** 2 + (gt_lon - cen_lon) ** 2
                center_index = np.unravel_index(np.argmin(dist), gt_lat.shape)
            if gt_list.ndim == 2:  # 如果变成了二维
                gt_list = np.expand_dims(gt_list, axis=-1)
                lq_list = np.expand_dims(lq_list, axis=-1)
        else:
            lq_list = np.stack(lq_list, axis=-1)
            gt_list = np.stack(gt_list, axis=-1)
            if 'lon_lat_cen' in self.opt and self.opt['lon_lat_cen'] is not None:
                cen_lon_lat = []
                for cen in self.lon_lat_cen[:2]:
                    cen_path = self.paths[cen][index]
                    data_cen = np.load(cen_path)
                    # gt
                    size_h, size_w = data_cen.shape
                    size_h = size_h - size_h % scale
                    size_w = size_w - size_w % scale
                    data_cen = data_cen[0:size_h, 0:size_w]
                    data_cen = np.ascontiguousarray(data_cen, dtype=np.float32) 
                    cen_lon_lat.append(data_cen)
                # find center
                cen_lon_lat = np.stack(cen_lon_lat, axis=-1)
                gt_lon, gt_lat = cen_lon_lat[:,:,0], cen_lon_lat[:, :, 1] 
                cen_path = self.paths['center'][index]
                gt_cen = np.load(cen_path)
                cen_lon, cen_lat = gt_cen[0], gt_cen[1]
                dist = (gt_lat - cen_lat) ** 2 + (gt_lon - cen_lon) ** 2
                center_index = np.unravel_index(np.argmin(dist), gt_lat.shape)

        # crop the unmatched GT images during validation or testing, especially for SR benchmark datasets
        # TODO: It is better to update the datasets, rather than force to crop
        # if self.opt['phase'] != 'train':
        #     data_gt = data_gt[0:data_lq.shape[0] * scale, 0:data_lq.shape[1] * scale, :]

        # BGR to RGB, HWC to CHW, numpy to tensor
        gt_list, lq_list = img2tensor([gt_list, lq_list], bgr2rgb=False, float32=True)
        if 'chan_gan_need' in self.opt and self.opt['chan_gan_need'] is not None:
            if gan_mask.ndim == 2:  # 如果变成了二维
                gan_mask = np.expand_dims(gan_mask, axis=-1)
            gan_mask = img2tensor(gan_mask, bgr2rgb=False, float32=True)
        result = {
            'lq': lq_list,
            'gt': gt_list,
            'lq_path': lq_path,
            'gt_path': gt_path
        }

        if self.opt.get('lon_lat_cen') is not None:
            result.update({
                'center_y': center_index[0],
                'center_x': center_index[1],
                'lat': cen_data['lat'],
                'lon': cen_data['lon'],
            })
        if self.opt.get('chan_gan_need') is not None:
            result['gan_mask'] = gan_mask
        return result

    def __len__(self):
        return len(self.paths[self.channel[0]])
