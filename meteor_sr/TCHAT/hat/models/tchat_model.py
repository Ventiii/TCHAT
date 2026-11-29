import os
import math
import random
from collections import OrderedDict
from os import path as osp

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

from basicsr.models.srgan_model import SRGANModel
from basicsr.utils import DiffJPEG, USMSharp, tensor2img
from basicsr.utils.registry import MODEL_REGISTRY
from basicsr.losses import gradient_penalty_loss
from basicsr.metrics import calculate_metric


@MODEL_REGISTRY.register()
class TCHATModel(SRGANModel):

    def __init__(self, opt):
        super(TCHATModel, self).__init__(opt)

    def pre_process(self):
        # pad to multiplication of window_size
        window_size = self.opt['network_g']['window_size']
        self.scale = self.opt.get('scale', 1)
        self.mod_pad_h, self.mod_pad_w = 0, 0
        _, _, h, w = self.lq.size()
        if h % window_size != 0:
            self.mod_pad_h = window_size - h % window_size
        if w % window_size != 0:
            self.mod_pad_w = window_size - w % window_size
        self.img = F.pad(self.lq, (0, self.mod_pad_w, 0, self.mod_pad_h), 'reflect')

    def process(self):
        # model inference
        if hasattr(self, 'net_g_ema'):
            self.net_g_ema.eval()
            with torch.no_grad():
                self.output = self.net_g_ema(self.img)
        else:
            self.net_g.eval()
            with torch.no_grad():
                self.output = self.net_g(self.img)

    def tile_process(self):
        batch, channel, height, width = self.img.shape
        output_height = height * self.scale
        output_width = width * self.scale
        output_shape = (batch, channel, output_height, output_width)
        # start with black image
        self.output = self.img.new_zeros(output_shape)
        tiles_x = math.ceil(width / self.opt['tile']['tile_size'])
        tiles_y = math.ceil(height / self.opt['tile']['tile_size'])

        # loop over all tiles
        for y in range(tiles_y):
            for x in range(tiles_x):
                # extract tile from input image
                ofs_x = x * self.opt['tile']['tile_size']
                ofs_y = y * self.opt['tile']['tile_size']
                # input tile area on total image
                input_start_x = ofs_x
                input_end_x = min(ofs_x + self.opt['tile']['tile_size'], width)
                input_start_y = ofs_y
                input_end_y = min(ofs_y + self.opt['tile']['tile_size'], height)

                # input tile area on total image with padding
                input_start_x_pad = max(input_start_x - self.opt['tile']['tile_pad'], 0)
                input_end_x_pad = min(input_end_x + self.opt['tile']['tile_pad'], width)
                input_start_y_pad = max(input_start_y - self.opt['tile']['tile_pad'], 0)
                input_end_y_pad = min(input_end_y + self.opt['tile']['tile_pad'], height)

                # input tile dimensions
                input_tile_width = input_end_x - input_start_x
                input_tile_height = input_end_y - input_start_y
                tile_idx = y * tiles_x + x + 1
                input_tile = self.img[:, :, input_start_y_pad:input_end_y_pad, input_start_x_pad:input_end_x_pad]

                # upscale tile
                try:
                    if hasattr(self, 'net_g_ema'):
                        self.net_g_ema.eval()
                        with torch.no_grad():
                            output_tile = self.net_g_ema(input_tile)
                    else:
                        self.net_g.eval()
                        with torch.no_grad():
                            output_tile = self.net_g(input_tile)
                except RuntimeError as error:
                    print('Error', error)
                print(f'\tTile {tile_idx}/{tiles_x * tiles_y}')

                # output tile area on total image
                output_start_x = input_start_x * self.opt['scale']
                output_end_x = input_end_x * self.opt['scale']
                output_start_y = input_start_y * self.opt['scale']
                output_end_y = input_end_y * self.opt['scale']

                # output tile area without padding
                output_start_x_tile = (input_start_x - input_start_x_pad) * self.opt['scale']
                output_end_x_tile = output_start_x_tile + input_tile_width * self.opt['scale']
                output_start_y_tile = (input_start_y - input_start_y_pad) * self.opt['scale']
                output_end_y_tile = output_start_y_tile + input_tile_height * self.opt['scale']

                # put tile into output image
                self.output[:, :, output_start_y:output_end_y,
                            output_start_x:output_end_x] = output_tile[:, :, output_start_y_tile:output_end_y_tile,
                                                                       output_start_x_tile:output_end_x_tile]

    def post_process(self):
        _, _, h, w = self.output.size()
        self.output = self.output[:, :, 0:h - self.mod_pad_h * self.scale, 0:w - self.mod_pad_w * self.scale]

    def nondist_validation(self, dataloader, current_iter, tb_logger, save_img):
        dataset_name = dataloader.dataset.opt['name']
        with_metrics = self.opt['val'].get('metrics') is not None
        use_pbar = self.opt['val'].get('pbar', False)

        if with_metrics:
            if not hasattr(self, 'metric_results'):  # only execute in the first run
                self.metric_results = {metric: 0 for metric in self.opt['val']['metrics'].keys()}
            self._initialize_best_metric_results(dataset_name)
        if with_metrics:
            self.metric_results = {metric: 0 for metric in self.metric_results}

        metric_data = dict()
        if use_pbar:
            pbar = tqdm(total=len(dataloader), unit='image')

        for idx, val_data in enumerate(dataloader):
            img_name = osp.splitext(osp.basename(val_data['lq_path'][0]))[0]
            self.feed_data(val_data)

            self.pre_process()
            if 'tile' in self.opt:
                self.tile_process()
            else:
                self.process()
            self.post_process()

            visuals = self.get_current_visuals()
            sr_img = tensor2img([visuals['result']],rgb2bgr=False,out_type=np.float32)
        
            metric_data['img'] = sr_img*255
            if hasattr(self, 'center_x'):
                metric_data['center_x'] = self.center_x
                metric_data['center_y'] = self.center_y
            if 'gt' in visuals:
                gt_img = tensor2img([visuals['gt']],rgb2bgr=False, out_type = np.float32)
                metric_data['img2'] = gt_img*255             
                del self.gt
            # tentative for out of GPU memory
            del self.lq
            del self.output
            torch.cuda.empty_cache()
            if save_img:
                chans = self.opt['val']['channel']
                norms = self.opt['val']['normalize']
                data = sr_img
                # for idx, (chan, norm) in enumerate(zip(chans, norms)):
                if self.opt['is_train']:
                    for idxx, (chan, norm) in enumerate(zip(chans,norms)):
                        save_np_path = osp.join(self.opt['path']['visualization'], dataset_name, chan,
                                            f'{img_name}_{current_iter}.npy')
                        # inverse normalization
                        min_val, max_val = norm
                        if data.ndim == 2:
                            data_out = data*(max_val-min_val) + min_val  
                        else:
                            data_out = data[:,:,idxx]*(max_val-min_val) + min_val  
                        os.makedirs(os.path.dirname(save_np_path), exist_ok=True)
                        np.save(save_np_path,data_out)
                else:
                    if self.opt['val']['suffix']:
                        for idxx, (chan, norm) in enumerate(zip(chans,norms)):
                            save_np_path = osp.join(self.opt['path']['visualization'],dataset_name, chan,
                                                f'{img_name}_{self.opt["val"]["suffix"]}.npy')
                            # inverse normalization
                            min_val, max_val = norm
                            if data.ndim == 2:
                                data_out = data*(max_val-min_val) + min_val  
                            else:
                                data_out = data[:,:,idxx]*(max_val-min_val) + min_val  
                            os.makedirs(os.path.dirname(save_np_path), exist_ok=True)
                            np.save(save_np_path,data_out)
                    else:
                        for idxx, (chan, norm) in enumerate(zip(chans,norms)):
                            save_np_path = osp.join(self.opt['path']['visualization'], dataset_name, chan,
                                                f'{img_name}.npy')
                            # inverse normalization
                            min_val, max_val = norm
                            if data.ndim == 2:
                                data_out = data*(max_val-min_val) + min_val  
                            else:
                                data_out = data[:,:,idxx]*(max_val-min_val) + min_val  
                            os.makedirs(os.path.dirname(save_np_path), exist_ok=True)
                            np.save(save_np_path,data_out)

            if with_metrics:
                # calculate metrics
                for name, opt_ in self.opt['val']['metrics'].items():
                    self.metric_results[name] += calculate_metric(metric_data, opt_)
            if use_pbar:
                pbar.update(1)
                pbar.set_description(f'Test {img_name}')
        if use_pbar:
            pbar.close()

        if with_metrics:
            for metric in self.metric_results.keys():
                self.metric_results[metric] /= (idx + 1)
                # update the best metric result
                self._update_best_metric_result(dataset_name, metric, self.metric_results[metric], current_iter)

            self._log_validation_metric_values(current_iter, dataset_name, tb_logger)

    def parse_d_output(self, output):
        
        if isinstance(output, tuple) and len(output) == 2:
            pred, feats = output
            return pred, feats
        
        if isinstance(output, list) and isinstance(output[0], list):
            pred = [scale_feats[-1] for scale_feats in output]
            feats = output
            return pred, feats
        
        if isinstance(output, list) and torch.is_tensor(output[0]):
            pred = output
            feats = None
            return pred, feats

        raise TypeError(f"Cannot parse discriminator output type: {type(output)}")
    def get_single_scale_output(self, output):
        if torch.is_tensor(output):
            return output
        elif isinstance(output, list):
            out = output[0]
            while isinstance(out, list):
                out = out[0]
            return out
        else:
            raise TypeError("Unexpected output type from discriminator.")

    def optimize_parameters(self, current_iter):
        l1_gt = self.gt
        percep_gt = self.gt

        gan_gt_1 = self.gt
        if hasattr(self, 'gan_mask') and self.gan_mask is not None:
            gan_mask = self.gan_mask
            gan_gt = torch.cat([gan_gt_1, gan_mask], dim=1)
        else:
            gan_gt = gan_gt_1
        # ----------------------------------
        # Train Generator (G)
        # ----------------------------------
        for p in self.net_d.parameters():
            p.requires_grad = False

        self.optimizer_g.zero_grad()
        self.output = self.net_g(self.lq)

        gan_output_1 = self.output
        if hasattr(self, 'gan_mask') and self.gan_mask is not None:
            gan_pred = torch.cat([gan_output_1, gan_mask], dim=1)
        else:
            gan_pred = gan_output_1

        loss_dict = OrderedDict()
        l_g_total = 0

        # pixel loss
        if self.cri_pix:
            if hasattr(self, 'center_x'):
                l_g_pix = self.cri_pix(self.output, l1_gt, self.center_x, self.center_y)
                l_g_total += l_g_pix
                loss_dict['l_g_pix'] = l_g_pix

        if self.cri_gan:
            # GAN loss
            d_g_input = gan_pred - torch.flip(gan_pred, dims=[2, 3])
            pred_fake, _ = self.parse_d_output(self.net_d(d_g_input))
            if isinstance(pred_fake, list):
                pred_fake = torch.stack([p.mean() for p in pred_fake]).mean()
            else:
                pred_fake = pred_fake.mean()
            l_g_gan = self.cri_gan(pred_fake, True, is_disc=False)
            l_g_total += l_g_gan
            loss_dict['l_g_gan'] = l_g_gan

        if self.cri_feat: # feat loss
            d_real_input = gan_gt - torch.flip(gan_gt, dims=[2, 3])
            d_fake_input = gan_pred - torch.flip(gan_pred, dims=[2, 3])
            _, pred_real = self.parse_d_output(self.net_d(d_real_input))
            _, pred_fake_feat = self.parse_d_output(self.net_d(d_fake_input))

            if pred_real is not None and pred_fake_feat is not None:
                if isinstance(pred_real, list):
                    pred_real = [p for p in pred_real]
                    pred_fake_feat = [p for p in pred_fake_feat]
                l_g_feat = self.cri_feat(pred_fake_feat, pred_real)
                l_g_total += l_g_feat
                loss_dict['l_g_feat'] = l_g_feat

        l_g_total.backward()
        self.optimizer_g.step()

        # ----------------------------------
        # Train Discriminator (D)
        # ----------------------------------
        is_wgan_gp = self.is_wgan_gp
        lambda_gp = self.lambda_gp

        if current_iter % self.net_d_iters == 0 and current_iter > self.net_d_init_iters:
            for p in self.net_d.parameters():
                p.requires_grad = True

            self.optimizer_d.zero_grad()

            real_g_input = gan_gt - torch.flip(gan_gt, dims=[2, 3])
            fake_g_input = gan_pred.detach() - torch.flip(gan_pred.detach(), dims=[2, 3])

            if not is_wgan_gp:
                # non WGAN-GP
                real_d_pred, _ = self.parse_d_output(self.net_d(real_g_input))
                fake_d_pred, _ = self.parse_d_output(self.net_d(fake_g_input.detach().clone()))

                if isinstance(real_d_pred, list):
                    real_d_pred_val = torch.stack([p.mean() for p in real_d_pred]).mean()
                else:
                    real_d_pred_val = real_d_pred.mean()

                if isinstance(fake_d_pred, list):
                    fake_d_pred_val = torch.stack([p.mean() for p in fake_d_pred]).mean()
                else:
                    fake_d_pred_val = fake_d_pred.mean()

                l_d_real = self.cri_gan(real_d_pred_val, True, is_disc=True)
                l_d_fake = self.cri_gan(fake_d_pred_val, False, is_disc=True)

                loss_dict['l_d_real'] = l_d_real
                loss_dict['out_d_real'] = real_d_pred_val.detach()
                l_d_real.backward()

                loss_dict['l_d_fake'] = l_d_fake
                loss_dict['out_d_fake'] = fake_d_pred_val.detach()
                l_d_fake.backward()

            else:
                # WGAN-GP
                real_d_pred, _ = self.parse_d_output(self.net_d(real_g_input))
                fake_d_pred, _ = self.parse_d_output(self.net_d(fake_g_input))

                if torch.is_tensor(fake_d_pred):
                    d_loss = fake_d_pred.mean() - real_d_pred.mean()
                else:
                    fake_mean = sum([f.mean() for f in fake_d_pred]) / len(fake_d_pred)
                    real_mean = sum([f.mean() for f in real_d_pred]) / len(real_d_pred)
                    d_loss = fake_mean - real_mean

                # tensor
                alpha = torch.rand(real_g_input.size(0), 1, 1, 1, device=real_g_input.device)
                interpolates = (alpha * real_g_input + (1 - alpha) * fake_g_input).requires_grad_(True)

                d_interpolates_out = self.net_d(interpolates)

                d_interpolates_single = self.get_single_scale_output(d_interpolates_out)

                grad_outputs = torch.ones_like(d_interpolates_single, device=d_interpolates_single.device)

                gradients = torch.autograd.grad(
                    outputs=d_interpolates_single,
                    inputs=interpolates,
                    grad_outputs=grad_outputs,
                    create_graph=True,
                    retain_graph=True,
                    only_inputs=True
                )[0]

                gradients = gradients.view(gradients.size(0), -1)
                gradient_norm = gradients.norm(2, dim=1)
                gp = ((gradient_norm - 1) ** 2).mean()

                total_loss = d_loss + lambda_gp * gp
                loss_dict['l_d_loss'] = total_loss.detach()

                if torch.is_tensor(real_d_pred):
                    loss_dict['out_d_real'] = real_d_pred.mean().detach()
                else:
                    loss_dict['out_d_real'] = sum([f.mean() for f in real_d_pred]) / len(real_d_pred)

                if torch.is_tensor(fake_d_pred):
                    loss_dict['out_d_fake'] = fake_d_pred.mean().detach()
                else:
                    loss_dict['out_d_fake'] = sum([f.mean() for f in fake_d_pred]) / len(fake_d_pred)

                loss_dict['gradient_penalty'] = gp.detach()

                total_loss.backward()

            self.optimizer_d.step()


        if self.ema_decay > 0:
            self.model_ema(decay=self.ema_decay)

        self.log_dict = self.reduce_loss_dict(loss_dict)

    def test(self):
        # pad to multiplication of window_size
        window_size = self.opt['network_g']['window_size']
        scale = self.opt.get('scale', 1)
        mod_pad_h, mod_pad_w = 0, 0
        _, _, h, w = self.lq.size()
        if h % window_size != 0:
            mod_pad_h = window_size - h % window_size
        if w % window_size != 0:
            mod_pad_w = window_size - w % window_size
        img = F.pad(self.lq, (0, mod_pad_w, 0, mod_pad_h), 'reflect')
        if hasattr(self, 'net_g_ema'):
            self.net_g_ema.eval()
            with torch.no_grad():
                self.output = self.net_g_ema(img)
        else:
            self.net_g.eval()
            with torch.no_grad():
                self.output = self.net_g(img)
            self.net_g.train()

        _, _, h, w = self.output.size()
        self.output = self.output[:, :, 0:h - mod_pad_h * scale, 0:w - mod_pad_w * scale]
