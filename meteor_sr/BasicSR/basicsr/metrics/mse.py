import cv2
import numpy as np
import torch
import torch.nn.functional as F

from basicsr.metrics.metric_util import reorder_image, to_y_channel
# from basicsr.utils.color_util import rgb2ycbcr_pt
from basicsr.utils.registry import METRIC_REGISTRY


@METRIC_REGISTRY.register()
def calculate_mse(img, img2, crop_border, normalize=None, mask_distance=None, resolu=None,
                  input_order='HWC', center_x=None, center_y=None, test_y_channel=False, **kwargs):
    assert img.shape == img2.shape, f'Image shapes are different: {img.shape}, {img2.shape}.'
    if input_order not in ['HWC', 'CHW']:
        raise ValueError(f'Wrong input_order {input_order}. Supported input_orders are "HWC" and "CHW"')
    img = reorder_image(img, input_order=input_order)
    img2 = reorder_image(img2, input_order=input_order)

    if crop_border != 0:
        img = img[crop_border:-crop_border, crop_border:-crop_border, ...]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, ...]

    if test_y_channel:
        img = to_y_channel(img)
        img2 = to_y_channel(img2)

    img = img.astype(np.float64)
    img2 = img2.astype(np.float64)

    mses = []
    for i in range(img.shape[2]):
        mses.append(
            _mse(
                img[..., i], img2[..., i],
                normalize=(
                    normalize[i] if (normalize is not None and i < len(normalize))
                    else None
                ),
                center_x=center_x,
                center_y=center_y,
                mask_distance=mask_distance,
                resolu=resolu
            )
        )
    return np.array(mses).mean()

def _mse(img, img2, normalize=None, center_x=None, center_y=None, mask_distance=None, resolu=None):
    """Calculate MSE (mean squared error)."""
    if center_x is not None and mask_distance is not None:
        H, W = img.shape
        x, y = np.meshgrid(np.arange(W), np.arange(H))

        center_x = float(center_x)
        center_y = float(center_y)
        distance = np.sqrt((x - center_x)**2 + (y - center_y)**2)
        distance_km = (distance * resolu) * 111
        mask = (distance_km <= mask_distance).astype(float)
        mask[mask == 0] = np.nan
    else:
        mask = np.ones_like(img)

    img = img.astype(np.float64) / 255.0
    img2 = img2.astype(np.float64) / 255.0

    if normalize is not None:
        mins, maxs = normalize
        img = img * (maxs - mins) + mins
        img2 = img2 * (maxs - mins) + mins

    squared_error = (img - img2)**2
    mse = squared_error * mask

    return np.nanmean(mse)


