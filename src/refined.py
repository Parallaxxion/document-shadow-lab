"""Conservative document correction with optional dark-stroke gain protection.

Inputs alone determine the output. Reference images and dataset identifiers are
never used here. ``protection=0`` is the existing proposed estimator with an
order-preserving uint8 morphology implementation; nonzero protection reduces
extra gain on pixels substantially darker than their local paper estimate.
"""
import cv2
import numpy as np
from .shadow import Config, gray, blur


def enhance_refined(image, config=Config(), protection=0.25, diagnostics=False):
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('Expected HxWx3 RGB uint8 image')
    if min(image.shape[:2]) < 3:
        raise ValueError('Image must be at least 3x3')
    if config.kernel < 3 or config.kernel % 2 == 0 or config.sigma <= 0 or config.max_gain < 1:
        raise ValueError('Invalid kernel, sigma or gain')
    if not (0 <= protection <= 1):
        raise ValueError('protection must be between 0 and 1')
    if not (0.5 < config.threshold < 1) or not (0 <= config.target_quantile <= 100):
        raise ValueError('Invalid threshold or target quantile')
    x = image.astype(np.float32) / 255
    y = gray(x)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (config.kernel, config.kernel))
    # Min/max morphology commutes with monotonic normalization. On byte input,
    # uint8 is cheaper than running the same operation on three float channels.
    rough = cv2.morphologyEx(image, cv2.MORPH_CLOSE, se, borderType=cv2.BORDER_REFLECT).astype(np.float32) / 255
    ratio = y / (gray(rough) + 1e-4)
    weight = (ratio > config.threshold).astype(np.float32)
    den = blur(weight, config.sigma)
    estimate = blur(x * weight[:, :, None], config.sigma) / np.maximum(den[:, :, None], 1e-4)
    background = np.where(den[:, :, None] > .03, estimate, rough)
    target = np.percentile(background.reshape(-1, 3), config.target_quantile, axis=0)
    gain = np.clip(target[None, None, :] / np.maximum(background, 1 / 255), 1, config.max_gain)
    # A soft local-darkness score avoids a hard change of gain at text borders.
    # This is a document-specific contrast heuristic, not semantic OCR or a
    # physically exact recovery of the reflectance of dark ink.
    stroke = np.clip((config.threshold - ratio) / (config.threshold - .5), 0, 1)
    effective_gain = 1 + (gain - 1) * (1 - protection * stroke[:, :, None])
    out = np.rint(np.clip(x * effective_gain, 0, 1) * 255).astype(np.uint8)
    if diagnostics:
        return out, {
            'background': np.rint(np.clip(background, 0, 1) * 255).astype(np.uint8),
            'mask': np.uint8(weight * 255),
            'gain': effective_gain,
            'stroke_weight': stroke,
        }
    return out
