"""Input normalization shared by the command line and local demo."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


def as_rgb(image, max_side=0):
    """Return RGB uint8, applying EXIF orientation and compositing alpha on white.

    Array inputs must already contain 8-bit pixel values. ``max_side=0`` keeps
    resolution; a positive limit only downsizes. The core algorithm stays RGB.
    """
    if image is None:
        raise ValueError('请先上传文档照片')
    if not isinstance(max_side, int) or max_side < 0 or 0 < max_side < 3:
        raise ValueError('最长边必须为 0（原尺寸）或不小于 3 的整数')
    if isinstance(image, (str, Path)):
        try:
            with Image.open(image) as opened:
                pil = ImageOps.exif_transpose(opened).copy()
        except (OSError, UnidentifiedImageError) as exc:
            raise ValueError(f'无法读取图像：{Path(image).name}') from exc
    elif isinstance(image, Image.Image):
        pil = ImageOps.exif_transpose(image).copy()
    elif isinstance(image, np.ndarray):
        if image.dtype != np.uint8:
            raise ValueError('数组输入必须为 uint8（像素值 0–255）')
        if image.ndim == 3 and image.shape[2] == 1:
            image = image[:, :, 0]
        if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] not in (3, 4)):
            raise ValueError('图像必须为灰度、RGB 或 RGBA 格式')
        if image.size == 0:
            raise ValueError('图像不能为空')
        pil = Image.fromarray(image)
    else:
        raise ValueError('不支持的图像输入类型')
    if min(pil.size) < 3:
        raise ValueError('图像宽、高均须至少为 3 像素')
    if 'A' in pil.getbands() or 'transparency' in pil.info:
        rgba = pil.convert('RGBA')
        pil = Image.alpha_composite(Image.new('RGBA', rgba.size, 'white'), rgba).convert('RGB')
    else:
        pil = pil.convert('RGB')
    if max_side and max(pil.size) > max_side:
        # Match the frozen public-Chinese evaluation input exactly.
        pil.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        if min(pil.size) < 3:
            raise ValueError('图像长宽比过大，请先裁剪文档区域')
    return np.array(pil, dtype=np.uint8)
