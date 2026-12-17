"""CPU document illumination correction. All arrays are RGB uint8."""
from dataclasses import dataclass
import cv2
import numpy as np

@dataclass(frozen=True)
class Config:
    kernel: int = 25
    sigma: float = 5.0
    threshold: float = 0.88
    max_gain: float = 3.0
    target_quantile: float = 95.0


def gray(x):
    return cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)


def blur(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)


def enhance(image, method='proposed', config=Config(), diagnostics=False):
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('Expected HxWx3 RGB uint8 image')
    if min(image.shape[:2]) < 3:
        raise ValueError('Image must be at least 3x3')
    if config.kernel < 3 or config.kernel % 2 == 0 or config.sigma <= 0 or config.max_gain < 1:
        raise ValueError('Invalid kernel, sigma or gain')
    x = image.astype(np.float32) / 255
    y = gray(x)
    if method == 'input':
        out=x
    elif method == 'gamma':
        out=x**0.6
    elif method == 'clahe':
        lab=cv2.cvtColor(image,cv2.COLOR_RGB2LAB)
        lab[:,:,0]=cv2.createCLAHE(2.0,(8,8)).apply(lab[:,:,0])
        out=cv2.cvtColor(lab,cv2.COLOR_LAB2RGB).astype(np.float32)/255
    else:
        se=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(config.kernel,config.kernel))
        rough=cv2.morphologyEx(x,cv2.MORPH_CLOSE,se,borderType=cv2.BORDER_REFLECT)
        if method == 'mean' or method == 'no_mask':
            background=blur(x,config.sigma)
            weight=np.ones_like(y)
        elif method == 'closing':
            background=blur(rough,config.sigma)
            weight=np.ones_like(y)
        elif method in ('proposed','no_cap','gray_gain'):
            # Dark foreground pixels are excluded from normalized convolution.
            weight=(y/(gray(rough)+1e-4) > config.threshold).astype(np.float32)
            den=blur(weight,config.sigma)
            estimate=blur(x*weight[:,:,None],config.sigma)/np.maximum(den[:,:,None],1e-4)
            # Large foreground regions have no reliable background samples.
            background=np.where(den[:,:,None]>.03,estimate,rough)
        else:
            raise ValueError('Unknown method: '+method)
        target=np.percentile(background.reshape(-1,3),config.target_quantile,axis=0)
        gain=target[None,None,:]/np.maximum(background,1/255)
        if method=='gray_gain':
            gain=np.repeat((gray(np.broadcast_to(target,x.shape).astype(np.float32))/np.maximum(gray(background),1/255))[:,:,None],3,axis=2)
        gain=np.clip(gain,1,100 if method=='no_cap' else config.max_gain)
        out=np.clip(x*gain,0,1)
        if diagnostics:
            return np.rint(out*255).astype(np.uint8), {'background':np.rint(np.clip(background,0,1)*255).astype(np.uint8),'mask':np.uint8(weight*255),'gain':gain}
    return np.rint(out*255).clip(0,255).astype(np.uint8)
