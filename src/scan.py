"""Paper normalization for tightly cropped pages, independent of reference images."""
import cv2 as cv
import numpy as np

def scan(x, strength=1.):
    # Close dark strokes without averaging across long cast-shadow boundaries.
    radius = max(3,round(min(x.shape[:2])*.009))
    kernel=cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*radius+1,)*2)
    paper=cv.morphologyEx(x,cv.MORPH_CLOSE,kernel,borderType=cv.BORDER_REFLECT)
    paper=cv.bilateralFilter(paper,7,24,2).astype(np.float32)
    f=x.astype(np.float32)
    ratio=f/np.maximum(paper,30)
    # Compress small paper fluctuations; preserve larger local ink contrasts.
    darkness=1-ratio
    ink=np.clip((darkness.max(axis=2,keepdims=True)-.045)/.13,0,1)
    target=np.percentile(paper[::3,::3],90,axis=(0,1)).astype(np.float32)
    out=target*(1-darkness*(.13+.83*ink))
    return np.clip(np.rint(f+strength*(np.clip(out,0,255)-f)),0,255).astype('uint8')
