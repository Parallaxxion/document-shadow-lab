"""V4 ablations: edge-aware illumination and shared gain for colored ink."""
import numpy as np
import cv2
from .shadow import gray
from .adaptive import adaptive

def variants(x):
    v3,v2,d,c=adaptive(x,.50,.85)
    yield 'uniform',np.rint(x+.85*(v2.astype(np.float32)-x)).astype('uint8')
    yield 'V3',v3
    edge_weight=edge_map(x,d,c)
    extra=d['gain']-1
    # Away from neutral paper, blend toward common RGB gain, bounded by headroom.
    xf=x.astype(np.float32)
    peak=xf.max(2)
    ink=np.clip((peak-xf.min(2)-28)/65,0,1)
    shared=np.minimum(extra.mean(2),255/np.maximum(peak,1)-1)
    color=extra+ink[...,None]*(shared[...,None]-extra)
    for name,w,g in [('edge',edge_weight,extra),('color',c,color),('both',edge_weight,color)]:
        yield name,np.rint(np.clip(xf*(1+.85*w[...,None]*g),0,255)).astype('uint8')

def edge_map(x,d,c):
    b=d['background'].astype(np.float32)
    # Guided filter of illumination with a morphological paper proxy as guide.
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(21,21))
    guide=cv2.morphologyEx(cv2.cvtColor(x,cv2.COLOR_RGB2GRAY),cv2.MORPH_CLOSE,kernel).astype(np.float32)
    def box(t): return cv2.blur(t,(31,31))
    mu=box(guide)
    slope=(box(guide*guide)-mu*mu).clip(0)
    slope=slope/(slope+144)
    edge=box(slope)*guide+box(mu*(1-slope))
    relative=(gray(b)-edge)/np.maximum(gray(b),30)
    edge_weight=np.clip(c+.8*relative,0,1)
    return edge_weight

def correct(x, strength=.85):
    v3,v2,d,c=adaptive(x,.50,strength)
    weight=edge_map(x,d,c)
    y=np.rint(np.clip(x.astype(np.float32)*(1+strength*weight[...,None]*(d['gain']-1)),0,255)).astype('uint8')
    return y,v2,v3,d,weight
