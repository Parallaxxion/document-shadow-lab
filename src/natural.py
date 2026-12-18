"""V6 natural tone branch. Paired directional contrast rescues faint lines."""
import numpy as np,cv2 as cv
def detail(x):
    # A narrow dark mark has lighter neighbours on both sides, unlike a step edge.
    f=x.astype(np.float32)
    g=cv.cvtColor(f,cv.COLOR_RGB2GRAY)
    d=max(2,round(min(g.shape)*.0035))
    pad=cv.copyMakeBorder(g,d,d,d,d,cv.BORDER_REFLECT)
    H,W=g.shape
    def shift(a,b):return pad[d+a:d+a+H,d+b:d+b+W]
    ridge=np.maximum.reduce([np.minimum(shift(a,b),shift(-a,-b))-g for a,b in [(d,0),(0,d),(d,d),(d,-d)]])
    score=np.clip((ridge/np.maximum(g,40)-.015)/.055,0,1)
    return score[...,None]

def fine(x, strength=1.):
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
    ink=np.maximum(ink,.86*detail(x))
    target=np.percentile(paper[::3,::3],90,axis=(0,1)).astype(np.float32)
    out=target*(1-darkness*(.13+.83*ink))
    return np.clip(np.rint(f+strength*(np.clip(out,0,255)-f)),0,255).astype('uint8')
