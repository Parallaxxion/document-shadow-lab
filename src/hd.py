"""V6. White-paper rendering; no OCR, inpainting, or learned synthesis."""
import numpy as np
import cv2 as cv


def ramp(a, low, high):
    t = np.clip((a-low)/(high-low), 0, 1)
    return t*t*(3-2*t)


def ridge_score(gray, step):
    """Bilateral dark ridge support. A single step has only one bright side."""
    h,w = gray.shape
    pad = cv.copyMakeBorder(gray,step,step,step,step,cv.BORDER_REFLECT)
    def shift(i,j):
        return pad[step+i:step+i+h, step+j:step+j+w]
    score = np.zeros_like(gray)
    for i,j in [(step,0),(0,step),(step,step),(step,-step)]:
        np.maximum(score,np.minimum(shift(i,j),shift(-i,-j))-gray,out=score)
    return ramp(score/np.maximum(gray,40),.023,.105)


def hd(x, strength=1., diagnostics=False):
    """RGB uint8, strength in [0,1]. Designed for cropped, light document pages."""
    if not 0 <= strength <= 1:
        raise ValueError('strength must be between zero and one')
    size=min(x.shape[:2])
    r=max(3,round(size*.009))
    kernel=cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*r+1,)*2)
    bg=cv.morphologyEx(x,cv.MORPH_CLOSE,kernel,borderType=cv.BORDER_REFLECT)
    bg=cv.bilateralFilter(bg,7,24,2)
    gray=cv.cvtColor(x,cv.COLOR_RGB2GRAY).astype(np.float32)
    line=ridge_score(gray,max(2,round(size*.0035)))
    f=x.astype(np.float32)
    deficit=1-f/np.maximum(bg,30)
    darkest=deficit.max(axis=2)
    chroma=ramp(darkest-deficit.min(axis=2),.07,.24)
    # Preserve coloured marks; suppress weak broad variations and show-through.
    neutral=cv.cvtColor(deficit,cv.COLOR_RGB2GRAY)
    # Reduce JPEG colour speckle on neutral strokes without greying coloured notes.
    # Pool colour evidence across a small neighbourhood to survive 4:2:0 JPEG.
    radius=max(1,round(size*.002))
    win=(2*radius+1,)*2
    tint=deficit-neutral[:,:,None]
    local=cv.blur(tint,win)
    spread=local.max(axis=2)-local.min(axis=2)
    colour=np.maximum(chroma,ramp(spread,.028,.093))
    tint=(.81*tint+.48*local)*colour[:,:,None]
    deficit=neutral[:,:,None]+tint
    strong=ramp(darkest,.065,.21)
    keep=np.maximum(strong,np.maximum(.80*line,chroma))
    ink=deficit*(.055+.945*keep[:,:,None])
    # Darken only on the stroke side of a detail; no white halo on the other side.
    detail=np.maximum(ink-cv.GaussianBlur(ink,(0,0),max(.65,size*.0011)),0)
    ink=ink*(1.09-.18*colour[:,:,None])+.19*detail*line[:,:,None]
    white=np.clip(251*(1-ink),0,255)
    out=np.rint(f+strength*(white-f)).astype(np.uint8)
    if diagnostics:
        return out,bg,np.rint(255*keep).astype('uint8')
    return out
