"""Run from this directory. All rectangles are in the upright 800x1200 reference."""
import cv2 as c,numpy as np,csv,time
from pathlib import Path
from src.scan import scan
from src.hd import hd
from src.natural import fine
from src.local_correction import correct
from skimage.metrics import structural_similarity
c.setNumThreads(1)
# first,last,reference,x0,y0,x1,y1
groups=[(9495,9502,9496,175,60,770,790),(9503,9505,9504,205,40,775,860),(9506,9508,9507,130,50,750,860),(9509,9511,9510,100,50,700,875),(9512,9515,9513,100,70,680,830),(9516,9520,9518,105,65,660,815),(9521,9524,9522,210,50,760,830),(9525,9527,9526,205,50,755,820),(9528,9530,9529,115,85,675,840),(9531,9535,9534,120,90,675,845)]
def read(n):return c.imread(f'photos/{n}.png')[:,:,::-1].copy()
def features(x):
 g=c.cvtColor(x,c.COLOR_RGB2GRAY)
 k,d=c.SIFT_create(contrastThreshold=.012).detectAndCompute(g,None)
 return np.float32([i.pt for i in k]),d
def scores(x,r):
 g,h=[c.cvtColor(z,c.COLOR_RGB2GRAY) for z in (x,r)]
 return [round(v,5) for v in (np.mean(c.absdiff(x,r)),c.PSNR(x,r),structural_similarity(g,h),np.mean(c.absdiff(g,h)[h<100]) if (h<100).any() else float('nan'))]
def run(wide=False):
 margin,coverage,path=(50,.93,'v6_wide.csv') if wide else (20,.98,'v6_metrics.csv')
 region=np.s_[margin:-margin,margin:-margin]
 Path('examples').mkdir(exist_ok=True)
 with open(path,'w',newline='') as f:
  w=csv.writer(f);w.writerow('id ref type matches residual coverage method MAE PSNR SSIM darkMAE ms edgeResidual inkContrast faintError paperGray paperSD'.split())
  for a,b,r,l,t,u,v in groups:
   ref=read(r)[t:v,l:u];p,d=features(ref)
   for n in range(a,b+1):
    if n==r or n==9535:continue
    kind='shadow' if n in [9499,9501,9502,9505,9508,9511,9514,9515,9519,9520,9523,9524,9527,9530,9532] else 'other'
    x=read(n)[t:v,l:u];q,e=features(x)
    pairs=[i for i,j in c.BFMatcher().knnMatch(e,d,k=2) if i.distance<.72*j.distance]
    A,B=q[[i.queryIdx for i in pairs]],p[[i.trainIdx for i in pairs]]
    H,m=c.findHomography(A,B,c.RANSAC,2)
    err=np.linalg.norm(c.perspectiveTransform(A[:,None],H)[:,0]-B,axis=1)
    med=np.median(err[m.ravel()>0]);size=(u-l,v-t)
    warp=lambda z:c.warpPerspective(z,H,size)
    cov=warp(np.ones(x.shape[:2],np.float32)).mean()
    info=[n,r,kind,int(m.sum()),round(float(med),3),round(float(cov),4)]
    if m.sum()<20 or med>1 or cov<coverage or warp(np.ones(x.shape[:2],np.float32))[region].min()<.999:
     print(info);w.writerow(info+['excluded']);continue
    start=time.perf_counter();y=hd(x);ms=(time.perf_counter()-start)*1000
    crop=lambda z:z[region]
    def grayblur(im):
     return c.GaussianBlur(c.cvtColor(im,c.COLOR_RGB2GRAY).astype(np.float32),(0,0),1)
    def gradient(g):
     return c.magnitude(c.Sobel(g,5,1,0),c.Sobel(g,5,0,1))/8
    rg=grayblur(crop(ref));ig=grayblur(crop(warp(x)))
    plain=(c.erode(rg,np.ones((9,9),np.uint8))>155)&(gradient(rg)<2)
    edge=plain&(gradient(ig)>4)
    ink=(rg<125)&(c.dilate(rg,np.ones((11,11),np.uint8))>175)
    start=time.perf_counter();new=scan(x);ms5=(time.perf_counter()-start)*1000
    def ridge(g):return c.morphologyEx(g,c.MORPH_CLOSE,np.ones((5,5),np.uint8))-g
    rr=ridge(rg)
    faint=(rr>6)&(rr<24)&(rg>130)&(c.erode(rg,np.ones((5,5),np.uint8))>125)
    start=time.perf_counter();nat=fine(x);msn=(time.perf_counter()-start)*1000
    for name,img in zip(['V5','natural','V6'],[new,nat,y]):
     g=grayblur(crop(warp(img)))
     residual=gradient(g-rg)[edge].mean() if edge.sum()>100 else ''
     contrast=(c.dilate(g,np.ones((11,11),np.uint8))-g)[ink].mean() if ink.sum()>100 else ''
     w.writerow(info+[name]+scores(crop(warp(img)),crop(ref))+[round(ms,2) if name=='V6' else round(msn if name=='natural' else ms5,2),residual,contrast,np.abs(ridge(g)-rr)[faint].mean(),g[plain].mean(),g[plain].std()])
    if not wide:c.imwrite(f'examples/{n}.jpg',np.hstack([x,new,nat,y,ref])[:,:,::-1])
 
if __name__=='__main__':run()
