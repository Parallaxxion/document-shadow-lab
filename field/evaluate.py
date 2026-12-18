"""Run from this directory. All rectangles are in the upright 800x1200 reference."""
import cv2 as c,numpy as np,csv,time
from pathlib import Path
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
 margin,coverage,path=(50,.93,'wide.csv') if wide else (20,.98,'metrics.csv')
 region=np.s_[margin:-margin,margin:-margin]
 Path('examples').mkdir(exist_ok=True)
 with open(path,'w',newline='') as f:
  w=csv.writer(f);w.writerow('id ref type matches residual coverage method MAE PSNR SSIM darkMAE ms'.split())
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
    start=time.perf_counter();y,z,h,*_=correct(x);ms=(time.perf_counter()-start)*1000
    crop=lambda z:z[region]
    for name,img in zip(['input','V2','V3','V4'],[x,z,h,y]):
     w.writerow(info+[name]+scores(crop(warp(img)),crop(ref))+[round(ms,2) if name=='V4' else ''])
    if not wide:c.imwrite(f'examples/{n}.jpg',np.hstack([x,z,h,y,ref])[:,:,::-1])
 
if __name__=='__main__':run()
