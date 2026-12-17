"""Frozen refinement evaluation on the historical OSR test split.

This is a re-evaluation, not a newly unseen test. Candidate selection is stored
separately and uses validation only. No algorithm receives reference/mask input.
"""
import json,csv,hashlib,time,platform,argparse
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw
from src.shadow import Config,enhance
from src.refined import enhance_refined
from run_experiments import load,metrics
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/final_evaluation'
cv2.setNumThreads(1)

def configurations():
 base=json.loads((ROOT/'results/frozen_config.json').read_text())
 frozen=json.loads((ROOT/'results/refinement_validation/frozen_refined_config.json').read_text())
 assert hashlib.sha256((ROOT/'src/refined.py').read_bytes()).hexdigest()==frozen['algorithm_sha256'], 'Frozen algorithm changed'
 return base,frozen

def process(x,method,base,frozen):
 if method=='input':return x.copy()
 if method in ('refined','refined_no_protection'):
  return enhance_refined(x,Config(**frozen['config']),protection=frozen['protection'] if method=='refined' else 0)
 return enhance(x,method,Config(**base['closing' if method=='closing' else 'proposed']))

def region_mae(out,gt,mask):
 d=np.abs(out.astype(float)-gt.astype(float)).mean(axis=2)
 return {'shadow_mae':float(d[mask].mean()) if mask.any() else None,'nonshadow_mae':float(d[~mask].mean()) if (~mask).any() else None}

def paired():
 OUT.mkdir(parents=True,exist_ok=True);base,frozen=configurations()
 recs=[r for r in json.loads((ROOT/'data/manifest.json').read_text()) if r['split']=='test'];assert len(recs)==176
 methods=['input','closing','proposed','refined'];rows=[];identical=[]
 for r in recs:
  x,g=load(ROOT/r['input']),load(ROOT/r['reference'])
  maskfile=next((ROOT/'data/raw').glob('Control_Mask*/'+r['id']+'.png'))
  mask=np.asarray(Image.open(maskfile).convert('L'))
  if mask.shape!=x.shape[:2]:mask=cv2.resize(mask,(x.shape[1],x.shape[0]),interpolation=cv2.INTER_NEAREST)
  mask=mask>127
  outputs={}
  for m in methods:
   y=process(x,m,base,frozen);outputs[m]=y
   rows.append({'id':r['id'],'group':r['group'],'method':m,**metrics(y,g),**region_mae(y,g,mask)})
  z=process(x,'refined_no_protection',base,frozen);identical.append(bool(np.array_equal(z,outputs['proposed'])))
  print('evaluated',r['id'],flush=True)
 with (OUT/'per_image.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 keys=['psnr','ssim','mae','foreground_mae','shadow_mae','nonshadow_mae']
 summary={m:{k:float(np.mean([r[k] for r in rows if r['method']==m])) for k in keys} for m in methods}
 comparisons={}
 for b in ['closing','proposed']:
  comparisons[b]={}
  for k in ['psnr','ssim','foreground_mae']:
   ds=[]
   for group in sorted({r['group'] for r in recs}):
    ds.append(float(np.mean([r[k] for r in rows if r['group']==group and r['method']=='refined'])-np.mean([r[k] for r in rows if r['group']==group and r['method']==b])))
   boot=np.random.default_rng(421).choice(ds,(5000,len(ds)),replace=True).mean(axis=1)
   comparisons[b][k]={'group_mean_delta':float(np.mean(ds)),'group_bootstrap_95ci':np.percentile(boot,[2.5,97.5]).tolist(),'document_groups':len(ds)}
 result={'summary':summary,'paired_group_comparisons':comparisons,'uint8_optimization_exact_matches':sum(identical),'test_images':len(recs),'historical_test_previously_seen':True,'refinement_selection_used_validation_only':True,'official_mask_threshold':127,'mask_semantics':'white shadow, dark non-shadow; checked against paired source images','model_sha256':frozen['algorithm_sha256'],'frozen_config':frozen,'max_side':960,'date':'2026-12-13'}
 (OUT/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
 candidates=sorted([r for r in rows if r['method']=='refined'],key=lambda r:r['psnr']);idx={r['id']:r for r in recs}
 fig=OUT/'figures';fig.mkdir(exist_ok=True)
 for n,r in enumerate([candidates[0],candidates[len(candidates)//2],candidates[-1]]):
  rec=idx[r['id']];x,g=load(ROOT/rec['input']),load(ROOT/rec['reference'])
  imgs=[x,process(x,'closing',base,frozen),process(x,'proposed',base,frozen),process(x,'refined',base,frozen),g]
  c=Image.new('RGB',(1800,270),'white');d=ImageDraw.Draw(c)
  for j,(im,label) in enumerate(zip(imgs,['Input','Closing','Original proposed','Refined','Reference'])):
   p=Image.fromarray(im);p.thumbnail((350,215));c.paste(p,(j*360,30));d.text((j*360+5,6),label,fill='black')
  d.text((5,250),f"{r['id']} : fixed worst/median/best refined PSNR rank",fill='black');c.save(fig/f'case_{n}.jpg',quality=95)
 print(json.dumps(summary,indent=2),flush=True)

def benchmark():
 OUT.mkdir(parents=True,exist_ok=True);base,frozen=configurations();recs=[r for r in json.loads((ROOT/'data/manifest.json').read_text()) if r['split']=='test']
 # One deterministic image from every document group, chosen by identifier.
 picks=[min((r for r in recs if r['group']==g),key=lambda r:r['id']) for g in sorted({r['group'] for r in recs})]
 methods=['closing','proposed','refined_no_protection','refined'];samples={m:[] for m in methods}
 for r in picks:
  x=load(ROOT/r['input'])
  for m in methods:process(x,m,base,frozen)
  for rep in range(5):
   for m in np.random.default_rng(431+rep).permutation(methods):
    t=time.perf_counter();process(x,m,base,frozen);samples[m].append((time.perf_counter()-t)*1000)
 result={'samples_per_method':len(picks)*5,'images':[r['id'] for r in picks],'image_shape':[544,960,3],'repeats':5,'warmup_per_image_per_method':1,'opencv_threads':1,'platform':platform.platform(),'python':platform.python_version(),'opencv':cv2.__version__,'timing_scope':'enhancement only, no image reading, metrics, GUI or OCR','summary':{m:{'median_ms':float(np.median(v)),'p90_ms':float(np.percentile(v,90)),'mean_ms':float(np.mean(v))} for m,v in samples.items()},'samples_ms':samples}
 (OUT/'benchmark.json').write_text(json.dumps(result,indent=2));print(result['summary'])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--stage',choices=['paired','benchmark'],default='paired');a=p.parse_args()
 paired() if a.stage=='paired' else benchmark()
