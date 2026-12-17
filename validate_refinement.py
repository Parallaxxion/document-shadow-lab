"""Fixed small candidate comparison on the original validation split only.

Do not use this script as new independent-test evidence: the old test results
were already seen before formulating the refinement. Test evaluation belongs
to the final evaluation script after candidate choice is frozen.
"""
import csv, json, time, hashlib
from dataclasses import asdict
from pathlib import Path
import cv2, numpy as np
from run_experiments import load, metrics
from src.shadow import enhance, Config
from src.refined import enhance_refined
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/refinement_validation'
OUT.mkdir(exist_ok=True)
cv2.setNumThreads(1)
configs=json.loads((ROOT.parent/'experiment_20261213/archive/initial_project/results/frozen_config.json').read_text())
records=[r for r in json.loads((ROOT/'data/manifest.json').read_text()) if r['split']=='validation']
assert len(records)==61
protocol={'split':'validation only','n':61,'candidate_protection':[.25,.5,.75],
 'selection_rule':'among nonzero-protection candidates whose mean foreground MAE is <= the closing baseline, choose highest mean PSNR; if none qualify, do not promote',
 'caveat':'Original test aggregate results were already seen before refinement; no test images/results are loaded by this script.',
 'configs':configs,'source_sha256':hashlib.sha256((ROOT/'src/refined.py').read_bytes()).hexdigest()}
(OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
rows=[]; equivalence=[]
for r in records:
 x,gt=load(ROOT/r['input']),load(ROOT/r['reference'])
 outputs={}
 for name in ['closing','proposed']:
  start=time.perf_counter();out=enhance(x,name,Config(**configs[name]));elapsed=(time.perf_counter()-start)*1000
  outputs[name]=out;rows.append({'id':r['id'],'group':r['group'],'method':name,'ms_contended':elapsed,**metrics(out,gt)})
 for p in [0,.25,.5,.75]:
  name=f'protected_{p:g}';start=time.perf_counter();out=enhance_refined(x,Config(**configs['proposed']),p);elapsed=(time.perf_counter()-start)*1000
  outputs[name]=out;rows.append({'id':r['id'],'group':r['group'],'method':name,'ms_contended':elapsed,**metrics(out,gt)})
  if p==0:equivalence.append(int(np.max(abs(out.astype(int)-outputs['proposed'].astype(int)))))
 print(r['id'],flush=True)
with (OUT/'per_image.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
methods=sorted({r['method'] for r in rows})
summary={m:{k:float(np.nanmean([r[k] for r in rows if r['method']==m])) for k in ['psnr','ssim','mae','foreground_mae','ms_contended']} for m in methods}
(OUT/'summary.json').write_text(json.dumps(summary,indent=2))
qualified=[(m,v) for m,v in summary.items() if m.startswith('protected_') and m!='protected_0' and v['foreground_mae']<=summary['closing']['foreground_mae']]
selected=max(qualified,key=lambda a:a[1]['psnr'])[0] if qualified else None
selection={'selected':selected,'max_pixel_difference_uint8_vs_float_morphology':max(equivalence),'selection_rule':protocol['selection_rule'],'note':'Timings are contended and not performance claims; rerun timing on idle machine.'}
(OUT/'selection.json').write_text(json.dumps(selection,indent=2))
print(json.dumps({'summary':summary,'selection':selection},indent=2),flush=True)
