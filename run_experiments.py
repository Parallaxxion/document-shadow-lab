"""Group-disjoint validation selection, frozen test, ablation and visual evidence."""
import argparse,csv,hashlib,json,platform,time
from dataclasses import asdict
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw
from skimage.metrics import structural_similarity
from src.shadow import Config,enhance,gray
ROOT=Path(__file__).resolve().parent
cv2.setNumThreads(1)

def load(p):
    x=np.asarray(Image.open(p).convert('RGB'))
    # Same deterministic resizing for both members of a registered pair.
    scale=min(1,960/max(x.shape[:2]))
    return cv2.resize(x,(round(x.shape[1]*scale),round(x.shape[0]*scale)),interpolation=cv2.INTER_AREA) if scale<1 else x

def metrics(out,gt,mask=None):
    diff=(out.astype(float)-gt.astype(float))
    mse=np.mean(diff**2)
    g=gray(gt).astype(float);o=gray(out).astype(float)
    # Evaluation-only reference foreground proxy; never used by enhancement.
    local=cv2.morphologyEx(g.astype(np.float32),cv2.MORPH_CLOSE,np.ones((15,15),np.uint8))
    fg=(local-g)>25
    return dict(psnr=float(10*np.log10(255**2/max(mse,1e-12))),ssim=float(structural_similarity(gt,out,channel_axis=2,data_range=255)),mae=float(np.mean(abs(diff))),foreground_mae=float(np.mean(abs(o-g)[fg])) if fg.any() else float('nan'))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['all','tune','test'],default='all');args=ap.parse_args()
    res=ROOT/'results';res.mkdir(exist_ok=True)
    orig=sorted((ROOT/'data/raw').glob('Control_Original*/*.jpg'))
    refs={p.name:p for p in (ROOT/'data/raw').glob('Control_GT*/*.jpg')}
    records=[{'id':p.stem,'group':p.stem.split('_')[0],'input':str(p.relative_to(ROOT)),'reference':str(refs[p.name].relative_to(ROOT))} for p in orig if p.name in refs]
    assert len(records)==237 and len({r['id'] for r in records})==237, 'Expected all 237 unique OSR pairs; run prepare_data.py first'
    groups=sorted(set(r['group'] for r in records));rng=np.random.default_rng(20261120);rng.shuffle(groups)
    val=set(groups[:max(1,len(groups)//3)])
    for r in records:r['split']='validation' if r['group'] in val else 'test'
    (ROOT/'data/manifest.json').write_text(json.dumps(records,indent=2))
    cache={r['id']:(load(ROOT/r['input']),load(ROOT/r['reference'])) for r in records}
    if args.stage in ['all','tune']:
        tuning=[]
        for method in ['closing','proposed']:
            for k in [15,25,41]:
                for sigma in [3.,7.]:
                    c=Config(kernel=k,sigma=sigma)
                    vals=[metrics(enhance(cache[r['id']][0],method,c),cache[r['id']][1])['psnr'] for r in records if r['split']=='validation']
                    row={'method':method,**asdict(c),'validation_psnr':float(np.mean(vals))};tuning.append(row);print(row,flush=True)
        (res/'tuning.json').write_text(json.dumps(tuning,indent=2))
        selected={m:{k:v for k,v in max((r for r in tuning if r['method']==m),key=lambda r:r['validation_psnr']).items() if k in asdict(Config())} for m in ['closing','proposed']}
        (res/'frozen_config.json').write_text(json.dumps(selected,indent=2))
    if args.stage=='tune':return
    selected=json.loads((res/'frozen_config.json').read_text())
    methods=['input','gamma','clahe','mean','closing','no_mask','no_cap','gray_gain','proposed']
    rows=[]
    for r in records:
        if r['split']!='test':continue
        x,g=cache[r['id']]
        for m in methods:
            cfg=Config(**selected['closing' if m=='closing' else 'proposed'])
            start=time.perf_counter();out=enhance(x,m,cfg);elapsed=(time.perf_counter()-start)*1000
            rows.append({'id':r['id'],'group':r['group'],'method':m,'ms':elapsed,**metrics(out,g)})
        print('tested',r['id'],flush=True)
    with (res/'per_image.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary={m:{k:float(np.nanmean([r[k] for r in rows if r['method']==m])) for k in ['psnr','ssim','mae','foreground_mae','ms']} for m in methods}
    (res/'summary.json').write_text(json.dumps(summary,indent=2))
    # Macro-average by document group and paired bootstrap over groups, not correlated images.
    group_deltas=[]
    for group in sorted(set(r['group'] for r in rows)):
        a=np.mean([r['psnr'] for r in rows if r['group']==group and r['method']=='proposed'])
        b=np.mean([r['psnr'] for r in rows if r['group']==group and r['method']=='closing'])
        group_deltas.append(a-b)
    boot=np.random.default_rng(42).choice(group_deltas,(5000,len(group_deltas)),replace=True).mean(axis=1)
    protocol={'seed':20261120,'max_side':960,'validation_groups':sorted(val),'test_groups':sorted(set(groups)-val),'validation_n':sum(r['split']=='validation' for r in records),'test_n':sum(r['split']=='test' for r in records),'group_delta_psnr':float(np.mean(group_deltas)),'group_bootstrap_95ci':np.percentile(boot,[2.5,97.5]).tolist(),'platform':platform.platform(),'python':platform.python_version(),'opencv':cv2.__version__,'numpy':np.__version__}
    (res/'protocol.json').write_text(json.dumps(protocol,indent=2))
    candidates=[r for r in rows if r['method']=='proposed'];candidates.sort(key=lambda r:r['psnr'])
    picks=[candidates[0],candidates[len(candidates)//2],candidates[-1]]
    (res/'figures').mkdir(exist_ok=True)
    for j,row in enumerate(picks):
        x,g=cache[row['id']];cfg=Config(**selected['proposed']);out,diag=enhance(x,config=cfg,diagnostics=True)
        images=[x,enhance(x,'closing',Config(**selected['closing'])),out,g]
        thumbs=[]
        for a in images:
            im=Image.fromarray(a);im.thumbnail((360,420));thumbs.append(im)
        canvas=Image.new('RGB',(1440,470),'#eeeeee');draw=ImageDraw.Draw(canvas)
        for i,(im,label) in enumerate(zip(thumbs,['Input','Closing','Proposed','Reference'])):
            canvas.paste(im,(360*i,35));draw.text((360*i+10,10),label,fill='black')
        draw.text((10,450),f"{row['id']} | selected by proposed PSNR rank: {['worst','median','best'][j]}",fill='black')
        canvas.save(res/'figures'/f'case_{j}.jpg',quality=95)
        if j==1:
            Image.fromarray(x).save(res/'figures'/'demo_input.png');Image.fromarray(out).save(res/'figures'/'demo_output.png');Image.fromarray(diag['background']).save(res/'figures'/'background.png');Image.fromarray(diag['mask']).save(res/'figures'/'background_mask.png')
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
