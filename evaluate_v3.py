"""Serial validation, freeze selection, then evaluate historical paired images."""
from final_evaluation import ROOT, configurations, region_mae, load, metrics, cv2, np, Image, json, csv, hashlib
from src.adaptive import adaptive, blend
from pathlib import Path
out=ROOT/'results/v3'
out.mkdir(exist_ok=True)
def save(name,obj):
    (out/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2))
def evaluate(records, options, stage):
    rows=[]
    for r in records:
        x,g=load(ROOT/r['input']),load(ROOT/r['reference'])
        mask=np.asarray(Image.open(next((ROOT/'data/raw').glob('Control_Mask*/'+r['id']+'.png'))).convert('L'))
        mask=cv2.resize(mask,x.shape[1::-1],interpolation=cv2.INTER_NEAREST)>127
        _,base,d,_=adaptive(x,.25,1)
        for name,params in options.items():
            y=base if params is None else blend(x,d,*params)[0]
            rows.append(dict(id=r['id'],group=r['group'],method=name,**metrics(y,g),**region_mae(y,g,mask)))
    with (out/(stage+'.csv')).open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    result={m:{k:float(np.mean([r[k] for r in rows if r['method']==m and r[k]!=None])) for k in list(rows[0])[3:]} for m in options}
    save(stage+'.json',result)
    print(stage,result,flush=True)
    return result
if __name__=='__main__':
    configurations()
    records=json.loads((ROOT/'data/manifest.json').read_text())
    val=[r for r in records if r['split']!='test']
    test=[r for r in records if r['split']=='test']
    assert len(val)==61 and len(test)==176 and not {r['group'] for r in test}&{r['group'] for r in val}
    options={'V2':None, 'A':(.20,1),'B':(.35,1),'C':(.35,.85),'D':(.50,.85)}
    stats=evaluate(val,options,'validation')
    b=stats['V2']
    valid=[k for k,v in stats.items() if v['nonshadow_mae']<b['nonshadow_mae'] and v['shadow_mae']<=b['shadow_mae']+2 and v['foreground_mae']<=b['foreground_mae'] and v['psnr']>=b['psnr']]
    assert valid,'No candidate passed validation'
    best=max(valid,key=lambda k:stats[k]['psnr'])
    save('frozen.json',dict(candidates=options,selected=best,parameters=options[best],rule='lower nonshadow MAE, shadow MAE increase <=2, foreground MAE no worse, PSNR no worse; maximize PSNR',sha256=hashlib.sha256((ROOT/'src/adaptive.py').read_bytes()).hexdigest()))
    evaluate(test,{'V2':None,'V3':options[best]},'historical_test')
