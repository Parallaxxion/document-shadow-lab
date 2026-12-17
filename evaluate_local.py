from final_evaluation import ROOT,load,cv2,np,json,csv,Image,metrics,region_mae
from src.local_correction import variants
import hashlib
out=ROOT/'results/local_correction'
out.mkdir(exist_ok=True)
def evaluate(split,methods):
    rows=[]
    for r in json.loads((ROOT/'data/manifest.json').read_text()):
        if (r['split']=='test')!=(split=='test'):continue
        x,g=load(ROOT/r['input']),load(ROOT/r['reference'])
        m=cv2.imread(str(next((ROOT/'data/raw').glob('Control_Mask*/'+r['id']+'.png'))),0)
        m=cv2.resize(m,x.shape[1::-1],interpolation=cv2.INTER_NEAREST)>127
        ring=cv2.morphologyEx(m.astype('uint8'),cv2.MORPH_GRADIENT,np.ones((11,11),'uint8'))>0
        colored=np.ptp(g,axis=2)>60
        for name,y in variants(x):
            if name not in methods:continue
            delta=y.astype('float32')-g
            rows.append(dict(id=r['id'],group=r['group'],method=name,**metrics(y,g),**region_mae(y,g,m),boundary=float(np.abs(delta[ring]).mean()) if ring.any() else None,chroma=float(np.abs(delta[colored]-delta[colored].mean(1,keepdims=True)).mean()) if colored.sum()>=100 else None))
    with (out/(split+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    s={n:{k:float(np.mean(v)) if (v:=[r[k] for r in rows if r['method']==n and r[k]!=None]) else None for k in list(rows[0])[3:]} for n in methods}
    (out/(split+'.json')).write_text(json.dumps(s,indent=2))
    print(s,flush=True)
    return s
if __name__=='__main__':
    s=evaluate('validation',['uniform','V3','edge','color','both'])
    b=s['V3']
    ok=[n for n in ['edge','color','both'] if s[n]['boundary']<=b['boundary'] and s[n]['chroma']<=b['chroma'] and s[n]['psnr']>=b['psnr'] and s[n]['foreground_mae']<=b['foreground_mae']]
    pick=max(ok,key=lambda n:s[n]['psnr'],default='V3')
    (out/'selection.json').write_text(json.dumps(dict(selected=pick,valid=ok,rule='no regression on validation boundary MAE, chroma error, PSNR and foreground MAE; maximize PSNR',sha256=hashlib.sha256((ROOT/'src/local_correction.py').read_bytes()).hexdigest()),indent=2))
    evaluate('test',list(dict.fromkeys(['uniform','V3',pick])))
