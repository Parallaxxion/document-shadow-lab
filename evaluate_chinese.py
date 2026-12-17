"""Serial OCR of frozen photo regions and a separate controlled rendering study."""
from pathlib import Path
import json, csv, subprocess, hashlib, os
from PIL import Image,ImageDraw,ImageFont
import numpy as np
from src.local_correction import correct
from src.image_io import as_rgb
from ocr_experiment import norm,distance
import cv2
cv2.setNumThreads(1)
root=Path(__file__).resolve().parent
out=root/'results/chinese_v4'
out.mkdir(exist_ok=True)
rows=[]
def assess(kind,key,x,labels):
    final,v2,v3,_,_=correct(x)
    for m,y in [('input',x),('V2',v2),('V3',v3),('V4',final)]:
        for ident,box,txt in labels:
            path=out/f'{kind}_{ident}_{m}.png'
            Image.fromarray(y).crop(box).save(path)
            pred=subprocess.run(['tesseract',str(path),'stdout','-l','chi_sim+eng','--psm','6','--oem','1'],capture_output=True,text=True,check=True).stdout.strip()
            ref=norm(txt)
            rows.append(dict(source=kind,page=key,region=ident,method=m,characters=len(ref),errors=distance(ref,norm(pred)),reference=txt,prediction=pred))
labels=root/'data/public_chinese/rois.json'
rois=json.loads(labels.read_text())['rois']
for key in sorted({r['image_id'] for r in rois}):
    regions=[r for r in rois if r['image_id']==key]
    f=root/regions[0]['image']
    x=as_rgb(f,1600)
    with Image.open(f) as im:w,h=im.size
    assess('photo',key,x,[(r['id'],tuple(round(v*(x.shape[1]/w if j%2==0 else x.shape[0]/h)) for j,v in enumerate(r['box'])),r['text']) for r in regions])
lines=[
'早晨窗边的光线照在桌面上，书页右侧留下一片阴影。',
'图书馆将于星期五下午开放新的自习区域。',
'课程实验需要记录输入条件、处理过程和观察结果。',
'比较两幅照片时，请注意细小笔画是否仍然清晰。',
'同一张纸上的文字可能受到不同方向的光照。',
'本次活动预计有三十名同学参加，请提前到场。',
'图像的灰度分布可以帮助我们了解画面的明暗变化。',
'使用手机拍摄讲义时，手掌容易遮挡上方的光源。',
'如果纸面出现反光，可以调整相机角度后重新拍摄。',
'计算平均误差前，应检查两幅图像的位置是否对齐。',
'阅读下面的材料，结合课堂讨论回答相关问题。',
'实验结束后请整理设备，并将原始数据妥善保存。']
fontpath=os.environ.get('REPORT_FONT') or str(next(Path('/System/Library/AssetsV2').rglob('STHEITI.ttf')))
for i,size in enumerate([19,23,28]):
    im=Image.new('RGB',(860,245),'#f7f5ef')
    draw=ImageDraw.Draw(im)
    group=lines[4*i:4*i+4]
    for j,t in enumerate(group):draw.text((24,18+j*54),t,font=ImageFont.truetype(fontpath,size),fill='#292a30')
    yy,xx=np.indices((245,860))
    for name,light in [('clean',1.),('soft',.32+.68*xx/860),('hard',np.where(xx+yy*.5<470,.4,1.)),('deep',.21+.79*np.clip((xx-180)/350,0,1))]:
        x=np.rint(np.asarray(im)*np.asarray(light)[...,None]).astype('uint8')
        assess(name,i,x,[(str(i),(0,0,860,245),''.join(group))])
with (out/'details.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
summary={}
for kind in sorted({r['source'] for r in rows}):
    summary[kind]={}
    for m in ['input','V2','V3','V4']:
        subset=[r for r in rows if r['source']==kind and r['method']==m]
        n=sum(r['characters'] for r in subset);e=sum(r['errors'] for r in subset)
        summary[kind][m]=[e,n,round(e/n,5)]
print(summary)
(out/'summary.json').write_text(json.dumps(dict(columns=['errors','reference_characters','pooled_CER'],summary=summary,roi_sha256=hashlib.sha256(labels.read_bytes()).hexdigest(),engine=subprocess.check_output(['tesseract','--version'],text=True).splitlines()[0],font=Path(fontpath).name,scope='photo: 5 previously seen AI-transcribed regions; other conditions repeat the same synthetic text on three pages, no real-world accuracy inference'),indent=2))
