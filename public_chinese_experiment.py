"""All preselected public Chinese photos and fixed short-text OCR checks.

No PSNR/SSIM is computed for unpaired photos. OCR labels are short visual
transcriptions reviewed before OCR, not recognition output used as ground truth.
"""
import argparse,csv,hashlib,html,json,subprocess,tempfile,time
from pathlib import Path
import numpy as np,cv2
from PIL import Image,ImageOps,ImageDraw
from final_evaluation import configurations,process
from ocr_experiment import distance,norm
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data/public_chinese';OUT=ROOT/'results/public_chinese'
METHODS=['input','closing','proposed','refined'];MAX_SIDE=1600
cv2.setNumThreads(1)
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def images():
 manifest=json.loads((DATA/'manifest.json').read_text());base,frozen=configurations();OUT.mkdir(parents=True,exist_ok=True)
 rows=[];cards=[]
 for rec in manifest['images']:
  p=ROOT/rec['image']
  assert digest(p)==rec['sha256'],'Source checksum changed: '+rec['id']
  with Image.open(p) as im:
   raw_size=list(im.size);orientation=im.getexif().get(274,1);im=ImageOps.exif_transpose(im).convert('RGB');upright_size=list(im.size)
   im.thumbnail((MAX_SIDE,MAX_SIDE),Image.Resampling.LANCZOS);x=np.asarray(im)
  dest=OUT/'outputs'/rec['id'];dest.mkdir(parents=True,exist_ok=True)
  montage=Image.new('RGB',(1600,485),'white');draw=ImageDraw.Draw(montage)
  for j,m in enumerate(METHODS):
   start=time.perf_counter();y=process(x,m,base,frozen);elapsed=(time.perf_counter()-start)*1000
   Image.fromarray(y).save(dest/(m+'.png'))
   thumb=Image.fromarray(y);thumb.thumbnail((390,440));montage.paste(thumb,(j*400+(390-thumb.width)//2,32));draw.text((j*400+8,7),m,fill='black')
   rows.append({'id':rec['id'],'method':m,'width':x.shape[1],'height':x.shape[0],'raw_size':raw_size,'upright_size':upright_size,'exif_orientation':orientation,'processing_ms_observation':elapsed})
  comps=OUT/'comparisons';comps.mkdir(exist_ok=True);montage.save(comps/(rec['id']+'.jpg'),quality=95)
  card='<section><h2>'+html.escape(rec['id'])+'</h2><p>'+html.escape(rec.get('category',''))+' <a href="'+html.escape(rec['source_page'],quote=True)+'">来源</a></p><div class="grid">'
  for m in METHODS:card+='<figure><figcaption>'+html.escape(m)+'</figcaption><a href="outputs/'+rec['id']+'/'+m+'.png"><img src="outputs/'+rec['id']+'/'+m+'.png"></a></figure>'
  cards.append(card+'</div></section>');print('processed',rec['id'],x.shape,flush=True)
 (OUT/'image_results.json').write_text(json.dumps({'image_count':len(manifest['images']),'new_images':manifest['new_images'],'previously_available_images':manifest['previously_available_images'],'max_side':MAX_SIDE,'resize':'EXIF transpose, RGB conversion, Pillow LANCZOS thumbnail, common input for all methods','no_paired_reference':True,'selection':'all frozen manifest entries, no outcome-based exclusion','manifest_sha256':digest(DATA/'manifest.json'),'algorithm_sha256':frozen['algorithm_sha256'],'rows':rows},ensure_ascii=False,indent=2))
 (OUT/'index.html').write_text('<!doctype html><html lang="zh"><meta charset="UTF-8"><title>公开中文文档全部结果</title><style>body{font:16px system-ui;margin:28px;color:#203040}h1,h2{color:#003378}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}figure{margin:0}img{width:100%;max-height:650px;object-fit:contain}section{margin:35px 0;border-top:1px solid #ccd5df}figcaption{padding:8px;font-weight:bold}</style><h1>公开中文文档：全部15张对比</h1><p>顺序：原图、闭运算基线、原版前景抑制、文字增益保护版。点击图片查看完整处理尺寸。全部来自公开来源，无配准无阴影参考；不报告PSNR或SSIM。</p>'+''.join(cards)+'</html>',encoding='utf8')
def ocr():
 labels=json.loads((DATA/'rois.json').read_text());rows=[];croproot=OUT/'ocr_crops';croproot.mkdir(parents=True,exist_ok=True)
 for rec in labels['rois']:
  with Image.open(ROOT/rec['image']) as im:
   assert im.getexif().get(274,1)==1,'ROI coordinates require upright source';w,h=im.size
  for m in METHODS:
   im=Image.open(OUT/'outputs'/rec['image_id']/(m+'.png'));sx,sy=im.width/w,im.height/h
   box=tuple(round(v*(sx if j%2==0 else sy)) for j,v in enumerate(rec['box']));crop=im.crop(box);path=croproot/(rec['id']+'_'+m+'.png');crop.save(path)
   cmd=['tesseract',str(path),'stdout','-l','chi_sim+eng','--psm',str(rec.get('psm',6)),'--oem','1']
   pred=subprocess.run(cmd,capture_output=True,text=True,check=True).stdout;target=norm(rec['text']);err=distance(target,norm(pred))
   rows.append({'id':rec['id'],'image_id':rec['image_id'],'method':m,'characters':len(target),'errors':err,'cer':err/len(target),'reference':rec['text'],'prediction':pred,'raw_box':rec['box'],'evaluated_box':box,'psm':rec.get('psm',6)})
  print('OCR checked',rec['id'],flush=True)
 summary={m:{'errors':sum(r['errors'] for r in rows if r['method']==m),'characters':sum(r['characters'] for r in rows if r['method']==m),'pooled_cer':sum(r['errors'] for r in rows if r['method']==m)/sum(r['characters'] for r in rows if r['method']==m),'roi_mean_cer':float(np.mean([r['cer'] for r in rows if r['method']==m]))} for m in METHODS}
 models={}
 for lang in ['chi_sim','eng']:
  p=Path('/opt/homebrew/share/tessdata')/(lang+'.traineddata')
  if p.exists():models[lang]={'sha256':digest(p),'bytes':p.stat().st_size}
 result={'engine':subprocess.run(['tesseract','--version'],capture_output=True,text=True,check=True).stdout.splitlines()[0],'language':'chi_sim+eng','oem':1,'rois':len(labels['rois']),'distinct_images':len({r['image_id'] for r in labels['rois']}),'normalization':'NFKC, lowercase, keep alphanumeric including CJK, drop spaces and punctuation','scope':'small convenience sample of fixed short printed text; not full-page accuracy, not handwriting benchmark','annotation':'AI visual transcription and independent AI visual review of source crops; not human expert labels','rois_sha256':digest(DATA/'rois.json'),'models':models,'summary':summary,'rows':rows}
 (OUT/'ocr.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
 with (OUT/'ocr_per_roi.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=['id','image_id','method','characters','errors','cer']);w.writeheader();w.writerows({k:r[k] for k in w.fieldnames} for r in rows)
 print(json.dumps(summary,indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--stage',choices=['images','ocr','all'],default='all');a=p.parse_args()
 if a.stage in ('images','all'):images()
 if a.stage in ('ocr','all'):ocr()
