"""Controlled OCR evaluation on explicitly synthetic English pages with known text."""
import json,subprocess,tempfile,unicodedata
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
from src.shadow import enhance,Config
ROOT=Path(__file__).resolve().parent
TEXTS=[
'Document images contain both text and background. A shadow changes the light but should not change the words.',
'Local illumination varies across a photographed page. A useful method preserves thin strokes and small letters.',
'This experiment uses generated pages with exact text labels. Synthetic results do not prove real camera accuracy.',
'We compare the original image with corrected outputs. All settings are fixed before the evaluation begins.',
'The bright region provides a background reference. Large dark figures may violate the light paper assumption.',
'Image quality and reading accuracy measure different things. A higher contrast image may lose important details.',
'The filter estimates a smooth background from nearby samples. Foreground pixels receive a smaller weight.',
'Noise becomes more visible after strong brightening. Limiting the gain can reduce extreme amplification.',
'The report includes successful examples and failure cases. Every numerical result comes from saved experiments.',
'A page with uniform lighting should remain stable. Reflective paper and saturated pixels require other methods.',
'Validation and testing use different document groups. Images of the same page must stay in the same split.',
'Please inspect both the full document and the small text. Preserve the original image for later comparison.'
]
def distance(a,b):
 prev=list(range(len(b)+1))
 for i,c in enumerate(a):
  cur=[i+1]
  for j,d in enumerate(b):cur.append(min(cur[-1]+1,prev[j+1]+1,prev[j]+(c!=d)))
  prev=cur
 return prev[-1]
def norm(x):return ''.join(c.lower() for c in unicodedata.normalize('NFKC',x) if c.isalnum())
def main():
 fontpath='/System/Library/Fonts/Supplemental/Arial.ttf'
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--font',default=fontpath);a=ap.parse_args()
 font=ImageFont.truetype(a.font,24);cfg=Config(**json.loads((ROOT/'results/frozen_config.json').read_text())['proposed'])
 root=ROOT/'data/synthetic_ocr';root.mkdir(exist_ok=True)
 rows=[];rng=np.random.default_rng(901)
 import textwrap
 for i,text in enumerate(TEXTS):
  ref=Image.new('RGB',(900,320),(240,240,240));draw=ImageDraw.Draw(ref)
  for j,line in enumerate(textwrap.wrap(text,62)):draw.text((40,45+45*j),line,font=font,fill=(30,30,30))
  for strength in [.45,.7,.85]:
   yy,xx=np.mgrid[:320,:900];field=1-strength*(1/(1+np.exp((xx-480)/35)))*(.8+.2*np.cos(yy/100))
   x=np.uint8(np.clip(np.asarray(ref)*field[:,:,None]+rng.normal(0,.8,(320,900,3)),0,255))
   name=f'{i:02d}_{strength}';Image.fromarray(x).save(root/(name+'.png'))
   for m in ['clean','input','closing','proposed']:
    out=np.asarray(ref) if m=='clean' else enhance(x,m,Config(**json.loads((ROOT/'results/frozen_config.json').read_text())['closing']) if m=='closing' else cfg)
    with tempfile.TemporaryDirectory() as td:
     p=Path(td)/'image.png';Image.fromarray(out).save(p)
     pred=subprocess.run(['tesseract',str(p),'stdout','-l','eng','--psm','6'],capture_output=True,text=True,check=True).stdout
    target=norm(text);errors=distance(target,norm(pred))
    rows.append({'id':name,'method':m,'errors':errors,'characters':len(target),'cer':errors/len(target),'text':text,'prediction':pred})
  print('OCR page',i,flush=True)
 summary={m:sum(r['errors'] for r in rows if r['method']==m)/sum(r['characters'] for r in rows if r['method']==m) for m in ['clean','input','closing','proposed']}
 (ROOT/'results/ocr.json').write_text(json.dumps({'kind':'synthetic English only','pages':12,'shadowed_images':36,'engine':subprocess.run(['tesseract','--version'],capture_output=True,text=True).stdout.splitlines()[0],'normalization':'NFKC; lowercase; alphanumeric only; pooled edit distance / pooled GT characters','summary':summary,'rows':rows},indent=2))
 print(summary)
if __name__=='__main__':main()
