"""Local document demonstration. No uploaded content is persisted by the app."""
import base64, io, threading
from pathlib import Path
import cv2
from PIL import Image
from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse,JSONResponse,Response
from starlette.concurrency import run_in_threadpool
from src.image_io import as_rgb
from src.scan import scan
from src.hd import hd
from src.natural import fine
from src.local_correction import correct

ROOT=Path(__file__).resolve().parent
SAMPLES=['osr_Test015','osr_Test003','osr_Test004','rapid_demo']
app=FastAPI(docs_url=None,redoc_url=None,openapi_url=None)
lock=threading.Lock()
cv2.setNumThreads(1)

@app.get('/sample/{index}')
def sample(index:int):
    if index not in range(len(SAMPLES)):raise HTTPException(404)
    path=ROOT/'results/public_chinese/outputs'/SAMPLES[index]/'input.png'
    if path.exists():return FileResponse(path)
    import numpy as np
    y,x=np.indices((720,960))
    page=np.full((720,960,3),246,np.uint8)
    cv2.putText(page,'DOCUMENT   /   SAMPLE 0'+str(index+1),(58,90),0,1.25,(25,50,70),3)
    for i in range(12):
        cv2.putText(page,f'{i+1:02d}    Image processing    /    Local illumination    {i*7:03d}',(60,154+i*44),0,.87,(32,32,32),2)
    shade=[np.clip((x+y-450)/700,0,1),x/960,(y/720)**2,(x+.3*y>540).astype(float)][index]
    buf=io.BytesIO()
    Image.fromarray(np.rint(page*(1-.6*shade[...,None])).astype('uint8')).save(buf,'PNG')
    return Response(buf.getvalue(),media_type='image/png')

def encode(x):
    buf=io.BytesIO()
    Image.fromarray(x).save(buf,'PNG',compress_level=2)
    return 'data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()

def process(data,side,power,lab,mode,pdf):
    with lock:
        try:
            with Image.open(io.BytesIO(data),formats=['JPEG','PNG','WEBP']) as im:
                if im.width*im.height>32000000:raise ValueError()
                x=as_rgb(im,side)
        except (OSError,ValueError,Image.DecompressionBombError,SyntaxError) as exc:
            raise HTTPException(422,'请使用有效的 JPG、PNG 或 WebP 图片，像素不超过 3200 万。') from exc
        if lab or mode in ('reading','ocr'):
            y,v2,v3,d,w=correct(x,power)
        if mode=='hd':
            output=hd(x,power)
        elif mode=='natural':
            output=fine(x,power)
        elif mode=='scan':
            output=scan(x,power)
        elif mode=='ocr':
            import numpy as np
            output=np.rint(x+power*(v2.astype(np.float32)-x)).astype('uint8')
        else:
            output=y
        if pdf:
            buf=io.BytesIO()
            Image.fromarray(output).save(buf,'PDF',resolution=150,quality=95)
            return buf.getvalue()
        result=dict(original=encode(x),output=encode(output),width=x.shape[1],height=x.shape[0])
        if lab:
            result["reading"]=encode(y) if mode!="reading" else result["output"]
            result['v5']=encode(scan(x))
            result['natural']=encode(fine(x))
            white,bg,mask=hd(x,diagnostics=True)
            result.update(hd=encode(white),paper=encode(bg),mask=encode(mask))
            from studio_lab import inspect_stages
            result.update(inspect_stages(x,power,encode))
        return result

@app.post('/process')
async def api(request:Request,side:int=1600,power:float=.85,lab:bool=False,mode:str="reading",pdf:bool=False):
    if mode not in ("reading","ocr","scan","hd","natural") or side not in (960,1600,2400) or not 0<=power<=1:raise HTTPException(422,'参数超出范围')
    raw=bytearray()
    async for block in request.stream():
        if len(raw)+len(block)>16*1024**2:raise HTTPException(413,'图片超过 16 MB，请先缩小。')
        raw.extend(block)
    result=await run_in_threadpool(process,raw,side,power,lab,mode,pdf)
    if pdf:
        return Response(result,media_type='application/pdf',headers={'Cache-Control':'no-store'})
    return JSONResponse(result,headers={'Cache-Control':'no-store'})

app.mount('/',StaticFiles(directory=ROOT/'studio',html=True))
if __name__=='__main__':
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=7886,access_log=False)
