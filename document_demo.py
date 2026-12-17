"""Local single-job 文档阴影去除与文字保真增强系统 demo. Run from any working directory."""
import json
import tempfile
from pathlib import Path
import cv2
import gradio as gr
import numpy as np
from PIL import Image
from src.image_io import as_rgb
from src.local_correction import correct

cv2.setNumThreads(1)
ROOT = Path(__file__).resolve().parent
DATA = ROOT/'results/v3'
PARAMS = json.loads((DATA/'frozen.json').read_text())['parameters']
TEST = json.loads((DATA/'historical_test.json').read_text())

def run(photo, side, strength):
    try:
        if side not in [960,1600] or not 0 <= strength <= 1:
            raise ValueError('请检查输出尺寸和校正强度')
        x = as_rgb(photo, int(side))
        final,v2,v3,d,c = correct(x,float(strength))
    except (ValueError,TypeError) as ex:
        raise gr.Error(str(ex)) from ex
    target = Path(tempfile.mkdtemp(prefix='document-enhance-'))/'文档阴影去除与文字保真增强系统.png'
    Image.fromarray(final).save(target)
    label = '实验默认强度' if abs(strength-PARAMS[1])<1e-6 else '自定义强度'
    return (x,final),(v2,final),(v3,final),d['background'],np.rint(c*255).astype('uint8'),np.rint(d['stroke_weight']*255).astype('uint8'),str(target),f'{v3.shape[1]} × {v3.shape[0]} 像素 · {label} {strength:.2f} · 可下载 PNG'

EDGE=json.loads((ROOT/'results/local_correction/test.json').read_text())
CSS = '''
.gradio-container {max-width:1320px!important;margin:auto!important}
#intro {padding:20px 24px;background:#103657;border-radius:12px}
#intro h1,#intro p {color:white!important}
#intro h1 {font-size:26px!important;letter-spacing:1px}
#intro p {opacity:.85}
#process {background:#075d7e!important;color:white!important}
'''
with gr.Blocks(title='文档阴影去除与文字保真增强系统', analytics_enabled=False) as demo:
    gr.Markdown('# 文档阴影去除与文字保真增强系统\n上传讲义、试卷或笔记，拖动分隔线比较处理前后的纸面和笔画。照片在本机处理。',elem_id='intro')
    with gr.Tab('文档工作台'):
        with gr.Row():
            with gr.Column(scale=1):
                photo=gr.Image(label='文档照片',type='pil',image_mode=None,sources=['upload'],format='png',height=255)
                side=gr.Radio([960,1600],value=1600,label='最长边上限（像素）')
                power=gr.Slider(0,1,value=PARAMS[1],step=.05,label='校正强度',info='0 保留输入，0.85 为验证集选定值。')
                button=gr.Button('处理照片',variant='primary',elem_id='process')
            with gr.Column(scale=2):
                pair=gr.ImageSlider(label='左侧原图　／　右侧 V4 边界校正',interactive=False,height=425,format='png')
                status=gr.Markdown('处理后拖动分隔线，观察亮暗交界处和细小笔画。')
                file=gr.File(label='下载 V4 结果',interactive=False)
        samples=[ROOT/'results/public_chinese/outputs'/n/'input.png' for n in ['osr_Test015','osr_Test003','rapid_demo','osr_Test004']]
        gr.Examples([[str(f)] for f in samples if f.exists()],inputs=photo,label='试用公开样例，选中后点击处理照片')
    with gr.Tab('算法实验室'):
        gr.Markdown('在工作台处理照片后，可在这里对照两个版本。V2 对局部暗笔画减少提亮，V3 按背景亮度调整校正幅度，V4 进一步参考局部边缘修正阴影权重。')
        with gr.Row():
            compare=gr.ImageSlider(label='左 V2 文字保护　／　右 V4 边界校正',interactive=False,format='png',height=300)
            edge=gr.ImageSlider(label='左 V3 自适应　／　右 V4 边界校正',interactive=False,format='png',height=300)
        with gr.Row():
            bg,confidence,stroke=[gr.Image(label=n,interactive=False,format='png',height=235) for n in ['估计的纸面光照','阴影权重 · 越白校正越强','暗笔画分数 · 越白保护越强']]
        gr.Markdown('V3 的基础权重来自背景相对亮度。背景亮度比第 95 百分位低 2.5% 以内时不校正，低 50% 及以上时权重为 1，中间平滑过渡。V4 再根据局部边缘调整权重。深色图案也可能被当成阴影。')
    with gr.Tab('实验结果'):
        gr.Markdown('## 176 张 OSR 配对照片上的平均结果\n固定历史测试集，最长边 960 像素，逐图等权平均。下表使用默认参数，上传照片不会改变这些数值。')
        gr.Dataframe(headers=['指标','V2 文字保护','V3 自适应','V4 边界校正'],value=[[name,*[round(TEST[m][k],4) for m in ['V2','V3']],round(EDGE['edge'][k],4)] for k,name in [('psnr','PSNR ↑ (dB)'),('ssim','SSIM ↑'),('mae','全图 MAE ↓'),('foreground_mae','前景 MAE ↓'),('shadow_mae','阴影 MAE ↓'),('nonshadow_mae','非阴影 MAE ↓')]],interactive=False)
        gr.Markdown('V3 到 V4 的边界误差从 17.37 降至 16.87。正常区域的原图误差为 15.11，V4 仍有过度提亮。测试集曾用于前期问题分析，自拍数据将另行评估。')
    outputs=[pair,compare,edge,bg,confidence,stroke,file,status]
    button.click(run,[photo,side,power],outputs,api_name='process')
    for item in (photo,side,power):
        item.change(lambda: (None,)*7+('输入已更新，请点击处理照片。',),None,outputs,api_name=False)

if __name__=='__main__':
    demo.queue(default_concurrency_limit=1).launch(server_name='127.0.0.1',server_port=7862,share=False,css=CSS,theme=gr.themes.Soft(primary_hue='teal'))
