"""Local browser demonstration; image processing stays on this machine."""
from dataclasses import replace
from pathlib import Path
import argparse
import json
import tempfile
import gradio as gr
from PIL import Image
from src.image_io import as_rgb
from src.shadow import enhance, Config
from src.refined import enhance_refined

ROOT = Path(__file__).resolve().parent
METHODS = [('文字增益保护版', 'refined'), ('前景筛选背景估计（原版）', 'proposed'), ('闭运算背景校正（基线）', 'closing')]
FROZEN = json.loads((ROOT / 'results/frozen_config.json').read_text())
REFINED = json.loads((ROOT / 'results/refinement_validation/frozen_refined_config.json').read_text())
DEFAULT_GAIN = REFINED['config']['max_gain']


def process(image, method, strength, max_side=1600):
    """Headless entry point shared with tests; returns result, background and mask."""
    try:
        if method not in {'refined', 'proposed', 'closing'}:
            raise ValueError('请选择有效的处理方法')
        if not 1 <= float(strength) <= 5:
            raise ValueError('最大亮度增益须在 1–5 之间')
        x = as_rgb(image, max_side=int(max_side))
        if method == 'refined':
            cfg = replace(Config(**REFINED['config']), max_gain=float(strength))
            out, diag = enhance_refined(x, cfg, protection=REFINED['protection'], diagnostics=True)
        else:
            cfg = replace(Config(**FROZEN[method]), max_gain=float(strength))
            out, diag = enhance(x, method, cfg, diagnostics=True)
        return out, diag['background'], diag['mask']
    except (ValueError, TypeError, OverflowError) as exc:
        raise gr.Error(str(exc)) from exc


def process_for_ui(image, method, strength, max_side):
    out, background, mask = process(image, method, strength, max_side)
    # Gradio serves a copy from its local cache. Preserve the uploaded original.
    target = Path(tempfile.mkdtemp(prefix='document-shadow-')) / 'enhanced.png'
    Image.fromarray(out).save(target)
    message = f'已处理：{out.shape[1]} × {out.shape[0]} 像素。点击下方文件保存 PNG 结果。'
    return out, background, mask, str(target), message


with gr.Blocks(title='文档阴影去除') as demo:
    gr.Markdown('# 文档阴影去除与文字保真增强\n上传讲义、书页或笔记照片，对比阴影处理前后。适用于浅色、近似平整的纸张。')
    with gr.Row():
        inp = gr.Image(label='上传文档照片', type='pil', image_mode=None, sources=['upload'], format='png')
        out = gr.Image(label='处理结果', format='png', interactive=False, buttons=['download', 'fullscreen'])
    with gr.Row():
        method = gr.Radio(METHODS, value='refined', label='处理方法')
        gain = gr.Slider(1, 5, value=DEFAULT_GAIN, step=.1, label='最大亮度增益')
        max_side = gr.Dropdown([960, 1600, 3000], value=1600, label='输出最长边上限（像素）')
    gr.Markdown('默认仅缩小超过 1600 像素的图片，与公开中文补充实验一致。文字增益保护版减弱暗笔画上的额外提亮，各方法仍存在取舍，可切换对比。参数在 960 像素配对图上选定，反光、大片深色图案和严重欠曝可能处理不佳。')
    button = gr.Button('去除阴影', variant='primary')
    status = gr.Textbox(label='处理状态', interactive=False)
    download = gr.File(label='保存处理结果（PNG）', interactive=False)
    with gr.Accordion('查看背景估计与有效背景区域', open=False):
        with gr.Row():
            bg = gr.Image(label='估计背景', interactive=False)
            mask = gr.Image(label='参与背景估计的区域', interactive=False)
    button.click(process_for_ui, [inp, method, gain, max_side], [out, bg, mask, download, status], api_name='enhance')
    example = ROOT / 'results/figures/demo_input.png'
    if example.exists():
        gr.Examples([[str(example)]], inputs=inp)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='启动本地文档阴影去除演示')
    parser.add_argument('--port', type=int, default=7860)
    args = parser.parse_args()
    demo.queue(default_concurrency_limit=1).launch(server_name='127.0.0.1', server_port=args.port, share=False, inbrowser=False)
