"""Process one photo. Config/data lookup does not depend on the working directory."""
import argparse
import json
from pathlib import Path
from PIL import Image
from src.image_io import as_rgb
from src.shadow import Config, enhance
from src.refined import enhance_refined

ROOT = Path(__file__).resolve().parent


def main(argv=None):
    parser = argparse.ArgumentParser(description='文档阴影去除；默认保留输入尺寸，不覆盖原图')
    parser.add_argument('input', type=Path, help='输入照片路径（相对当前目录）')
    parser.add_argument('output', type=Path, help='输出图片路径，如 output/result.png')
    parser.add_argument('--method', default='refined', choices=['refined', 'proposed', 'closing', 'gamma', 'clahe'])
    parser.add_argument('--max-side', type=int, default=0, help='最长边上限，0 表示原尺寸')
    parser.add_argument('--overwrite', action='store_true', help='允许覆盖已有输出文件，仍禁止覆盖输入原图')
    args = parser.parse_args(argv)
    try:
        if args.input.resolve() == args.output.resolve():
            raise ValueError('输出路径不能与输入原图相同')
        if args.output.exists() and not args.overwrite:
            raise ValueError('输出文件已存在；请换文件名或使用 --overwrite')
        selected = json.loads((ROOT / 'results/frozen_config.json').read_text())
        x = as_rgb(args.input, max_side=args.max_side)
        if args.method == 'refined':
            frozen = json.loads((ROOT / 'results/refinement_validation/frozen_refined_config.json').read_text())
            result = enhance_refined(x, Config(**frozen['config']), protection=frozen['protection'])
        else:
            cfg = Config(**selected['closing' if args.method == 'closing' else 'proposed'])
            result = enhance(x, args.method, cfg)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(result).save(args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f'{args.output.resolve()} | {result.shape[1]} × {result.shape[0]} | {args.method}')


if __name__ == '__main__':
    main()
