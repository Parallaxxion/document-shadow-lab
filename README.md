# 文档阴影去除与文字保真增强系统

用一张手机照片比较文档光照校正前后的差异。当前交接版本为 2026-12-17。先运行 **studio_server.py**，再读 [交接清单](HANDOFF.md)。旧入口 app.py 和 document_demo.py 仅为复现保留。

## 五分钟内启动

建议 Python 3.12 或 3.13。开发机用 macOS、Python 3.14，requirements-lock.txt 记录原环境。Windows 用 py 代替 python3，激活命令为 .venv/Scripts/activate。

```sh
git clone https://github.com/Parallaxxion/document-shadow-lab.git
cd document-shadow-lab
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python studio_server.py
```

打开 http://127.0.0.1:7864/ 。默认仅本机访问，Ctrl+C 退出。无原始数据时自动展示合成样例。可直接拖入本地照片，支持 JPG、PNG、WebP，16 MB 和 3200 万像素以内。输入在本机内存处理。可下载单页 PDF 或 PNG。识别预处理只输出图像，文字识别实验另行运行。

阅读增强默认 V4、强度 0.85。识别预处理默认 V2、强度 1。切换实验室查看背景、笔画权重、直方图和版本对比。默认最长边 1600，复现实验选 960。

## 当前结果

OSR 已查看过的 176 张测试图，16 个文档编号组，按图等权。SSIM 和 PSNR 越高越好，MAE 越低越好。

|方法|PSNR (dB)|SSIM|阴影 MAE|正常 MAE|
|---|---:|---:|---:|---:|
|原图|17.362|0.9003|56.07|15.11|
|V2 笔画保护|18.383|0.9132|27.04|28.29|
|统一减弱对照|19.535|0.9194|20.34|26.17|
|V3 自适应|22.027|0.9279|18.57|17.09|
|V4 边界校正|22.128|0.9293|18.25|16.92|

V4 仍会改变正常纸面。颜色保护候选在验证集上退化，未采用。47 个公开照片参考字符的 OCR 编辑错误数为原图 23、V2 12、V3 和 V4 各 17。极小样本，不能外推。详见 [逐图数据](results/local_correction/test.csv)、[OCR 结果](results/chinese_v4/summary.json) 和 [算法记录](results/local_correction/实验与答辩要点.txt)。

## 逐步复现

先备份 results 或另建克隆，脚本会覆盖同名输出。下面按行串行运行。仅演示无需下载数据、安装 OCR 或指定字体。

```sh
python -m unittest discover -s tests
python smoke_studio.py
python prepare_data.py --download
python scripts/prepare_public_chinese.py --download
python public_chinese_experiment.py --stage images
python evaluate_v3.py
python evaluate_local.py
python evaluate_chinese.py
```

下载依赖上游可用性。核对 data/source_hashes.json 与原始版本差异。中文评测需 Tesseract 5、chi_sim 和 eng，执行前设置 REPORT_FONT 为可用中文字体文件绝对路径。原合成评测使用 STHEITI.ttf，替换字体会改变结果。原始数据由 [OSR](https://github.com/BingshuCV/DocumentShadowRemoval) 等来源提供，见 [来源清单](data/public_chinese/manifest.json)，使用时遵守各自许可。仓库不再分发第三方原始素材。
