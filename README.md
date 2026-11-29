# TCHAT：热带气旋近地面风场降尺度

本仓库是论文 [*Downscaling of Tropical Cyclone Surface Wind Fields With a Hybrid Attention Transformer*](https://doi.org/10.1029/2025JH001170) 的配套代码。

**作者：** Chunhua Wang、Dazhi Xi、Na He、Shuai Wang、Kekuan Chu  
**期刊：** *Journal of Geophysical Research: Machine Learning and Computation*，3，e2025JH001170（2026）  
**DOI：** [10.1029/2025JH001170](https://doi.org/10.1029/2025JH001170)

## 方法简介

TCHAT 将 Hybrid Attention Transformer 用于热带气旋近地面风场的五倍空间降尺度。模型采用 `u`、`v`、`wind`、`pres`、`mask` 五通道输入，输出高分辨率的 `u`、`v`、`wind` 三通道。原始 HAT 模型见 [Chen 等人的论文](https://arxiv.org/abs/2205.04437)及其[代码仓库](https://github.com/XPixelGroup/HAT)。

## 项目结构

```text
TCHAT/
├── meteor_sr/
│   ├── TCHAT/
│   │   ├── hat/                  # TCHAT 网络、数据读取与运行入口
│   │   ├── options/train/       # 训练配置
│   │   ├── options/test/        # 测试、推理配置
│   │   ├── train.sh
│   │   ├── test.sh
│   │   └── infer.sh
│   └── BasicSR/                  # 本地依赖框架与第三方许可
├── src/analysis/plot_era5_pred.py
├── data/                         # 用户按配置准备输入文件
└── README.md
```

## 环境安装

以下命令均从仓库根目录执行。先创建并激活独立环境：

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

按 [PyTorch 官方安装指引](https://pytorch.org/get-started/locally/)为自己的 GPU 和驱动安装相互匹配的 PyTorch 与 torchvision，再安装工程其余依赖。本仓库已包含所需的本地 BasicSR，三个运行脚本会优先从 `meteor_sr/BasicSR/` 导入，不需要另行下载或安装 BasicSR。

```bash
python -m pip install -r meteor_sr/TCHAT/requirements.txt
```

可检查导入路径：

```bash
PYTHONPATH="$PWD/meteor_sr/TCHAT:$PWD/meteor_sr/BasicSR" python -c "import basicsr, hat; print(basicsr.__file__); print(hat.__file__)"
```

运行前可检查 PyTorch 是否能识别 GPU：

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.device_count())"
```

## 预训练模型权重

最终生成器权重统一命名为 `TCHAT_pretrained.pth`，可从 [v1.0.0 Release](https://github.com/Ventiii/TCHAT/releases/tag/v1.0.0) 的[权重附件](https://github.com/Ventiii/TCHAT/releases/download/v1.0.0/TCHAT_pretrained.pth)下载。获得权重后放置在 `meteor_sr/TCHAT/checkpoints/TCHAT_pretrained.pth`。测试和推理配置均严格加载其中的 `params_ema`。

下载后可校验文件完整性：

```bash
sha256sum meteor_sr/TCHAT/checkpoints/TCHAT_pretrained.pth
```

预期 SHA256：`4cea1dd6de1cc68486226545e59b45e84394764a658e0c0aea488b39dbf2f867`。

## 模型训练

训练配置为 [`options/train/train_TCHAT.yml`](meteor_sr/TCHAT/options/train/train_TCHAT.yml)。从仓库根目录运行：

```bash
bash meteor_sr/TCHAT/train.sh
```

脚本从随机初始化开始，不恢复既有训练状态。配置中的相对路径以 `meteor_sr/TCHAT/` 为基准；按自己准备的文件位置修改 `dataroot_lq`、`dataroot_gt`、`meta_info_file`。输入与目标按各变量分别存为同名 `.npy` 文件；训练还需配置中指定的中心位置及掩膜通道。可把其他 YAML 路径作为脚本第一个参数传入。

## 模型测试

测试配置为 [`options/test/test_TCHAT.yml`](meteor_sr/TCHAT/options/test/test_TCHAT.yml)。放置预训练权重并调整配对输入路径后运行：

```bash
bash meteor_sr/TCHAT/test.sh
```

此入口读取配对文件、执行模型前向并保存结果；公开测试配置不计算 PSNR、SSIM、MSE 等定量指标。

## 模型推理

推理配置为 [`options/test/infer_TCHAT.yml`](meteor_sr/TCHAT/options/test/infer_TCHAT.yml)，不需要目标真值。默认分别读取 `data/inference/NA/` 与 `data/inference/WP/`，每个目录下按 `u/`、`v/`、`wind/`、`pres/`、`mask/` 存放同名二维 `.npy` 文件；变量顺序及归一化范围见配置。默认输入尺寸为 32×32，输出为 160×160。若仅使用一个海盆或其他目录，可编辑 YAML 中的 `datasets` 和 `dataroot_lq`。

```bash
bash meteor_sr/TCHAT/infer.sh
```

推理结果按变量保存为 `.npy` 文件，默认位于 `meteor_sr/TCHAT/results/TCHAT_infer/visualization/{NA,WP}/{u,v,wind}/`。

## 推理结果可视化

[`plot_era5_pred.py`](src/analysis/plot_era5_pred.py) 读取已保存的输入与预测风速，使用相同色标绘制并排对比图：

```bash
python src/analysis/plot_era5_pred.py --basin NA
```

默认图片保存于 `outputs/figures/`。可用 `--sample` 指定文件名，用 `--input-root`、`--results-root`、`--output` 覆盖默认路径。脚本不计算评估指标。

## 代码与模型可用性

公开目录提供训练、配对测试、无真值推理和可视化代码。最终权重已作为 v1.0.0 Release 附件发布。本地 `release_assets/` 仅用于发布准备，已被 Git 忽略。该权重只包含生成器的 `params` 和 `params_ema`；完整恢复原训练还需其他训练状态。原始数据及数据集划分名单不随仓库发布。

TCHAT 自有代码采用 [Apache-2.0](LICENSE)；预训练模型权重单独采用 [CC BY-NC 4.0](MODEL_LICENSE.md)，其[正式许可文本](LICENSES/CC-BY-NC-4.0.txt)随仓库提供。第三方代码仍受各自原有许可约束。

## 致谢及第三方代码

本项目基于 [HAT](https://github.com/XPixelGroup/HAT) 和 [BasicSR](https://github.com/XPixelGroup/BasicSR)。两者的上游许可及 BasicSR 所含第三方代码声明保存在各自目录；其中保留的 DiffJPEG 代码另附[原始 MIT 许可](meteor_sr/BasicSR/LICENSE/LICENSE-DiffJPEG)。根目录的代码许可不覆盖这些原有许可与版权声明。

## 论文引用

```bibtex
@article{Wang2026TCHAT,
  author  = {Wang, Chunhua and Xi, Dazhi and He, Na and Wang, Shuai and Chu, Kekuan},
  title   = {Downscaling of Tropical Cyclone Surface Wind Fields With a Hybrid Attention Transformer},
  journal = {Journal of Geophysical Research: Machine Learning and Computation},
  year    = {2026},
  volume  = {3},
  pages   = {e2025JH001170},
  doi     = {10.1029/2025JH001170}
}
```
