"""Plot ERA5 and saved TCHAT wind predictions from an inference run."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="绘制 ERA5 与 TCHAT 推理结果的风速对比图")
    parser.add_argument("--basin", choices=("NA", "WP"), default="NA")
    parser.add_argument("--sample", help="样本文件名，例如 sample.npy；默认使用首个共同文件")
    parser.add_argument("--input-root", type=Path, help="ERA5 输入根目录；默认使用项目 data/inference/<basin>")
    parser.add_argument("--results-root", type=Path, help="BasicSR 推理 visualization 根目录")
    parser.add_argument("--output", type=Path, help="图片输出路径")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_root = args.input_root or PROJECT / "data/inference" / args.basin
    results_root = args.results_root or (
        PROJECT / "meteor_sr/TCHAT/results/TCHAT_infer/visualization"
    )
    era5_dir = input_root / "wind"
    pred_dir = results_root / args.basin / "wind"

    if args.sample:
        name = Path(args.sample).name
        if name != args.sample or not name.endswith(".npy"):
            raise ValueError("--sample 必须是单个 .npy 文件名")
    else:
        candidates = sorted(p.name for p in era5_dir.glob("*.npy") if (pred_dir / p.name).is_file())
        if not candidates:
            raise FileNotFoundError(f"未找到同名推理文件：{era5_dir} 与 {pred_dir}")
        name = candidates[0]

    era5_path, pred_path = era5_dir / name, pred_dir / name
    if not era5_path.is_file() or not pred_path.is_file():
        raise FileNotFoundError(f"需要同名文件：{era5_path} 和 {pred_path}")
    era5, pred = np.load(era5_path), np.load(pred_path)
    if era5.ndim != 2 or pred.ndim != 2:
        raise ValueError("输入和预测风速必须是二维数组")
    if not era5.size or not pred.size:
        raise ValueError("输入和预测风速不能为空")
    if pred.shape != (era5.shape[0] * 5, era5.shape[1] * 5):
        raise ValueError(f"预测尺寸 {pred.shape} 与输入尺寸 {era5.shape} 的五倍放大不一致")
    if not np.isfinite(era5).all() or not np.isfinite(pred).all():
        raise ValueError("输入或预测风速包含 NaN/Inf")

    vmax = max(float(np.max(era5)), float(np.max(pred)), 1.0)
    output = args.output or PROJECT / "outputs/figures" / f"TCHAT_{args.basin}_{Path(name).stem}.png"
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
    for ax, field, title in zip(axes, (era5, pred), ("ERA5", "TCHAT")):
        image = ax.imshow(field, origin="lower", cmap="turbo", vmin=0, vmax=vmax)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(image, ax=axes, label="Wind speed (m s$^{-1}$)", shrink=0.85)
    fig.suptitle(f"{args.basin} · {name}")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
