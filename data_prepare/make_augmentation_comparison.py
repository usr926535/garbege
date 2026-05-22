"""
从训练集中抽样若干张图，按 YOLO 训练默认超参做 HSV + 水平翻转（与 v8 管线中常见组合一致），
导出「增强前 | 增强后」对比图到 datasets/augmentation_comparison/。

用法（在项目根「垃圾分类检测」目录下）:
  python -m data_prepare.make_augmentation_comparison
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

_PR = Path(__file__).resolve().parent.parent
if str(_PR) not in sys.path:
    sys.path.insert(0, str(_PR))

from ultralytics.cfg import DEFAULT_CFG
from ultralytics.data.augment import RandomHSV

TRAIN_DIR = _PR / "datasets" / "images" / "train"
OUT_DIR = _PR / "datasets" / "augmentation_comparison"

# 固定挑选若干张，便于答辩/汇报复现；可按需改文件名
SAMPLE_NAMES = [
    "20190816_095426.jpg",
    "20190816_095611.jpg",
    "img_14224.jpg",
    "img_000096.jpg",
    "img_000105.jpg",
]


def _augment_bgr(img: np.ndarray, seed: int) -> np.ndarray:
    """HSV（默认 hyp）+ 水平翻转，模拟训练时常见增强（单张图不做 Mosaic）。"""
    rng = np.random.default_rng(seed)
    np.random.seed(int(rng.integers(0, 2**31 - 1)))

    out = img.copy()
    hsv = RandomHSV(
        hgain=float(DEFAULT_CFG.hsv_h),
        sgain=float(DEFAULT_CFG.hsv_s),
        vgain=float(DEFAULT_CFG.hsv_v),
    )
    hsv({"img": out})

    # 与 fliplr=0.5 一致的可重复随机：是否翻转由 seed 决定
    if rng.random() < 0.5:
        out = np.ascontiguousarray(np.fliplr(out))
    return out


def _save_pair(orig: np.ndarray, aug: np.ndarray, dest: Path) -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    axes[0].imshow(cv2.cvtColor(orig, cv2.COLOR_BGR2RGB))
    axes[0].set_title("增强前（原始）", fontsize=14)
    axes[0].axis("off")
    axes[1].imshow(cv2.cvtColor(aug, cv2.COLOR_BGR2RGB))
    axes[1].set_title("增强后（HSV + 随机水平翻转）", fontsize=14)
    axes[1].axis("off")
    fig.suptitle("Ultralytics YOLO 检测默认 HSV + fliplr 示意（单张样例不含 Mosaic）", fontsize=11, y=1.02)
    plt.tight_layout()
    fig.savefig(dest, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    if not TRAIN_DIR.is_dir():
        raise SystemExit(f"未找到训练图片目录: {TRAIN_DIR}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    done = 0
    for i, name in enumerate(SAMPLE_NAMES, start=1):
        src = TRAIN_DIR / name
        if not src.is_file():
            print(f"[跳过] 不存在: {src}")
            continue
        img = cv2.imread(str(src))
        if img is None:
            print(f"[跳过] 无法读取: {src}")
            continue
        seed = (hash(name) % (2**31)) + i * 9973
        aug = _augment_bgr(img, seed)
        stem = Path(name).stem
        out_path = OUT_DIR / f"{i:02d}_{stem}_before_after.png"
        _save_pair(img, aug, out_path)
        print(f"[OK] {out_path.name}")
        done += 1

    if not done:
        raise SystemExit("没有生成任何图片，请检查 SAMPLE_NAMES 与 datasets/images/train。")
    print(f"\n完成，共 {done} 张对比图，目录: {OUT_DIR}")


if __name__ == "__main__":
    main()
