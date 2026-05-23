"""
YOLOv8n 基线训练（论文 3.2），完成后复制权重为 v8n.pt / .pth。

用法（推荐）:
  python run_train_baseline.py
  python training\\train_baseline.py
或先 cd 到项目根再: python -m training.train_baseline

说明:
  - 预训练权重来自 yolov8n.pt（COCO），与常见 YOLO 工程一致；若论文写 ImageNet，可在正文改为「大规模通用检测预训练」或自行换 backbone 叙述。
  - freeze=10 表示冻结前 10 个顶层顺序模块（约等于主干），与论文「冻结主干」近似；勿用 50（会冻死整网）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 支持 python training\\train_baseline.py（任意 cwd）时仍能 import training
_PR = Path(__file__).resolve().parent.parent
if str(_PR) not in sys.path:
    sys.path.insert(0, str(_PR))

from ultralytics import YOLO

from training.common import (
    DATA_YAML,
    ROOT,
    thesis_train_kwargs,
    copy_best_to_thesis,
    ensure_dirs,
)
from utils.model_variants import variant_from_name

VARIANT = variant_from_name("v8n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=None, help="覆盖默认 100")
    parser.add_argument("--name", type=str, default=VARIANT.default_run_name, help="runs/detect 下子目录名")
    args = parser.parse_args()

    if not DATA_YAML.is_file():
        raise SystemExit(f"缺少数据配置: {DATA_YAML}")

    ensure_dirs()
    kw = thesis_train_kwargs()
    if args.epochs is not None:
        kw["epochs"] = args.epochs

    model = YOLO("yolov8n.pt")
    model.train(
        data=str(DATA_YAML),
        project=str(ROOT / "runs" / "detect"),
        name=args.name,
        exist_ok=True,
        **kw,
    )
    save_dir = Path(model.trainer.save_dir)
    wdir = save_dir / "weights"
    out = copy_best_to_thesis(wdir, VARIANT.weight_stem)
    for legacy_stem in VARIANT.legacy_weight_stems:
        copy_best_to_thesis(wdir, legacy_stem)
    print(f"[完成] 论文权重已保存: {out} 及 .pth")


if __name__ == "__main__":
    main()
