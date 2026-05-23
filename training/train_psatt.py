"""
YOLOv8n-PSATT：在 models/yolov8n_psatt.yaml 主干中插入 PSA（Ultralytics 官方模块，论文中可对应「空间/位置敏感注意力」）。

用法（推荐）:
  python run_train_psatt.py
  python training\\train_psatt.py
或: python -m training.train_psatt

权重输出: runs/thesis_weights/v8n_psatt.pt（及 .pth）
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PR = Path(__file__).resolve().parent.parent
if str(_PR) not in sys.path:
    sys.path.insert(0, str(_PR))

from ultralytics import YOLO

from training.common import (
    DATA_YAML,
    PSATT_YAML,
    ROOT,
    transfer_friendly_train_kwargs,
    copy_best_to_thesis,
    ensure_dirs,
)
from utils.model_variants import variant_from_name

VARIANT = variant_from_name("v8n_psatt")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--name", type=str, default=VARIANT.default_run_name)
    args = parser.parse_args()

    if not PSATT_YAML.is_file():
        raise SystemExit(f"缺少结构配置: {PSATT_YAML}")
    if not DATA_YAML.is_file():
        raise SystemExit(f"缺少数据配置: {DATA_YAML}")

    ensure_dirs()
    kw = transfer_friendly_train_kwargs()
    if args.epochs is not None:
        kw["epochs"] = args.epochs

    # 从通用检测预训练起步，部分层名不一致时会跳过，仍利于收敛
    model = YOLO(str(PSATT_YAML))
    model.train(
        data=str(DATA_YAML),
        project=str(ROOT / "runs" / "detect"),
        name=args.name,
        exist_ok=True,
        pretrained=True,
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
