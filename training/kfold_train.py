"""
5 折交叉验证（论文 3.1.2）：仅在当前「训练集」图像上划分，不改动原始 test 划分。

流程：
  1. 扫描 datasets/images/train 下有标注的图像，写入各折 train.txt / val.txt（相对 datasets 的路径）。
  2. 为每折生成 datasets/garbage_kfold_fold{k}.yaml。
  3. 依次训练并输出 runs/detect/thesis_kfold_fold{k}/weights/best.pt。

用法（项目根为含 training 的「…\\垃圾分类检测\\垃圾分类检测」）:
  python -m training.kfold_train --prepare-only          # 只生成分折列表与 yaml
  python -m training.kfold_train --epochs 2 --fold 0   # 只跑第 0 折（试跑）
  python -m training.kfold_train --epochs 100          # 五折全部训练（耗时长）

可选 --model v8n / v8nlite / v8n_psatt（兼容旧别名 baseline / lite / psatt）。
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

_PR = Path(__file__).resolve().parent.parent
if str(_PR) not in sys.path:
    sys.path.insert(0, str(_PR))
from typing import List, Tuple, Union

import yaml
from ultralytics import YOLO

from training.common import (
    DATA_YAML,
    ROOT,
    PSATT_YAML,
    lite_ghost_yaml_path,
    resolve_yolov8n_pretrained_pt,
    thesis_train_kwargs,
    transfer_friendly_train_kwargs,
    ensure_dirs,
)
from utils.model_variants import MODEL_VARIANT_CHOICES, ModelVariant, variant_from_name

DATASETS = ROOT / "datasets"
TRAIN_IMG = DATASETS / "images" / "train"
TRAIN_LBL = DATASETS / "labels" / "train"
KFOLD_DIR = DATASETS / "kfold"


def _list_train_images() -> List[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    paths: List[Path] = []
    if not TRAIN_IMG.is_dir():
        raise FileNotFoundError(f"缺少训练图像目录: {TRAIN_IMG}")
    for p in sorted(TRAIN_IMG.iterdir()):
        if p.suffix.lower() in exts:
            stem = p.stem
            if (TRAIN_LBL / f"{stem}.txt").is_file():
                paths.append(p)
    if len(paths) < 5:
        raise RuntimeError(f"可配对标注的训练图不足 5 张: {len(paths)}")
    return paths


def _kfold_assign(paths: List[Path], k: int, seed: int) -> List[Tuple[List[Path], List[Path]]]:
    rng = random.Random(seed)
    shuffled = paths.copy()
    rng.shuffle(shuffled)
    n = len(shuffled)
    fold_sizes = [n // k + (1 if i < n % k else 0) for i in range(k)]
    folds: List[List[Path]] = []
    start = 0
    for fs in fold_sizes:
        folds.append(shuffled[start : start + fs])
        start += fs
    out: List[Tuple[List[Path], List[Path]]] = []
    for i in range(k):
        val = folds[i]
        train = [p for j, fold in enumerate(folds) if j != i for p in fold]
        out.append((train, val))
    return out


def _rel_posix(p: Path) -> str:
    rel = p.relative_to(DATASETS).as_posix()
    return rel


def prepare_kfold(k: int = 5, seed: int = 42) -> None:
    paths = _list_train_images()
    assignments = _kfold_assign(paths, k, seed)
    KFOLD_DIR.mkdir(parents=True, exist_ok=True)

    with open(DATA_YAML, "r", encoding="utf-8") as f:
        base = yaml.safe_load(f)

    for i, (train_paths, val_paths) in enumerate(assignments):
        fold_root = KFOLD_DIR / f"fold{i}"
        fold_root.mkdir(parents=True, exist_ok=True)
        (fold_root / "train.txt").write_text(
            "\n".join(_rel_posix(p) for p in train_paths) + "\n", encoding="utf-8"
        )
        (fold_root / "val.txt").write_text(
            "\n".join(_rel_posix(p) for p in val_paths) + "\n", encoding="utf-8"
        )
        cfg = {
            "path": str(base.get("path", ".")),
            "train": f"kfold/fold{i}/train.txt",
            "val": f"kfold/fold{i}/val.txt",
            "nc": base["nc"],
            "names": base["names"],
        }
        if "test" in base:
            cfg["test"] = base["test"]
        out_yaml = DATASETS / f"garbage_kfold_fold{i}.yaml"
        with open(out_yaml, "w", encoding="utf-8") as f:
            yaml.dump(cfg, f, allow_unicode=True, default_flow_style=False, sort_keys=False)
        print(f"[kfold] fold{i}: train={len(train_paths)} val={len(val_paths)} → {out_yaml.name}")


def _model_entry(variant: ModelVariant) -> Union[str, Path]:
    if variant.id == "v8n":
        return "yolov8n.pt"
    if variant.id == "v8n_psatt":
        return PSATT_YAML
    if variant.id == "v8nlite":
        return str(lite_ghost_yaml_path())
    raise ValueError(variant.id)


def run_fold(fold: int, epochs: int, model_kind: str, name_prefix: str) -> None:
    data_yaml = DATASETS / f"garbage_kfold_fold{fold}.yaml"
    if not data_yaml.is_file():
        raise FileNotFoundError(f"请先 --prepare-only 生成: {data_yaml}")

    try:
        variant = variant_from_name(model_kind)
    except ValueError as e:
        raise SystemExit(str(e)) from e

    ensure_dirs()
    if variant.id in ("v8nlite", "v8n_psatt"):
        kw = transfer_friendly_train_kwargs()
    else:
        kw = thesis_train_kwargs()
    kw["epochs"] = epochs

    try:
        entry = _model_entry(variant)
    except FileNotFoundError as e:
        raise SystemExit(str(e)) from e
    model = YOLO(str(entry))
    extra = {}
    if variant.id == "v8n_psatt":
        extra["pretrained"] = True
    if variant.id == "v8nlite":
        try:
            extra["pretrained"] = resolve_yolov8n_pretrained_pt(None)
        except FileNotFoundError as e:
            raise SystemExit(str(e)) from e

    name = f"{name_prefix}_fold{fold}"
    model.train(
        data=str(data_yaml),
        project=str(ROOT / "runs" / "detect"),
        name=name,
        exist_ok=True,
        **extra,
        **kw,
    )
    sd = Path(model.trainer.save_dir)
    print(f"[kfold] fold{fold} 完成: {sd / 'weights' / 'best.pt'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--k", type=int, default=5, help="折数")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--fold", type=int, default=None, help="只跑某一折 0..k-1；默认跑全部")
    parser.add_argument(
        "--model",
        default="v8n",
        help=(
            f"模型版本：{', '.join(MODEL_VARIANT_CHOICES)}；"
            "兼容旧别名 baseline / lite / psatt"
        ),
    )
    parser.add_argument("--name-prefix", type=str, default=None, help="runs/detect 下目录前缀")
    args = parser.parse_args()

    try:
        variant = variant_from_name(args.model)
    except ValueError as e:
        raise SystemExit(str(e)) from e

    if args.prepare_only:
        prepare_kfold(k=args.k, seed=args.seed)
        return

    prepare_kfold(k=args.k, seed=args.seed)
    name_prefix = args.name_prefix or f"thesis_kfold_{variant.id}"
    folds = [args.fold] if args.fold is not None else list(range(args.k))
    for f in folds:
        if f < 0 or f >= args.k:
            raise SystemExit(f"fold 必须在 0..{args.k-1}")
        run_fold(f, args.epochs, variant.id, name_prefix)


if __name__ == "__main__":
    main()
