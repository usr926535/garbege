"""Shared model-variant names and paths.

The project trains and compares three YOLOv8n-derived variants.  Keep their
user-facing IDs in one place so CLI scripts and the PyQt UI stay aligned.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Tuple, Union


@dataclass(frozen=True)
class ModelVariant:
    id: str
    label: str
    aliases: Tuple[str, ...]
    default_run_name: str
    weight_stem: str
    legacy_weight_stems: Tuple[str, ...] = ()
    legacy_run_names: Tuple[str, ...] = ()
    description: Tuple[str, ...] = ()


MODEL_VARIANTS: Tuple[ModelVariant, ...] = (
    ModelVariant(
        id="v8n",
        label="YOLOv8n",
        aliases=("baseline", "yolov8n", "yolov8n_baseline"),
        default_run_name="thesis_v8n",
        weight_stem="v8n",
        legacy_weight_stems=("yolov8n_baseline",),
        legacy_run_names=("train", "thesis_baseline"),
        description=(
            "标准 YOLOv8n Nano 检测结构，作为基线模型。",
            "适合优先追求检测精度与稳定 Precision / Recall 的场景。",
        ),
    ),
    ModelVariant(
        id="v8nlite",
        label="YOLOv8n-Lite",
        aliases=("lite", "v8n_lite", "v8n-lite", "yolov8n_lite", "yolov8n-lite"),
        default_run_name="thesis_v8nlite",
        weight_stem="v8nlite",
        legacy_weight_stems=("yolov8n_LITE", "yolov8n_lite"),
        legacy_run_names=("thesis_lite_ghost",),
        description=(
            "基于 Ultralytics Ghost / C3Ghost 结构的轻量化版本。",
            "适合模型体积和推理开销更敏感的端侧部署场景。",
        ),
    ),
    ModelVariant(
        id="v8n_psatt",
        label="YOLOv8n-PSATT",
        aliases=("psatt", "v8n-psatt", "yolov8n_psatt", "yolov8n-psatt"),
        default_run_name="thesis_v8n_psatt",
        weight_stem="v8n_psatt",
        legacy_weight_stems=("yolov8n_psatt",),
        legacy_run_names=("thesis_psatt",),
        description=(
            "在 YOLOv8n 主干 P5 特征后插入 PSA 注意力模块。",
            "用于对比注意力机制对垃圾检测定位和分类指标的影响。",
        ),
    ),
)


def _norm(value: str) -> str:
    return value.strip().lower().replace("-", "_")


def _compact(value: str) -> str:
    return _norm(value).replace("_", "")


def _keys_for(variant: ModelVariant) -> Iterable[str]:
    names = (
        variant.id,
        variant.label,
        variant.weight_stem,
        variant.default_run_name,
        *variant.aliases,
        *variant.legacy_weight_stems,
        *variant.legacy_run_names,
    )
    for name in names:
        yield _norm(name)
        yield _compact(name)


_VARIANT_BY_KEY = {
    key: variant
    for variant in MODEL_VARIANTS
    for key in _keys_for(variant)
}

MODEL_VARIANT_CHOICES: Tuple[str, ...] = tuple(variant.id for variant in MODEL_VARIANTS)
MODEL_VARIANT_ALIASES: Tuple[str, ...] = tuple(sorted(_VARIANT_BY_KEY))


def variant_from_name(name: str) -> ModelVariant:
    """Resolve a user-supplied variant name or alias."""
    key = _norm(name)
    variant = _VARIANT_BY_KEY.get(key) or _VARIANT_BY_KEY.get(_compact(key))
    if variant is None:
        choices = ", ".join(MODEL_VARIANT_CHOICES)
        raise ValueError(f"未知模型版本: {name!r}。可用版本: {choices}")
    return variant


def variant_from_path(path: str) -> Optional[ModelVariant]:
    """Infer a variant from a weight path, run directory, or filename."""
    try:
        p = Path(path)
    except TypeError:
        return None
    candidates = [p.stem, *[part for part in p.parts]]
    for candidate in candidates:
        try:
            return variant_from_name(candidate)
        except ValueError:
            continue
    return None


def candidate_weight_paths(root: Union[str, Path], variant: Union[ModelVariant, str]) -> Tuple[Path, ...]:
    """Return canonical and legacy weight locations for a variant."""
    root_path = Path(root)
    resolved = variant_from_name(variant) if isinstance(variant, str) else variant
    stems = (resolved.weight_stem, *resolved.legacy_weight_stems)
    out = []
    for stem in stems:
        out.append(root_path / "runs" / "thesis_weights" / f"{stem}.pt")
        out.append(root_path / "runs" / "thesis_weights" / f"{stem}.pth")
    for run_name in (resolved.default_run_name, *resolved.legacy_run_names):
        out.append(root_path / "runs" / "detect" / run_name / "weights" / "best.pt")
    return tuple(out)


def first_existing_weight_path(root: Union[str, Path], variant: Union[ModelVariant, str]) -> Path:
    """Pick the first existing weight path, or the canonical .pt path if none exist."""
    candidates = candidate_weight_paths(root, variant)
    for path in candidates:
        if path.is_file():
            return path
    return candidates[0]
