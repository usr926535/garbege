# 论文对齐训练：共享路径与默认超参（与 README / 实际 Ultralytics 行为一致处已注释）
import shutil
from pathlib import Path
from typing import Optional

# 项目根：training 的上级目录
ROOT = Path(__file__).resolve().parent.parent
DATA_YAML = ROOT / "datasets" / "garbage.yaml"
PSATT_YAML = ROOT / "models" / "yolov8n_psatt.yaml"
THESIS_WEIGHTS = ROOT / "runs" / "thesis_weights"
KFOLD_ROOT = ROOT / "datasets" / "kfold"

YOLOV8N_PT = "yolov8n.pt"


def pick_train_device():
    """有 NVIDIA GPU 且 CUDA 版 PyTorch 可用时用 GPU，否则 CPU（CPU 上训练/验证会慢很多）。"""
    try:
        import torch

        if torch.cuda.is_available():
            return 0
    except ImportError:
        pass
    return "cpu"


def lite_ghost_yaml_path() -> Path:
    """当前 Ultralytics 自带的 Ghost 检测结构（C3Ghost），与旧版 yolov8n-ghost.pt 不兼容。"""
    import ultralytics

    p = Path(ultralytics.__file__).resolve().parent / "cfg" / "models" / "v8" / "yolov8-ghost.yaml"
    if not p.is_file():
        raise FileNotFoundError(f"未找到 Ghost 结构配置: {p}")
    return p


def resolve_yolov8n_pretrained_pt(explicit: Optional[str] = None) -> str:
    """LITE 训练用标准 yolov8n.pt 做部分迁移（避免加载含旧类 C2fGhost 的 ghost.pt）。"""
    if explicit:
        p = Path(explicit).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"未找到预训练权重: {p}")
        return str(p.resolve())
    candidates = [
        ROOT / "weights" / YOLOV8N_PT,
        ROOT / "models" / YOLOV8N_PT,
        Path.cwd() / YOLOV8N_PT,
    ]
    try:
        from ultralytics.utils import WEIGHTS_DIR

        candidates.append(Path(WEIGHTS_DIR) / YOLOV8N_PT)
    except Exception:
        pass
    for p in candidates:
        if p.is_file():
            return str(p.resolve())
    wdir = ROOT / "weights"
    raise FileNotFoundError(
        f"未找到本地 {YOLOV8N_PT}（用于 Ghost 结构迁移初始化）。请将 {YOLOV8N_PT} 放到 {wdir} 或 models\\ 下，"
        f"或使用参数 --base-pt 指定完整路径。说明见 weights\\README.txt"
    )


def thesis_train_kwargs():
    """与论文 3.2 / 3.3 对齐的可调默认项（检测任务仍为 box+cls+dfl，非纯交叉熵）。"""
    return dict(
        epochs=100,
        imgsz=640,
        batch=16,
        device=pick_train_device(),
        lr0=0.001,
        lrf=0.01,
        optimizer="Adam",
        # Ultralytics 的 freeze 指「前 N 个顶层顺序模块」索引 0..N-1，不是论文里「卷积层数」。
        # YOLOv8n / Ghost 顶层约 23 个模块；freeze=50 会把 0..22 全冻住，无法反传。
        freeze=10,
        patience=100,
        amp=True,
        close_mosaic=10,
        cos_lr=False,
        verbose=True,
    )


def transfer_friendly_train_kwargs():
    """与仓库内实际收敛良好的基线 run（runs/detect/train，YOLOv8n 全结构加载）对齐的超参。

    Ghost / PSATT 等从 yolov8n.pt 只能**部分加载**（大量层随机初始化），若仍使用
    thesis_train_kwargs 的 Adam + 低 lr + freeze=10，易出现 val/cls_loss 为 inf、mAP 长期近 0。
    本配置采用与成功基线一致的 SGD（optimizer=auto）、lr0=0.01、warmup、**不冻结**，便于差分结构稳定收敛。
    """
    return dict(
        epochs=100,
        imgsz=640,
        # Ghost/PSATT 在 4GB 级显存上 batch=16 易 OOM；8 更稳。显存充足可改回 16。
        batch=8,
        device=pick_train_device(),
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        optimizer="auto",
        freeze=None,
        patience=100,
        amp=True,
        close_mosaic=10,
        cos_lr=False,
        verbose=True,
        workers=4,
    )


def ensure_dirs():
    THESIS_WEIGHTS.mkdir(parents=True, exist_ok=True)
    KFOLD_ROOT.mkdir(parents=True, exist_ok=True)


def copy_best_to_thesis(run_weights_dir: Path, dest_name: str):
    """将 Ultralytics 的 best.pt 复制为论文命名（.pt / .pth 各一份，内容相同）。"""
    ensure_dirs()
    best = run_weights_dir / "best.pt"
    if not best.is_file():
        raise FileNotFoundError(f"未找到训练输出: {best}")
    stem = THESIS_WEIGHTS / dest_name
    for suffix in (".pt", ".pth"):
        shutil.copy2(best, stem.with_suffix(suffix))
    return stem.with_suffix(".pt")
