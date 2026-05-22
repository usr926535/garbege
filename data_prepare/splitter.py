# 数据集划分模块
# 按指定比例将图像 ID 列表随机划分为 train / val / test 三个子集
#
import random
from pathlib import Path
from typing import Dict, List, Tuple


def load_image_ids(trainval_txt: Path) -> List[str]:
    """读取 ImageSets/Main/trainval.txt，返回所有图像 ID 列表"""
    ids = [line.strip() for line in trainval_txt.read_text(encoding="utf-8").splitlines()
           if line.strip()]
    return ids


def split_ids(ids: List[str],
              train_ratio: float = 0.7,
              val_ratio: float = 0.1,
              seed: int = 42) -> Tuple[List[str], List[str], List[str]]:
    """
    将 ID 列表随机打乱后按比例划分。
    test_ratio = 1 - train_ratio - val_ratio，无需显式传入。
    """
    if train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio 必须小于 1.0")

    random.seed(seed)
    shuffled = ids.copy()
    random.shuffle(shuffled)

    total = len(shuffled)
    n_train = int(total * train_ratio)
    n_val = int(total * val_ratio)

    train_ids = shuffled[:n_train]
    val_ids = shuffled[n_train: n_train + n_val]
    test_ids = shuffled[n_train + n_val:]

    return train_ids, val_ids, test_ids


def save_split_txt(split: Dict[str, List[str]], output_dir: Path) -> None:
    """将各子集 ID 写入 txt 文件，方便后续复查"""
    output_dir.mkdir(parents=True, exist_ok=True)
    for split_name, ids in split.items():
        txt_path = output_dir / f"{split_name}.txt"
        txt_path.write_text("\n".join(ids), encoding="utf-8")
        print(f"  {split_name}: {len(ids)} 张 → {txt_path.relative_to(output_dir.parent)}")
