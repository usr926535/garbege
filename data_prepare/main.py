# 数据集构建主入口
# 执行 VOC → YOLO 格式转换，并按 7:1:2 完成 train/val/test 划分
# 运行方式：在项目根目录执行 python -m data_prepare.main
#
import sys
import yaml
from pathlib import Path

# 兼容中文路径：将项目根目录加入 sys.path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_prepare.splitter import load_image_ids, split_ids, save_split_txt
from data_prepare.voc_parser import parse_xml
from data_prepare.yolo_writer import write_label, copy_image


# ──────────────────── 路径配置 ────────────────────

DATASETS_DIR    = ROOT / "datasets"
VOC_DIR         = DATASETS_DIR / "VOC2007"
ANNOTATIONS_DIR = VOC_DIR / "Annotations"
IMAGES_DIR      = VOC_DIR / "JPEGImages"
TRAINVAL_TXT    = VOC_DIR / "ImageSets" / "Main" / "trainval.txt"
CLASSES_TXT     = DATASETS_DIR / "train_classes.txt"

# YOLO 输出目录
YOLO_IMAGES = DATASETS_DIR / "images"
YOLO_LABELS = DATASETS_DIR / "labels"
SPLIT_TXT   = DATASETS_DIR / "ImageSets"   # 存储划分后的 ID txt

# 划分比例
TRAIN_RATIO = 0.7
VAL_RATIO   = 0.1
RANDOM_SEED = 42


# ──────────────────── 辅助函数 ────────────────────

def load_class_index(classes_txt: Path) -> dict:
    """读取类别列表，返回 {类名: class_id} 映射（0-indexed）"""
    names = [line.strip() for line in classes_txt.read_text(encoding="utf-8").splitlines()
             if line.strip()]
    return {name: idx for idx, name in enumerate(names)}


def process_split(ids: list, split_name: str,
                  class_index: dict) -> dict:
    """
    处理单个子集（train / val / test）：
    - 查找 XML → 解析 → 写 YOLO label → 拷贝图片
    返回统计信息字典。
    """
    img_dst   = YOLO_IMAGES / split_name
    label_dst = YOLO_LABELS / split_name
    img_dst.mkdir(parents=True, exist_ok=True)
    label_dst.mkdir(parents=True, exist_ok=True)

    stats = {"total": len(ids), "ok": 0, "no_xml": 0, "no_img": 0, "boxes": 0}

    for img_id in ids:
        xml_path = ANNOTATIONS_DIR / f"{img_id}.xml"
        if not xml_path.exists():
            stats["no_xml"] += 1
            continue

        ann = parse_xml(xml_path)
        if ann is None:
            stats["no_xml"] += 1
            continue

        n_boxes = write_label(ann, class_index, label_dst)
        stats["boxes"] += n_boxes

        img_ok = copy_image(IMAGES_DIR, ann.filename, img_dst)
        if not img_ok:
            stats["no_img"] += 1

        stats["ok"] += 1

    return stats


def generate_yaml(class_names: list) -> None:
    """生成 YOLO 训练所需的 garbage.yaml 数据集配置"""
    # 使用相对于 yaml 文件的路径，保证迁移兼容
    yaml_path = DATASETS_DIR / "garbage.yaml"
    data = {
        "path": ".",          # 相对于 yaml 文件所在目录
        "train": "images/train",
        "val":   "images/val",
        "test":  "images/test",
        "nc":    len(class_names),
        "names": class_names,
    }
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(data, f, allow_unicode=True, default_flow_style=False, sort_keys=False)
    print(f"\n[完成] YOLO 配置文件已生成: {yaml_path.relative_to(ROOT)}")


# ──────────────────── 主流程 ────────────────────

def main():
    print("=" * 55)
    print("  垃圾分类数据集 VOC → YOLO 格式转换")
    print("=" * 55)

    # 1. 加载类别
    class_index = load_class_index(CLASSES_TXT)
    class_names = [k for k, _ in sorted(class_index.items(), key=lambda x: x[1])]
    print(f"\n[类别] 共 {len(class_names)} 个细类")

    # 2. 加载并划分 ID
    all_ids = load_image_ids(TRAINVAL_TXT)
    print(f"[样本] trainval.txt 共 {len(all_ids)} 条")

    train_ids, val_ids, test_ids = split_ids(all_ids, TRAIN_RATIO, VAL_RATIO, RANDOM_SEED)

    print(f"\n[划分] 7:1:2 随机划分（seed={RANDOM_SEED}）")
    split_map = {"train": train_ids, "val": val_ids, "test": test_ids}
    save_split_txt(split_map, SPLIT_TXT)

    # 3. 逐子集转换
    total_boxes = 0
    for split_name, ids in split_map.items():
        print(f"\n[处理] {split_name} ({len(ids)} 张) ...")
        stats = process_split(ids, split_name, class_index)
        print(f"  成功: {stats['ok']} 张 | 目标框: {stats['boxes']} 个"
              f" | 无XML: {stats['no_xml']} | 无图: {stats['no_img']}")
        total_boxes += stats["boxes"]

    # 4. 生成 yaml
    generate_yaml(class_names)

    print("\n" + "=" * 55)
    print(f"  转换完成！总目标框: {total_boxes}")
    print(f"  输出目录: {DATASETS_DIR.relative_to(ROOT)}/images  &  labels")
    print("=" * 55)


if __name__ == "__main__":
    main()
