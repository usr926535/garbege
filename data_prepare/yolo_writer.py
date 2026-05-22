# YOLO 格式标注文件生成模块
# 将 VOCAnnotation 转换为 YOLO TXT 格式，并拷贝对应图片到目标目录
#
import shutil
from pathlib import Path
from typing import Dict, List

from data_prepare.voc_parser import VOCAnnotation


def _to_yolo_line(class_id: int, ann: "BoundingBoxRef",
                  img_w: int, img_h: int) -> str:
    """
    将单个目标框转为 YOLO 格式一行字符串。
    YOLO 格式：class_id x_center y_center width height（均归一化到 [0,1]）
    """
    x_center = (ann.xmin + ann.xmax) / 2 / img_w
    y_center = (ann.ymin + ann.ymax) / 2 / img_h
    w = (ann.xmax - ann.xmin) / img_w
    h = (ann.ymax - ann.ymin) / img_h
    # 防止坐标越界
    x_center = min(max(x_center, 0.0), 1.0)
    y_center = min(max(y_center, 0.0), 1.0)
    w = min(max(w, 0.0), 1.0)
    h = min(max(h, 0.0), 1.0)
    return f"{class_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}"


def write_label(annotation: VOCAnnotation,
                class_index: Dict[str, int],
                label_dir: Path) -> int:
    """
    将一张图片的标注写为 YOLO TXT 文件。
    返回成功写入的目标框数量，跳过未知类别的目标框。
    """
    label_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(annotation.filename).stem
    label_path = label_dir / f"{stem}.txt"

    lines: List[str] = []
    skipped = 0
    for obj in annotation.objects:
        class_id = class_index.get(obj.class_name)
        if class_id is None:
            skipped += 1
            continue
        lines.append(_to_yolo_line(class_id, obj, annotation.width, annotation.height))

    if skipped:
        print(f"[警告] {annotation.filename} 有 {skipped} 个目标框类别不在 train_classes.txt 中，已跳过")

    label_path.write_text("\n".join(lines), encoding="utf-8")
    return len(lines)


def copy_image(src_image_dir: Path, filename: str, dst_image_dir: Path) -> bool:
    """
    将图片从源目录拷贝到目标目录。
    找不到图片时打印警告并返回 False。
    """
    src = src_image_dir / filename
    if not src.exists():
        # 尝试常见扩展名容错
        for ext in (".jpg", ".jpeg", ".png", ".bmp"):
            alt = src.with_suffix(ext)
            if alt.exists():
                src = alt
                break
        else:
            print(f"[警告] 图片不存在，已跳过: {filename}")
            return False

    dst_image_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst_image_dir / src.name)
    return True
