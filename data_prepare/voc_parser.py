# VOC XML 标注文件解析模块
# 负责读取 Pascal VOC 格式的 XML 标注，提取图像尺寸与目标框信息
#
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional


@dataclass
class BoundingBox:
    """单个目标框信息"""
    class_name: str
    xmin: int
    ymin: int
    xmax: int
    ymax: int


@dataclass
class VOCAnnotation:
    """一张图片的完整标注信息"""
    filename: str
    width: int
    height: int
    objects: List[BoundingBox]


def parse_xml(xml_path: Path) -> Optional[VOCAnnotation]:
    """
    解析单个 VOC XML 标注文件。
    返回 VOCAnnotation，解析失败时返回 None。
    """
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()

        size_node = root.find("size")
        width = int(size_node.findtext("width"))
        height = int(size_node.findtext("height"))
        filename = root.findtext("filename", default=xml_path.stem + ".jpg")

        objects: List[BoundingBox] = []
        for obj in root.findall("object"):
            name = obj.findtext("name", "").strip()
            if not name:
                continue
            bbox = obj.find("bndbox")
            xmin = int(float(bbox.findtext("xmin")))
            ymin = int(float(bbox.findtext("ymin")))
            xmax = int(float(bbox.findtext("xmax")))
            ymax = int(float(bbox.findtext("ymax")))
            objects.append(BoundingBox(name, xmin, ymin, xmax, ymax))

        return VOCAnnotation(filename, width, height, objects)

    except Exception as e:
        print(f"[警告] 解析失败 {xml_path.name}: {e}")
        return None
