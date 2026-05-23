# YOLO 检测器封装（图片 / 视频 / 摄像头）
import os
import json
from typing import List, Dict, Tuple

import cv2
import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULT_MODEL_PATH = os.path.join(
    _ROOT, 'runs', 'detect', 'train', 'weights', 'best.pt'
)
_CLASSIFY_RULE_PATH = os.path.join(_ROOT, 'datasets', 'classify_rule.json')
DEFAULT_CONF = 0.25
DEFAULT_IOU = 0.70
DEFAULT_MAX_DET = 300


def _load_classify_rule() -> Dict[str, List[str]]:
    try:
        with open(_CLASSIFY_RULE_PATH, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return {}


CLASSIFY_RULE: Dict[str, List[str]] = _load_classify_rule()


def get_garbage_category(class_name: str) -> str:
    for cat, items in CLASSIFY_RULE.items():
        if class_name in items:
            return cat
    return '其他'


def numpy_to_pixmap(frame: np.ndarray):
    """BGR numpy 数组 → QPixmap"""
    from PyQt6.QtGui import QImage, QPixmap
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, c = rgb.shape
    q_img = QImage(rgb.data.tobytes(), w, h, c * w, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(q_img)


class Detector:
    def __init__(self, model_path: str = DEFAULT_MODEL_PATH,
                 conf: float = DEFAULT_CONF,
                 iou: float = DEFAULT_IOU,
                 max_det: int = DEFAULT_MAX_DET):
        self.model_path = model_path
        self.conf       = conf
        self.iou        = iou
        self.max_det    = max_det
        self.model      = None
        self.loaded     = False

    def load(self) -> bool:
        from ultralytics import YOLO
        self.model  = YOLO(self.model_path)
        self.loaded = True
        return True

    def predict_image(self, img_path: str) -> Tuple[List[Dict], np.ndarray]:
        """返回 (检测结果列表, 标注后 BGR 帧)"""
        if not self.loaded:
            raise RuntimeError('模型未加载')
        results = self.model.predict(
            source=img_path, conf=self.conf,
            iou=self.iou, max_det=self.max_det, verbose=False
        )
        r = results[0]
        return self._parse_boxes(r), r.plot()

    def predict_frame(self, frame: np.ndarray) -> Tuple[List[Dict], np.ndarray]:
        """返回 (检测结果列表, 标注后 BGR 帧)"""
        if not self.loaded:
            raise RuntimeError('模型未加载')
        results = self.model.predict(
            source=frame, conf=self.conf,
            iou=self.iou, max_det=self.max_det, verbose=False
        )
        r = results[0]
        return self._parse_boxes(r), r.plot()

    def _parse_boxes(self, result) -> List[Dict]:
        items: List[Dict] = []
        if result.boxes is None:
            return items
        names = result.names
        for i, box in enumerate(result.boxes):
            cls_id     = int(box.cls[0])
            conf       = float(box.conf[0])
            x1,y1,x2,y2 = [round(v) for v in box.xyxy[0].tolist()]
            class_name = names.get(cls_id, str(cls_id))
            items.append({
                'index':      i + 1,
                'class_id':   cls_id,
                'class_name': class_name,
                'category':   get_garbage_category(class_name),
                'conf':       conf,
                'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                'area':       (x2 - x1) * (y2 - y1),
            })
        return items

    def update_params(self, conf: float, iou: float, max_det: int):
        self.conf    = conf
        self.iou     = iou
        self.max_det = max_det
