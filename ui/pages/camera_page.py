# 摄像头识别页 —— 实时捕获与检测
import os
import time
import urllib.request
from collections import Counter
from typing import Optional, List, Dict, Union
from urllib.parse import urlparse

import cv2
import numpy as np

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QFileDialog, QSplitter, QSpinBox, QTextEdit, QMessageBox,
    QLineEdit,
)
from PyQt6.QtCore import Qt, pyqtSignal, QThread, pyqtSlot

from utils.detector import Detector, numpy_to_pixmap
from utils.db import add_record
from ui.widgets import make_card, make_stat_card, make_page_header

# 默认使用手机 IP Webcam MJPEG；换 Wi‑Fi 或换手机后可改此行，或在界面里清空以用本机摄像头序号
DEFAULT_IP_WEBCAM_URL = "http://10.148.27.222:8080/video"


def _http_root_shot_jpg(stream_url: str) -> Optional[str]:
    """从 http(s) 流地址推导 /shot.jpg（OpenCV 拉 MJPEG 失败时备用）。"""
    u = urlparse(stream_url.strip())
    if u.scheme not in ("http", "https") or not u.netloc:
        return None
    return f"{u.scheme}://{u.netloc}/shot.jpg"


def _grab_frame_ip_webcam_shot(shot_url: str) -> Optional[np.ndarray]:
    try:
        req = urllib.request.Request(
            shot_url,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"
                )
            },
        )
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            data = resp.read()
        if not data:
            return None
        arr = np.frombuffer(data, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


class _CameraThread(QThread):
    # raw: 实时原图BGR；ann: 仅在本轮做了推理且成功画出结果时非None（否则右侧保持上一轮）
    frame_ready = pyqtSignal(object, object, list)
    error       = pyqtSignal(str)

    def __init__(self, detector: Detector, source: Union[int, str], every_n: int):
        super().__init__()
        self.detector = detector
        self.source   = source  # int=本机序号；str=网络流 URL
        self.every_n  = every_n
        self._stop    = False
        self.detect_enabled = False

    def run(self):
        frame_idx = 0
        if isinstance(self.source, str):
            url = self.source.strip()
            cap = cv2.VideoCapture(url)
            if not cap.isOpened():
                cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
            if cap.isOpened():
                while not self._stop:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    raw = frame.copy()
                    items: List[Dict] = []
                    ann = None
                    if self.detect_enabled and frame_idx % self.every_n == 0:
                        try:
                            items, ann = self.detector.predict_frame(raw)
                        except Exception:
                            pass
                    self.frame_ready.emit(raw, ann, items)
                    frame_idx += 1
                cap.release()
                return
            shot = _http_root_shot_jpg(url)
            if not shot:
                self.error.emit(f"无法打开视频流（OpenCV）：{url}")
                return
            bad = 0
            while not self._stop:
                frame = _grab_frame_ip_webcam_shot(shot)
                if frame is None:
                    bad += 1
                    if bad >= 45:
                        self.error.emit(
                            f"已连续多次拉取失败。请核对地址，并尝试仅用：{shot}"
                        )
                        return
                    time.sleep(0.08)
                    continue
                bad = 0
                raw = frame.copy()
                items = []
                ann = None
                if self.detect_enabled and frame_idx % self.every_n == 0:
                    try:
                        items, ann = self.detector.predict_frame(raw)
                    except Exception:
                        pass
                self.frame_ready.emit(raw, ann, items)
                frame_idx += 1
                time.sleep(0.02)
            return

        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            self.error.emit(f"无法打开摄像头 {self.source}")
            return
        while not self._stop:
            ret, frame = cap.read()
            if not ret:
                break
            raw = frame.copy()
            items = []
            ann = None
            if self.detect_enabled and frame_idx % self.every_n == 0:
                try:
                    items, ann = self.detector.predict_frame(raw)
                except Exception:
                    pass
            self.frame_ready.emit(raw, ann, items)
            frame_idx += 1
        cap.release()

    def stop(self):
        self._stop = True


class CameraPage(QWidget):
    request_history_refresh = pyqtSignal()

    def __init__(self, detector: Detector, parent=None):
        super().__init__(parent)
        self.detector         = detector
        self._thread: Optional[_CameraThread] = None
        self._all_items: List[Dict] = []
        self._screenshot_cnt  = 0
        self._detect_on       = False
        self._build_ui()

    def _put_bgr_on_label(self, label: QLabel, bgr_np) -> None:
        if bgr_np is None:
            return
        w = label.width() or 400
        h = label.height() or 320
        label.setPixmap(
            numpy_to_pixmap(bgr_np).scaled(
                w, h,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )
        label.setStyleSheet('')

    def _build_ui(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 6, 12, 8)
        lay.setSpacing(8)
        lay.addWidget(
            make_page_header(
                '摄 像 头 识 别',
                '左侧为实时原画面；右侧为最近一次检测结果（便于演示对照）。'
                '清空 IP 栏则用本机摄像头序号。',
            )
        )

        tb_card, tb_lay = make_card()
        tb_card.setMaximumHeight(110)
        tb_h = QHBoxLayout()
        tb_h.setSpacing(8)

        lbl_cam = QLabel('摄像头:')
        lbl_cam.setObjectName('inline_label')
        self.spin_cam = QSpinBox()
        self.spin_cam.setRange(0, 10)
        self.spin_cam.setValue(0)
        self.spin_cam.setFixedWidth(60)

        self.btn_start_cam    = QPushButton('启动摄像头')
        self.btn_stop_cam     = QPushButton('关闭摄像头')
        self.btn_det_toggle   = QPushButton('开启检测')
        self.btn_screenshot   = QPushButton('截图保存')
        self.btn_start_cam.setObjectName('success_btn')
        self.btn_stop_cam.setObjectName('danger_btn')
        self.btn_det_toggle.setObjectName('primary_btn')
        self.btn_screenshot.setObjectName('secondary_btn')
        self.btn_stop_cam.setEnabled(False)
        self.btn_det_toggle.setEnabled(False)
        self.btn_screenshot.setEnabled(False)

        lbl1 = QLabel('每')
        lbl1.setObjectName('inline_label')
        self.spin_n = QSpinBox()
        self.spin_n.setRange(1, 30)
        self.spin_n.setValue(3)
        self.spin_n.setFixedWidth(60)
        lbl2 = QLabel('帧检测')
        lbl2.setObjectName('inline_label')

        for w in [lbl_cam, self.spin_cam, self.btn_start_cam,
                  self.btn_stop_cam, self.btn_det_toggle, self.btn_screenshot,
                  lbl1, self.spin_n, lbl2]:
            tb_h.addWidget(w)
        tb_h.addStretch()
        tb_lay.addLayout(tb_h)

        stream_row = QHBoxLayout()
        stream_row.setSpacing(8)
        lbl_stream = QLabel('IP Webcam:')
        lbl_stream.setObjectName('inline_label')
        lbl_stream.setToolTip('留空则用上方摄像头序号')
        self.inp_stream = QLineEdit()
        self.inp_stream.setText(DEFAULT_IP_WEBCAM_URL)
        self.inp_stream.setPlaceholderText(
            '例 http://192.168.x.x:8080/video；可为空则用本机摄像头'
        )
        self.inp_stream.setMinimumWidth(320)
        stream_row.addWidget(lbl_stream)
        stream_row.addWidget(self.inp_stream, 1)
        tb_lay.addLayout(stream_row)

        lay.addWidget(tb_card)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        viz_splitter = QSplitter(Qt.Orientation.Horizontal)

        raw_card, raw_lay = make_card('实 时 画 面（未标注）')
        self.cam_label_raw = QLabel('尚未启动摄像头')
        self.cam_label_raw.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.cam_label_raw.setMinimumSize(400, 320)
        self.cam_label_raw.setObjectName('media_placeholder')
        raw_lay.addWidget(self.cam_label_raw, 1)

        ann_card, ann_lay = make_card('最 近 检 测 结 果')
        self.cam_label_ann = QLabel('开启检测并完成至少一次推理后出现')
        self.cam_label_ann.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.cam_label_ann.setMinimumSize(400, 320)
        self.cam_label_ann.setObjectName('media_placeholder')
        ann_lay.addWidget(self.cam_label_ann, 1)

        viz_splitter.addWidget(raw_card)
        viz_splitter.addWidget(ann_card)
        viz_splitter.setSizes([520, 520])

        right_card, right_lay = make_card('实  时  检  测  统  计')

        row1 = QHBoxLayout()
        row1.setSpacing(6)
        self._c_cur,  self._v_cur  = make_stat_card('0',  '当前目标',   '#0d9488')
        self._c_cls,  self._v_cls  = make_stat_card('0',  '类别数',     '#14b8a6')
        self._c_conf, self._v_conf = make_stat_card('0%', '置信度',     '#22c55e')
        for c in [self._c_cur, self._c_cls, self._c_conf]:
            row1.addWidget(c)
        right_lay.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(6)
        self._c_acc,  self._v_acc  = make_stat_card('0', '累计检测', '#f59e0b')
        self._c_shot, self._v_shot = make_stat_card('0', '截图数',   '#06b6d4')
        row2.addWidget(self._c_acc)
        row2.addWidget(self._c_shot)
        right_lay.addLayout(row2)

        lbl_cur = QLabel('当前帧目标分布')
        lbl_cur.setObjectName('section_title')
        self.cur_text = QTextEdit()
        self.cur_text.setReadOnly(True)
        self.cur_text.setMaximumHeight(100)

        lbl_acc = QLabel('本次会话累计')
        lbl_acc.setObjectName('section_title')
        self.acc_text = QTextEdit()
        self.acc_text.setReadOnly(True)

        self.btn_save = QPushButton('保存本次会话到历史')
        self.btn_save.setObjectName('primary_btn')
        self.btn_save.setEnabled(False)

        right_lay.addWidget(lbl_cur)
        right_lay.addWidget(self.cur_text)
        right_lay.addWidget(lbl_acc)
        right_lay.addWidget(self.acc_text, 1)
        right_lay.addWidget(self.btn_save)

        splitter.addWidget(viz_splitter)
        splitter.addWidget(right_card)
        splitter.setSizes([1080, 420])
        lay.addWidget(splitter, 1)

        self.status_bar = QLabel('就绪 — 请启动摄像头')
        self.status_bar.setObjectName('status_bar')
        self.status_bar.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.status_bar)

        self.btn_start_cam.clicked.connect(self._start_camera)
        self.btn_stop_cam.clicked.connect(self._stop_camera)
        self.btn_det_toggle.clicked.connect(self._toggle_detect)
        self.btn_screenshot.clicked.connect(self._take_screenshot)
        self.btn_save.clicked.connect(self._save_session)

    def _start_camera(self):
        if self._thread and self._thread.isRunning():
            return
        self._all_items      = []
        self._screenshot_cnt = 0
        self._detect_on      = False
        self._v_acc.setText('0')
        self._v_shot.setText('0')
        self.acc_text.clear()
        self.btn_det_toggle.setText('开启检测')

        url = self.inp_stream.text().strip()
        source: Union[int, str] = url if url else self.spin_cam.value()
        self._thread = _CameraThread(self.detector, source, self.spin_n.value())
        self._thread.frame_ready.connect(self._on_frame)
        self._thread.error.connect(self._on_error)
        self._thread.start()

        self.btn_start_cam.setEnabled(False)
        self.btn_stop_cam.setEnabled(True)
        self.btn_det_toggle.setEnabled(True)
        self.btn_screenshot.setEnabled(True)
        if isinstance(source, str):
            self.status_bar.setText('网络摄像头已连接')
        else:
            self.status_bar.setText(f'摄像头 {self.spin_cam.value()} 已启动')

    def _stop_camera(self):
        if self._thread:
            self._thread.stop()
            self._thread.wait()
        self._detect_on = False
        self.btn_start_cam.setEnabled(True)
        self.btn_stop_cam.setEnabled(False)
        self.btn_det_toggle.setEnabled(False)
        self.btn_screenshot.setEnabled(False)
        self.btn_det_toggle.setText('开启检测')
        self.cam_label_raw.clear()
        self.cam_label_raw.setText('摄像头已关闭')
        self.cam_label_ann.clear()
        self.cam_label_ann.setText('暂无画框预览')
        self.status_bar.setText('摄像头已关闭')

    @pyqtSlot(object, object, list)
    def _on_frame(self, raw, ann, items: list):
        self._put_bgr_on_label(self.cam_label_raw, raw)
        if ann is not None:
            self._put_bgr_on_label(self.cam_label_ann, ann)

        if ann is None:
            return

        if items:
            self._all_items.extend(items)
            confs = [r['conf'] for r in items]
            self._v_cur.setText(str(len(items)))
            self._v_cls.setText(str(len(set(r['class_name'] for r in items))))
            self._v_conf.setText(f'{sum(confs)/len(confs):.1%}')
            self.cur_text.setPlainText(
                '\n'.join(f'{r["class_name"]} ({r["conf"]:.2f})' for r in items)
            )
        else:
            self._v_cur.setText('0')
            self._v_cls.setText('0')
            self._v_conf.setText('0%')
            self.cur_text.setPlainText('本帧未检出目标')
        self._v_acc.setText(str(len(self._all_items)))
        counts = Counter(r['class_name'] for r in self._all_items)
        self.acc_text.setPlainText(
            '\n'.join(f'{n}: {c}' for n, c in counts.most_common())
            if counts else '暂无累计命中'
        )
        if counts:
            self.btn_save.setEnabled(True)

    def _on_error(self, msg: str):
        self.status_bar.setText(f'✗ {msg}')
        self.btn_start_cam.setEnabled(True)
        self.btn_stop_cam.setEnabled(False)
        self.btn_det_toggle.setEnabled(False)
        self.btn_screenshot.setEnabled(False)

    def _toggle_detect(self):
        if not self._thread:
            return
        self._detect_on = not self._detect_on
        self._thread.detect_enabled = self._detect_on
        if self._detect_on:
            self.btn_det_toggle.setText('关闭检测')
            self.status_bar.setText('检测已开启')
        else:
            self.btn_det_toggle.setText('开启检测')
            for v, t in [(self._v_cur, '0'), (self._v_cls, '0'), (self._v_conf, '0%')]:
                v.setText(t)
            self.cur_text.clear()
            self.status_bar.setText('检测已关闭')

    def _take_screenshot(self):
        pix = self.cam_label_raw.pixmap()
        if not pix or pix.isNull():
            return
        path, _ = QFileDialog.getSaveFileName(
            self, '保存截图',
            f'screenshot_{self._screenshot_cnt + 1}.png',
            '图片 (*.png *.jpg)'
        )
        if path:
            pix.save(path)
            self._screenshot_cnt += 1
            self._v_shot.setText(str(self._screenshot_cnt))
            self.status_bar.setText(f'截图已保存：{path}')

    def _save_session(self):
        if not self._all_items:
            return
        counts = Counter(r['class_name'] for r in self._all_items)
        src_label = (
            self.inp_stream.text().strip()
            if self.inp_stream.text().strip()
            else f'摄像头{self.spin_cam.value()}'
        )
        add_record(
            '摄像头', src_label,
            os.path.basename(self.detector.model_path),
            len(self._all_items), dict(counts)
        )
        self.request_history_refresh.emit()
        self.status_bar.setText('本次会话已保存到历史')
