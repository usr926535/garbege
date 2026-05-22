# 视频识别页 —— 逐帧检测，实时展示结果
import os
import time
from collections import Counter
from typing import Optional, List, Dict

import cv2

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QFileDialog, QSplitter, QSpinBox, QProgressBar,
    QTextEdit, QMessageBox, QCheckBox,
)
from PyQt6.QtCore import Qt, pyqtSignal, QThread, pyqtSlot

from utils.detector import Detector, numpy_to_pixmap
from utils.db import add_record
from ui.widgets import make_card, make_stat_card, make_page_header


class _VideoThread(QThread):
    # raw：当前帧原图；ann：仅在取样检测的那一帧上有值（否则右侧保持上一轮）
    frame_ready = pyqtSignal(object, object, list, int, int)
    finished    = pyqtSignal()
    error       = pyqtSignal(str)
    progress    = pyqtSignal(int)

    def __init__(
        self, detector: Detector, video_path: str, every_n: int, realtime: bool
    ):
        super().__init__()
        self.detector   = detector
        self.video_path = video_path
        self.every_n    = every_n
        self.realtime   = realtime  # True：按帧率节流，画面上能看清检测结果
        self._stop      = False

    def run(self):
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            self.error.emit('无法打开视频文件')
            return
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0:
            fps = 25.0  # OpenCV 常读不到则用常见值，仅用于节流
        frame_period = 1.0 / fps

        total     = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_idx = 0
        next_wake = time.perf_counter()
        while not self._stop:
            ret, frame = cap.read()
            if not ret:
                break
            raw = frame.copy()
            items: List = []
            ann = None
            if frame_idx % self.every_n == 0:
                try:
                    items, ann = self.detector.predict_frame(raw)
                except Exception:
                    items, ann = [], None
            self.frame_ready.emit(raw, ann, items, frame_idx, total)
            if total > 0:
                self.progress.emit(int(frame_idx / total * 100))
            frame_idx += 1

            if self.realtime:
                next_wake += frame_period
                wait_s = next_wake - time.perf_counter()
                if wait_s > 0:
                    time.sleep(wait_s)
                else:
                    next_wake = time.perf_counter()

        cap.release()
        if not self._stop:
            self.finished.emit()

    def stop(self):
        self._stop = True


class VideoPage(QWidget):
    request_history_refresh = pyqtSignal()

    def __init__(self, detector: Detector, parent=None):
        super().__init__(parent)
        self.detector    = detector
        self._video_path: Optional[str] = None
        self._thread:     Optional[_VideoThread] = None
        self._all_items:  List[Dict] = []
        self._build_ui()

    def _put_bgr_on_label(self, label: QLabel, bgr_np) -> None:
        if bgr_np is None:
            return
        w = label.width() or 440
        h = label.height() or 312
        label.setPixmap(
            numpy_to_pixmap(bgr_np).scaled(
                w, h,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )
        label.setStyleSheet('')

    # ── UI 构建 ─────────────────────────────────────────────────
    def _build_ui(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 6, 12, 8)
        lay.setSpacing(8)
        lay.addWidget(
            make_page_header(
                '视 频 识 别',
                '左侧为视频原画面；中部为最近一次带检测框的画面；右侧为统计数据。'
                '默认按源视频帧率播放；可调「每 N 帧检测」或勾选「以最快速度」。',
            )
        )

        # 工具栏
        tb_card, tb_lay = make_card()
        tb_card.setMaximumHeight(120)
        tb_h = QHBoxLayout()
        tb_h.setSpacing(8)

        self.btn_open  = QPushButton('打开视频')
        self.btn_start = QPushButton('开始检测')
        self.btn_stop  = QPushButton('停止')
        self.btn_open.setObjectName('primary_btn')
        self.btn_start.setObjectName('success_btn')
        self.btn_stop.setObjectName('danger_btn')
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(False)

        lbl1 = QLabel('每')
        lbl1.setObjectName('inline_label')
        self.spin_n = QSpinBox()
        self.spin_n.setRange(1, 300)
        self.spin_n.setValue(30)
        self.spin_n.setFixedWidth(60)
        self.spin_n.setToolTip(
            '仅对取样帧推理；画面上两次更新间隔 ≈ （本值÷视频 FPS）秒（开启原速播放时）'
        )
        lbl2 = QLabel('帧检测一次')
        lbl2.setObjectName('inline_label')

        self.chk_fast = QCheckBox('以最快速度跑完（不限速）')
        self.chk_fast.setObjectName('inline_label')
        self.chk_fast.setToolTip(
            '勾选后仅用 CPU 能多快读就多快，画面上结果会飞速切换（适合不重看框、只要快出统计）'
        )

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setFixedWidth(160)

        for w in [self.btn_open, self.btn_start, self.btn_stop, lbl1, self.spin_n, lbl2]:
            tb_h.addWidget(w)
        tb_h.addStretch()
        tb_h.addWidget(self.progress)
        tb_lay.addLayout(tb_h)
        tb_h2 = QHBoxLayout()
        tb_h2.addWidget(self.chk_fast)
        tb_h2.addStretch()
        tb_lay.addLayout(tb_h2)

        lay.addWidget(tb_card)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        viz_splitter = QSplitter(Qt.Orientation.Horizontal)

        raw_card, raw_lay = make_card('视 频 画 面（未标注）')
        self.video_label_raw = QLabel('尚未加载视频')
        self.video_label_raw.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label_raw.setMinimumSize(420, 312)
        self.video_label_raw.setObjectName('media_placeholder')
        self.video_info = QLabel('尚未加载视频')
        self.video_info.setObjectName('status_bar')
        raw_lay.addWidget(self.video_label_raw, 1)
        raw_lay.addWidget(self.video_info)

        ann_card, ann_lay = make_card('最 近 检 测')
        self.video_label_ann = QLabel('播放到取样帧后将显示检测画面')
        self.video_label_ann.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label_ann.setMinimumSize(420, 312)
        self.video_label_ann.setObjectName('media_placeholder')
        ann_lay.addWidget(self.video_label_ann, 1)

        viz_splitter.addWidget(raw_card)
        viz_splitter.addWidget(ann_card)
        viz_splitter.setSizes([560, 560])

        right_card, right_lay = make_card('检 测 统 计 与 日 志')
        stat_row = QHBoxLayout()
        stat_row.setSpacing(6)
        self._c_cur,  self._v_cur  = make_stat_card('0',  '当前帧目标', '#0d9488')
        self._c_cls,  self._v_cls  = make_stat_card('0',  '类别数',     '#14b8a6')
        self._c_conf, self._v_conf = make_stat_card('0%', '平均置信度', '#22c55e')
        for c in [self._c_cur, self._c_cls, self._c_conf]:
            stat_row.addWidget(c)
        right_lay.addLayout(stat_row)

        lbl_cur = QLabel('当前帧检测目标')
        lbl_cur.setObjectName('section_title')
        self.cur_text = QTextEdit()
        self.cur_text.setReadOnly(True)
        self.cur_text.setMaximumHeight(120)
        self.cur_text.setPlaceholderText('检测后在此显示当前帧结果...')

        lbl_acc = QLabel('本次检测累计统计')
        lbl_acc.setObjectName('section_title')
        self.acc_text = QTextEdit()
        self.acc_text.setReadOnly(True)
        self.acc_text.setPlaceholderText('检测完成后在此显示累计结果...')

        right_lay.addWidget(lbl_cur)
        right_lay.addWidget(self.cur_text)
        right_lay.addWidget(lbl_acc)
        right_lay.addWidget(self.acc_text, 1)

        splitter.addWidget(viz_splitter)
        splitter.addWidget(right_card)
        splitter.setSizes([1180, 420])
        lay.addWidget(splitter, 1)

        self.status_bar = QLabel('就绪 — 请打开视频文件')
        self.status_bar.setObjectName('status_bar')
        self.status_bar.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.status_bar)

        self.btn_open.clicked.connect(self._open_video)
        self.btn_start.clicked.connect(self._start_detect)
        self.btn_stop.clicked.connect(self._stop_detect)

    # ── 打开视频 ─────────────────────────────────────────────────
    def _open_video(self):
        path, _ = QFileDialog.getOpenFileName(
            self, '打开视频', '',
            '视频文件 (*.mp4 *.avi *.mov *.mkv *.wmv)'
        )
        if not path:
            return
        self._video_path = path
        cap = cv2.VideoCapture(path)
        if cap.isOpened():
            w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps    = cap.get(cv2.CAP_PROP_FPS)
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            dur    = frames / fps if fps > 0 else 0
            self.video_info.setText(
                f'{os.path.basename(path)}  |  {w}×{h}  |  '
                f'{fps:.1f}fps  |  {frames}帧  |  {dur:.1f}s'
            )
            ret, frame = cap.read()
            if ret:
                self._put_bgr_on_label(self.video_label_raw, frame)
        cap.release()
        self.btn_start.setEnabled(True)
        self.status_bar.setText('视频已加载，请点击【开始检测】')

    # ── 检测控制 ─────────────────────────────────────────────────
    def _start_detect(self):
        if not self.detector.loaded:
            QMessageBox.warning(self, '提示', '请先在【模型管理】页面加载模型')
            return
        self._all_items = []
        self.acc_text.clear()
        self.progress.setValue(0)
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.btn_open.setEnabled(False)
        self.status_bar.setText('正在检测...')

        self._thread = _VideoThread(
            self.detector,
            self._video_path,
            self.spin_n.value(),
            realtime=not self.chk_fast.isChecked(),
        )
        self._thread.frame_ready.connect(self._on_frame)
        self._thread.progress.connect(self.progress.setValue)
        self._thread.finished.connect(self._on_finished)
        self._thread.error.connect(self._on_error)
        self._thread.start()

    def _stop_detect(self):
        if self._thread and self._thread.isRunning():
            self._thread.stop()
            self._thread.wait()
        self._on_done_cleanup()
        self.status_bar.setText('已停止检测')

    @pyqtSlot(object, object, list, int, int)
    def _on_frame(self, raw, ann, items: list, frame_idx: int, total: int):
        self._put_bgr_on_label(self.video_label_raw, raw)
        if ann is not None:
            self._put_bgr_on_label(self.video_label_ann, ann)

        if ann is None:
            self.status_bar.setText(f'帧 {frame_idx + 1} / {total}（本帧未采样检测）')
            return

        self._all_items.extend(items)
        confs = [r['conf'] for r in items]
        self._v_cur.setText(str(len(items)))
        self._v_cls.setText(str(len(set(r['class_name'] for r in items))))
        self._v_conf.setText(f'{sum(confs)/len(confs):.1%}' if confs else '0%')
        lines = [f'{r["class_name"]} ({r["conf"]:.2f})' for r in items]
        self.cur_text.setPlainText('\n'.join(lines) if lines else '本取样帧未检出目标')
        self.status_bar.setText(f'帧 {frame_idx + 1} / {total} · 最近检测帧')

    def _on_finished(self):
        total  = len(self._all_items)
        counts = Counter(r['class_name'] for r in self._all_items)
        self.acc_text.setPlainText(
            '\n'.join(f'{n}: {c}' for n, c in counts.most_common())
            if counts else '无检测结果'
        )
        self.status_bar.setText(f'✓ 检测完成  |  累计检测 {total} 个目标')
        self._on_done_cleanup()

        add_record(
            '视频', os.path.basename(self._video_path),
            os.path.basename(self.detector.model_path),
            total, dict(counts)
        )
        self.request_history_refresh.emit()

    def _on_error(self, msg: str):
        self.status_bar.setText(f'✗ 错误：{msg}')
        self._on_done_cleanup()

    def _on_done_cleanup(self):
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.btn_open.setEnabled(True)
        self.progress.setValue(100)
