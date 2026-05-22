# 图片识别页 —— 打开/拖入图片，运行检测，展示统计与详情
import os
import csv
from collections import Counter
from typing import List, Dict, Optional

import cv2
import numpy as np

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QFileDialog, QScrollArea, QSplitter, QTabWidget,
    QTableWidget, QTableWidgetItem, QHeaderView,
    QProgressBar, QAbstractItemView, QMessageBox, QSizePolicy
)
from PyQt6.QtCore import Qt, pyqtSignal, QThread, pyqtSlot
from PyQt6.QtGui import QPixmap, QDragEnterEvent, QDropEvent

from utils.detector import Detector, numpy_to_pixmap
from utils.db import add_record
from ui.widgets import make_card, make_stat_card, make_page_header

try:
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
    from matplotlib.figure import Figure
    import matplotlib
    import matplotlib.font_manager as _fm
    _CN_FONTS = ['Microsoft YaHei', 'SimHei', 'SimSun',
                 'WenQuanYi Micro Hei', 'PingFang SC']
    _available = {f.name for f in _fm.fontManager.ttflist}
    _chosen = next((f for f in _CN_FONTS if f in _available), None)
    if _chosen:
        matplotlib.rcParams['font.sans-serif'] = [_chosen] + \
            matplotlib.rcParams.get('font.sans-serif', [])
    matplotlib.rcParams['axes.unicode_minus'] = False
    _MPL_OK = True
except ImportError:
    _MPL_OK = False

# 直方图：与 metrics 一致的纸面底色
_BG    = '#f7f8fa'
_AX_BG = '#ffffff'
_TXT   = '#334155'
_GRID  = '#e2e8f0'
_BAR_C  = (0.063, 0.725, 0.659, 0.80)


class _DetectThread(QThread):
    finished = pyqtSignal(list, object)
    error    = pyqtSignal(str)

    def __init__(self, detector: Detector, img_path: str):
        super().__init__()
        self.detector = detector
        self.img_path = img_path

    def run(self):
        try:
            items, annotated = self.detector.predict_image(self.img_path)
            self.finished.emit(items, annotated)
        except Exception as e:
            self.error.emit(str(e))


class ImagePage(QWidget):
    request_history_refresh = pyqtSignal()

    def __init__(self, detector: Detector, parent=None):
        super().__init__(parent)
        self.detector    = detector
        self._img_path: Optional[str]   = None
        self._results:  List[Dict]      = []
        self._annotated: Optional[np.ndarray] = None
        self._thread:   Optional[_DetectThread] = None
        self.setAcceptDrops(True)
        self._build_ui()

    # ── UI 构建 ─────────────────────────────────────────────────
    def _build_ui(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 6, 12, 8)
        lay.setSpacing(8)
        lay.addWidget(make_page_header('图 片 识 别', '打开或拖入图片，点击开始检测'))

        # 工具栏
        tb_card, tb_lay = make_card()
        tb_card.setMaximumHeight(62)
        tb_h = QHBoxLayout()
        tb_h.setSpacing(8)

        self.btn_open       = QPushButton('打开图片')
        self.btn_detect     = QPushButton('开始检测')
        self.btn_export_img = QPushButton('导出图片')
        self.btn_export_csv = QPushButton('导出 CSV')
        self.btn_clear      = QPushButton('清除')
        self.btn_open.setObjectName('primary_btn')
        self.btn_detect.setObjectName('success_btn')
        self.btn_export_img.setObjectName('secondary_btn')
        self.btn_export_csv.setObjectName('secondary_btn')
        self.btn_clear.setObjectName('danger_btn')
        self.btn_detect.setEnabled(False)
        self.btn_export_img.setEnabled(False)
        self.btn_export_csv.setEnabled(False)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setFixedWidth(140)
        self.progress.setVisible(False)

        for w in [self.btn_open, self.btn_detect,
                  self.btn_export_img, self.btn_export_csv, self.btn_clear]:
            tb_h.addWidget(w)
        tb_h.addStretch()
        tb_h.addWidget(self.progress)
        tb_lay.addLayout(tb_h)
        lay.addWidget(tb_card)

        # 主体分割
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # ── 左：图片预览 ──
        left_card, left_lay = make_card('图  片  预  览')
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.img_label = QLabel('拖拽图片到此处\n或点击【打开图片】按钮')
        self.img_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._apply_placeholder_style()
        self._scroll.setWidget(self.img_label)

        self.img_info = QLabel('尚未加载图片')
        self.img_info.setObjectName('status_bar')
        left_lay.addWidget(self._scroll, 1)
        left_lay.addWidget(self.img_info)

        # ── 右：识别结果 ──
        right_card, right_lay = make_card('识  别  结  果')
        tabs = QTabWidget()

        # Tab1: 统计摘要
        tab_summary = QWidget()
        ts = QVBoxLayout(tab_summary)
        ts.setContentsMargins(8, 8, 8, 8)
        ts.setSpacing(8)

        stat_row = QHBoxLayout()
        stat_row.setSpacing(8)
        self._c_total,   self._v_total   = make_stat_card('0',  '总检测数',   '#0d9488')
        self._c_cls,     self._v_cls     = make_stat_card('0',  '类别数',     '#14b8a6')
        self._c_avg,     self._v_avg     = make_stat_card('0%', '平均置信度', '#22c55e')
        self._c_max,     self._v_max     = make_stat_card('0%', '最高置信度', '#f59e0b')
        for c in [self._c_total, self._c_cls, self._c_avg, self._c_max]:
            stat_row.addWidget(c)
        ts.addLayout(stat_row)

        cat_title = QLabel('类别分布')
        cat_title.setObjectName('section_title')
        self.cat_table = QTableWidget(0, 3)
        self.cat_table.setHorizontalHeaderLabels(['类  别', '垃圾分类', '数  量'])
        self.cat_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.cat_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.cat_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.cat_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.cat_table.setAlternatingRowColors(True)
        ts.addWidget(cat_title)
        ts.addWidget(self.cat_table, 1)

        # Tab2: 详细数据
        tab_detail = QWidget()
        td = QVBoxLayout(tab_detail)
        td.setContentsMargins(8, 8, 8, 8)
        self.detail_table = QTableWidget(0, 8)
        self.detail_table.setHorizontalHeaderLabels(
            ['序号', '类别', '垃圾分类', '置信度', 'X1', 'Y1', 'X2', 'Y2'])
        self.detail_table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.Stretch)
        self.detail_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.detail_table.setAlternatingRowColors(True)
        td.addWidget(self.detail_table)

        # Tab3: 置信度分布
        tab_conf = QWidget()
        tc = QVBoxLayout(tab_conf)
        tc.setContentsMargins(4, 4, 4, 4)
        if _MPL_OK:
            self._conf_fig    = Figure(figsize=(5, 3), facecolor=_BG)
            self._conf_canvas = FigureCanvas(self._conf_fig)
            tc.addWidget(self._conf_canvas)
        else:
            tc.addWidget(QLabel('需安装 matplotlib'))

        tabs.addTab(tab_summary, '统计摘要')
        tabs.addTab(tab_detail,  '详细数据')
        tabs.addTab(tab_conf,    '置信度分布')
        right_lay.addWidget(tabs)

        splitter.addWidget(left_card)
        splitter.addWidget(right_card)
        splitter.setSizes([520, 580])
        lay.addWidget(splitter, 1)

        self.status_bar = QLabel('就绪 — 请打开图片')
        self.status_bar.setObjectName('status_bar')
        self.status_bar.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.status_bar)

        # 连接按钮
        self.btn_open.clicked.connect(self._open_image)
        self.btn_detect.clicked.connect(self._start_detect)
        self.btn_export_img.clicked.connect(self._export_image)
        self.btn_export_csv.clicked.connect(self._export_csv)
        self.btn_clear.clicked.connect(self._clear)

    # ── 图片加载 ────────────────────────────────────────────────
    def _open_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, '打开图片', '',
            '图片文件 (*.jpg *.jpeg *.png *.bmp *.webp)'
        )
        if path:
            self._load_image(path)

    def _load_image(self, path: str):
        self._img_path  = path
        self._results   = []
        self._annotated = None
        pixmap = QPixmap(path)
        if pixmap.isNull():
            self.status_bar.setText('图片加载失败')
            return
        self._show_pixmap(pixmap)
        size = os.path.getsize(path) / 1024
        self.img_info.setText(
            f'{os.path.basename(path)}  |  '
            f'{pixmap.width()}×{pixmap.height()}  |  {size:.1f} KB'
        )
        self.btn_detect.setEnabled(True)
        self.btn_export_img.setEnabled(False)
        self.btn_export_csv.setEnabled(False)
        self.status_bar.setText('图片已加载，请点击【开始检测】')

    def _show_pixmap(self, pixmap: QPixmap):
        vp = self._scroll.viewport()
        w  = vp.width()  or 480
        h  = vp.height() or 400
        scaled = pixmap.scaled(
            w, h,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        self.img_label.setPixmap(scaled)
        self.img_label.setStyleSheet('')
        self.img_label.resize(scaled.size())

    # ── 检测流程 ────────────────────────────────────────────────
    def _start_detect(self):
        if not self.detector.loaded:
            QMessageBox.warning(self, '提示', '模型尚未加载，请先在【模型管理】页面加载模型')
            return
        self.btn_detect.setEnabled(False)
        self.btn_open.setEnabled(False)
        self.progress.setVisible(True)
        self.status_bar.setText('正在检测中...')

        self._thread = _DetectThread(self.detector, self._img_path)
        self._thread.finished.connect(self._on_detect_done)
        self._thread.error.connect(self._on_detect_error)
        self._thread.start()

    @pyqtSlot(list, object)
    def _on_detect_done(self, results: list, annotated):
        self._results   = results
        self._annotated = annotated
        self.progress.setVisible(False)
        self.btn_detect.setEnabled(True)
        self.btn_open.setEnabled(True)

        self._show_pixmap(numpy_to_pixmap(annotated))
        self._update_stats()
        self.btn_export_img.setEnabled(True)
        self.btn_export_csv.setEnabled(True)
        self.status_bar.setText(f'✓ 检测完成  |  共检测到 {len(results)} 个目标')

        # 写入历史
        cat_dist = dict(Counter(r['class_name'] for r in results))
        add_record(
            '图片', os.path.basename(self._img_path),
            os.path.basename(self.detector.model_path),
            len(results), cat_dist
        )
        self.request_history_refresh.emit()

    @pyqtSlot(str)
    def _on_detect_error(self, msg: str):
        self.progress.setVisible(False)
        self.btn_detect.setEnabled(True)
        self.btn_open.setEnabled(True)
        self.status_bar.setText(f'✗ 检测失败：{msg}')
        QMessageBox.critical(self, '检测错误', msg)

    # ── 更新统计面板 ─────────────────────────────────────────────
    def _update_stats(self):
        results = self._results
        total   = len(results)
        confs   = [r['conf'] for r in results]
        avg_c   = sum(confs) / len(confs) if confs else 0.0
        max_c   = max(confs)              if confs else 0.0
        classes = len(set(r['class_name'] for r in results))

        self._v_total.setText(str(total))
        self._v_cls.setText(str(classes))
        self._v_avg.setText(f'{avg_c:.1%}')
        self._v_max.setText(f'{max_c:.1%}')

        # 类别分布表
        counts = Counter(
            (r['class_name'], r['category']) for r in results
        )
        self.cat_table.setRowCount(len(counts))
        for i, ((name, cat), cnt) in enumerate(
                sorted(counts.items(), key=lambda x: -x[1])):
            for col, val in enumerate([name, cat, str(cnt)]):
                item = QTableWidgetItem(val)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.cat_table.setItem(i, col, item)

        # 详细数据表
        self.detail_table.setRowCount(total)
        for i, r in enumerate(results):
            vals = [
                str(r['index']), r['class_name'], r['category'],
                f"{r['conf']:.3f}",
                str(r['x1']), str(r['y1']), str(r['x2']), str(r['y2']),
            ]
            for col, val in enumerate(vals):
                item = QTableWidgetItem(val)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.detail_table.setItem(i, col, item)

        # 置信度直方图
        if _MPL_OK and confs:
            self._conf_fig.clear()
            ax = self._conf_fig.add_subplot(111)
            ax.set_facecolor(_AX_BG)
            self._conf_fig.set_facecolor(_BG)
            ax.hist(confs, bins=10, range=(0, 1),
                    color=_BAR_C, edgecolor=(0.88, 0.91, 0.94, 1.0))
            ax.set_xlabel('置信度', color=_TXT, fontsize=9)
            ax.set_ylabel('数量',   color=_TXT, fontsize=9)
            ax.set_title('置信度分布', color=_TXT, fontsize=10)
            ax.tick_params(colors=_TXT, labelsize=8)
            ax.grid(True, alpha=0.45, color=_GRID, linestyle='--')
            for sp in ax.spines.values():
                sp.set_color((0.82, 0.86, 0.90, 1.0))
            self._conf_fig.tight_layout()
            self._conf_canvas.draw()

    # ── 导出 ─────────────────────────────────────────────────────
    def _export_image(self):
        if self._annotated is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, '导出标注图片', '', '图片 (*.jpg *.png)'
        )
        if path:
            cv2.imwrite(path, self._annotated)
            self.status_bar.setText(f'图片已导出：{path}')

    def _export_csv(self):
        if not self._results:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, '导出 CSV', '', 'CSV 文件 (*.csv)'
        )
        if path:
            fields = ['index', 'class_name', 'category',
                      'conf', 'x1', 'y1', 'x2', 'y2', 'area']
            with open(path, 'w', newline='', encoding='utf-8-sig') as f:
                writer = csv.DictWriter(f, fieldnames=fields,
                                        extrasaction='ignore')
                writer.writeheader()
                writer.writerows(self._results)
            self.status_bar.setText(f'CSV 已导出：{path}')

    # ── 清除 ─────────────────────────────────────────────────────
    def _clear(self):
        self._img_path  = None
        self._results   = []
        self._annotated = None
        self.img_label.clear()
        self._apply_placeholder_style()
        self.img_info.setText('尚未加载图片')
        self.btn_detect.setEnabled(False)
        self.btn_export_img.setEnabled(False)
        self.btn_export_csv.setEnabled(False)
        self.cat_table.setRowCount(0)
        self.detail_table.setRowCount(0)
        for v, t in [(self._v_total, '0'), (self._v_cls, '0'),
                     (self._v_avg, '0%'), (self._v_max, '0%')]:
            v.setText(t)
        if _MPL_OK:
            self._conf_fig.clear()
            self._conf_canvas.draw()
        self.status_bar.setText('就绪 — 请打开图片')

    def _apply_placeholder_style(self):
        self.img_label.setText('拖拽图片到此处\n或点击【打开图片】按钮')
        self.img_label.setObjectName('image_placeholder')
        self.img_label.setStyleSheet('')

    # ── 拖放支持 ─────────────────────────────────────────────────
    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent):
        urls = event.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            if path.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp')):
                self._load_image(path)
