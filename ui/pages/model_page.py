# 模型管理页 —— 路径配置、参数调整、模型信息
import os
import json

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QPushButton, QLineEdit, QTextEdit,
    QProgressBar, QDoubleSpinBox, QSpinBox,
    QFileDialog, QMessageBox
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, pyqtSlot

from utils.detector import Detector, DEFAULT_MODEL_PATH
from ui.widgets import make_card, make_page_header

_ROOT = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
)
_CLASSIFY_RULE_PATH = os.path.join(_ROOT, 'datasets', 'classify_rule.json')


class _LoadThread(QThread):
    success = pyqtSignal()
    error   = pyqtSignal(str)

    def __init__(self, detector: Detector):
        super().__init__()
        self.detector = detector

    def run(self):
        try:
            self.detector.load()
            self.success.emit()
        except Exception as e:
            self.error.emit(str(e))


class ModelPage(QWidget):
    model_changed = pyqtSignal(str)

    def __init__(self, detector: Detector, parent=None):
        super().__init__(parent)
        self.detector = detector
        self._thread  = None
        self._build_ui()

    # ── UI 构建 ─────────────────────────────────────────────────
    def _build_ui(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 6, 12, 8)
        lay.setSpacing(10)
        lay.addWidget(make_page_header('模 型 管 理', '配置模型路径、检测参数，查看模型信息'))

        # 顶部状态
        self.top_status = QLabel('初始化中...')
        self.top_status.setObjectName('status_bar')
        self.top_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.top_status)

        # ── 模型文件设置 ──
        card1, c1 = make_card('模  型  文  件  设  置')
        path_row = QHBoxLayout()
        lbl_path = QLabel('当前模型路径：')
        lbl_path.setObjectName('inline_label')
        self.inp_path = QLineEdit(self.detector.model_path)
        self.inp_path.setReadOnly(True)
        self.btn_browse = QPushButton('浏  览')
        self.btn_browse.setObjectName('secondary_btn')
        self.btn_browse.setFixedWidth(80)
        path_row.addWidget(lbl_path)
        path_row.addWidget(self.inp_path, 1)
        path_row.addWidget(self.btn_browse)
        c1.addLayout(path_row)

        self.lbl_file_status = QLabel('尚未验证')
        self.lbl_file_status.setObjectName('status_bar')
        c1.addWidget(self.lbl_file_status)

        load_row = QHBoxLayout()
        self.btn_load = QPushButton('验证并加载模型')
        self.btn_load.setObjectName('primary_btn')
        self.load_bar = QProgressBar()
        self.load_bar.setRange(0, 0)
        self.load_bar.setFixedWidth(120)
        self.load_bar.setVisible(False)
        load_row.addWidget(self.btn_load)
        load_row.addWidget(self.load_bar)
        load_row.addStretch()
        c1.addLayout(load_row)

        hint = QLabel(f'默认模型：runs/detect/train/weights/best.pt')
        hint.setObjectName('hint_text')
        c1.addWidget(hint)
        lay.addWidget(card1)

        # ── 检测参数 ──
        card2, c2 = make_card('检  测  参  数  设  置')
        grid = QGridLayout()
        grid.setSpacing(10)

        param_labels = ['置信度阈值（conf）', 'IoU 阈值（iou）', '最大检测数（max_det）']
        self.inp_conf = QDoubleSpinBox()
        self.inp_conf.setRange(0.01, 1.0)
        self.inp_conf.setSingleStep(0.05)
        self.inp_conf.setDecimals(2)
        self.inp_conf.setValue(self.detector.conf)

        self.inp_iou = QDoubleSpinBox()
        self.inp_iou.setRange(0.01, 1.0)
        self.inp_iou.setSingleStep(0.05)
        self.inp_iou.setDecimals(2)
        self.inp_iou.setValue(self.detector.iou)

        self.inp_max_det = QSpinBox()
        self.inp_max_det.setRange(1, 1000)
        self.inp_max_det.setValue(self.detector.max_det)

        for i, (text, inp) in enumerate(
                zip(param_labels, [self.inp_conf, self.inp_iou, self.inp_max_det])):
            lbl = QLabel(text)
            lbl.setObjectName('inline_label')
            inp.setFixedWidth(100)
            grid.addWidget(lbl, i, 0)
            grid.addWidget(inp, i, 1)

        param_hint = QLabel(
            '• 置信度阈值：过滤低置信度结果（推荐 0.25~0.5；少检可适当调低）\n'
            '• IoU 阈值：控制 NMS 重叠程度（默认 0.70；目标靠得近时可适当调高）\n'
            '• 最大检测数：单帧最多检测目标数量'
        )
        param_hint.setObjectName('hint_text')

        self.btn_save_params = QPushButton('保存设置')
        self.btn_save_params.setObjectName('primary_btn')

        c2.addLayout(grid)
        c2.addWidget(param_hint)
        c2.addWidget(self.btn_save_params)
        lay.addWidget(card2)

        # ── 模型信息 ──
        card3, c3 = make_card('模  型  信  息  与  类  别  说  明')
        self.model_info = QTextEdit()
        self.model_info.setReadOnly(True)
        self.model_info.setMinimumHeight(160)
        c3.addWidget(self.model_info)
        lay.addWidget(card3)
        lay.addStretch()

        # 初始化
        self._refresh_file_status()
        self._load_model_info()

        # 连接
        self.btn_browse.clicked.connect(self._browse_model)
        self.btn_load.clicked.connect(self._load_model)
        self.btn_save_params.clicked.connect(self._save_params)

    # ── 模型浏览与验证 ───────────────────────────────────────────
    def _browse_model(self):
        path, _ = QFileDialog.getOpenFileName(
            self, '选择模型文件', '',
            '模型文件 (*.pt *.pth *.onnx)'
        )
        if path:
            self.detector.model_path = path
            self.inp_path.setText(path)
            self._refresh_file_status()

    def _refresh_file_status(self):
        path = self.detector.model_path
        if os.path.exists(path):
            size = os.path.getsize(path) / 1024 / 1024
            self.lbl_file_status.setText(
                f'模型文件存在  |  大小：{size:.1f} MB'
            )
            self.lbl_file_status.setStyleSheet('color: #16a34a;')
        else:
            self.lbl_file_status.setText('模型文件不存在')
            self.lbl_file_status.setStyleSheet('color: #ef4444;')

    def _load_model(self):
        if not os.path.exists(self.detector.model_path):
            QMessageBox.warning(self, '提示', '模型文件不存在，请先选择有效的模型文件')
            return
        self.btn_load.setEnabled(False)
        self.load_bar.setVisible(True)
        self.top_status.setText('正在加载模型...')

        self._thread = _LoadThread(self.detector)
        self._thread.success.connect(self._on_load_success)
        self._thread.error.connect(self._on_load_error)
        self._thread.start()

    def trigger_load(self):
        """供主窗口自动加载时调用（不弹警告框）"""
        if os.path.exists(self.detector.model_path):
            self._load_model()

    @pyqtSlot()
    def _on_load_success(self):
        self.btn_load.setEnabled(True)
        self.load_bar.setVisible(False)
        self.update_status(loaded=True)
        self._load_model_info()
        self.model_changed.emit(self.detector.model_path)

    @pyqtSlot(str)
    def _on_load_error(self, msg: str):
        self.btn_load.setEnabled(True)
        self.load_bar.setVisible(False)
        self.update_status(loaded=False, msg=msg)
        QMessageBox.critical(self, '加载失败', msg)

    def update_status(self, loaded: bool, msg: str = ''):
        if loaded:
            text = f'模型已加载：{os.path.basename(self.detector.model_path)}'
            style = (
                'background:rgba(34,197,94,0.10); border:1px solid rgba(34,197,94,0.22);'
                ' border-radius:8px; padding:6px 12px;'
                ' font-size:12px; color:#15803d;'
            )
        else:
            text = f'模型未加载' + (f'：{msg}' if msg else '')
            style = (
                'background:rgba(239,68,68,0.08); border:1px solid rgba(239,68,68,0.20);'
                ' border-radius:8px; padding:6px 12px;'
                ' font-size:12px; color:#b91c1c;'
            )
        self.top_status.setText(text)
        self.top_status.setStyleSheet(style)

    # ── 参数保存 ─────────────────────────────────────────────────
    def _save_params(self):
        self.detector.update_params(
            self.inp_conf.value(),
            self.inp_iou.value(),
            self.inp_max_det.value()
        )
        QMessageBox.information(self, '提示', '检测参数已保存')

    # ── 模型信息展示 ─────────────────────────────────────────────
    def _load_model_info(self):
        try:
            with open(_CLASSIFY_RULE_PATH, 'r', encoding='utf-8') as f:
                rule = json.load(f)
        except Exception:
            rule = {}

        lines = [
            '═══ 模型基本信息 ═══',
            '模型架构：YOLOv8n（纳米版）',
            '训练数据集：垃圾分类数据集（44 类）',
            '训练轮次：100 Epochs',
            '输入尺寸：640×640',
            '',
            '═══ 检测类别（44 类）═══',
        ]
        if rule:
            for cat, items in rule.items():
                lines.append(f'\n【{cat}】（{len(items)} 类）')
                lines.append('  ' + '、'.join(items))
        else:
            lines.append('（类别规则文件未找到）')

        self.model_info.setPlainText('\n'.join(lines))
