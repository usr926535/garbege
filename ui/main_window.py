# 主窗口 —— 顶部导航栏 + 页面堆叠
from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QStackedWidget, QButtonGroup, QMessageBox
)
from PyQt6.QtCore import Qt, QTimer


from utils.styles import MAIN_STYLE
from utils.detector import Detector, DEFAULT_MODEL_PATH
from utils.db import init_db

from ui.pages.image_page   import ImagePage
from ui.pages.video_page   import VideoPage
from ui.pages.camera_page  import CameraPage
from ui.pages.history_page import HistoryPage
from ui.pages.model_page   import ModelPage
from ui.pages.metrics_page import MetricsPage


class _CentralWidget(QWidget):
    pass


class _NavBar(QWidget):
    """顶部导航栏（带手绘渐变）"""

    def __init__(self, username: str, parent=None):
        super().__init__(parent)
        self.setObjectName('navbar')
        self.setFixedHeight(56)
        self._build(username)

    def _build(self, username: str):
        lay = QHBoxLayout(self)
        lay.setContentsMargins(16, 0, 16, 0)
        lay.setSpacing(4)

        # Logo
        logo = QLabel('垃圾分类检测系统')
        logo.setObjectName('navbar_title')
        lay.addWidget(logo)
        lay.addSpacing(24)

        # 导航按钮
        self.btn_group = QButtonGroup(self)
        self.btn_group.setExclusive(True)

        nav_items = [
            ('image',   '图片识别'),
            ('video',   '视频识别'),
            ('camera',  '摄像头'),
            ('history', '检测历史'),
            ('model',   '模型管理'),
            ('metrics', '指标展示'),
        ]
        self.nav_btns: dict = {}
        for key, text in nav_items:
            btn = QPushButton(text)
            btn.setObjectName('nav_btn')
            btn.setCheckable(True)
            self.btn_group.addButton(btn)
            self.nav_btns[key] = btn
            lay.addWidget(btn)

        lay.addStretch()

        # 用户信息
        user_lbl = QLabel(f'{username}')
        user_lbl.setObjectName('navbar_user')
        self.btn_logout = QPushButton('退 出')
        self.btn_logout.setObjectName('logout_btn')
        lay.addWidget(user_lbl)
        lay.addSpacing(6)
        lay.addWidget(self.btn_logout)


class MainWindow(QMainWindow):
    def __init__(self, username: str = 'admin'):
        super().__init__()
        self.setWindowTitle('垃圾分类检测系统')
        self.setMinimumSize(1200, 750)
        self.resize(1400, 860)
        self.setStyleSheet(MAIN_STYLE)

        init_db()
        self.detector  = Detector()
        self._username = username

        self._build_ui()
        self._connect_signals()
        # 延迟加载模型，避免阻塞窗口显示
        QTimer.singleShot(400, self._auto_load_model)

    # ── 布局构建 ────────────────────────────────────────────────
    def _build_ui(self):
        central = _CentralWidget()
        central.setObjectName('central_widget')
        self.setCentralWidget(central)

        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # 顶部导航栏
        self.navbar = _NavBar(self._username, self)
        root.addWidget(self.navbar)

        # 内容堆叠
        self.stack = QStackedWidget()
        root.addWidget(self.stack)

        self.page_image   = ImagePage(self.detector)
        self.page_video   = VideoPage(self.detector)
        self.page_camera  = CameraPage(self.detector)
        self.page_history = HistoryPage()
        self.page_model   = ModelPage(self.detector)
        self.page_metrics = MetricsPage()

        for page in [self.page_image, self.page_video, self.page_camera,
                     self.page_history, self.page_model, self.page_metrics]:
            self.stack.addWidget(page)

        # 默认显示图片识别页
        self.navbar.nav_btns['image'].setChecked(True)
        self.stack.setCurrentIndex(0)
        self._last_stack_idx = 0

    # ── 信号连接 ────────────────────────────────────────────────
    def _connect_signals(self):
        page_map = {
            'image': 0, 'video': 1, 'camera': 2,
            'history': 3, 'model': 4, 'metrics': 5,
        }
        for key, btn in self.navbar.nav_btns.items():
            idx = page_map[key]
            btn.clicked.connect(lambda _checked, i=idx: self.stack.setCurrentIndex(i))

        self.stack.currentChanged.connect(self._on_stack_page_changed)
        self.navbar.btn_logout.clicked.connect(self._logout)

        # 检测完成 → 自动刷新历史页
        self.page_image.request_history_refresh.connect(self.page_history.refresh_data)
        self.page_video.request_history_refresh.connect(self.page_history.refresh_data)
        self.page_camera.request_history_refresh.connect(self.page_history.refresh_data)
        # 模型加载成功 → 指标页优先使用该次训练的 results.csv（与 weights 同 run）
        self.page_model.model_changed.connect(self.page_metrics.sync_results_csv_from_weights)

    def _on_stack_page_changed(self, index: int):
        prev = getattr(self, '_last_stack_idx', None)
        if prev == 5 and index != 5:
            self.page_metrics.on_nav_hidden()
        if index == 5:
            self.page_metrics.on_nav_shown()
        self._last_stack_idx = index

    # ── 自动加载最佳模型 ─────────────────────────────────────────
    def _auto_load_model(self):
        import os
        if os.path.exists(self.detector.model_path):
            self.page_model.trigger_load()
        else:
            self.page_model.update_status(
                loaded=False, msg='默认模型文件不存在，请在模型管理页手动指定'
            )

    # ── 退出登录 ─────────────────────────────────────────────────
    def _logout(self):
        reply = QMessageBox.question(
            self, '退出确认', '确定要退出登录吗？',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        if reply == QMessageBox.StandardButton.Yes:
            from ui.login_window import LoginWindow
            self._login_win = LoginWindow()
            self._login_win.show()
            self.close()
