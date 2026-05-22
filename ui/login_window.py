# 登录 / 注册窗口
import os
import json

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QStackedWidget, QGraphicsDropShadowEffect, QDialog,
    QFrame, QMessageBox,
)
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QColor, QPainter, QLinearGradient

from utils.styles import LOGIN_STYLE

_USERS_FILE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'users.json'
)


def _load_users() -> dict:
    if os.path.exists(_USERS_FILE):
        with open(_USERS_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {'admin': 'admin123'}


def _save_users(users: dict):
    with open(_USERS_FILE, 'w', encoding='utf-8') as f:
        json.dump(users, f, ensure_ascii=False, indent=2)


class LoginWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('垃圾分类检测系统 — 登录')
        self.setMinimumSize(440, 500)
        self.resize(480, 560)
        self.setObjectName('login_bg')
        self.setStyleSheet(LOGIN_STYLE)
        self._build_ui()
        self._connect_signals()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), max(self.height(), 1)
        # 深蓝灰径向过渡 + 右下角一抹松石绿（克制、不偏荧光）
        grad = QLinearGradient(0, 0, float(w), float(h))
        grad.setColorAt(0.0, QColor('#090f18'))
        grad.setColorAt(0.42, QColor('#161f2e'))
        grad.setColorAt(0.72, QColor('#1e2a38'))
        grad.setColorAt(1.0, QColor('#0c4f4a'))
        painter.fillRect(self.rect(), grad)

    # ── 构建 UI ─────────────────────────────────────────────────
    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.addStretch(1)

        row = QHBoxLayout()
        row.addStretch(1)

        card = QFrame()
        card.setObjectName('login_card')
        card.setMinimumWidth(380)
        card.setMaximumWidth(420)
        row.addWidget(card, 0, Qt.AlignmentFlag.AlignVCenter)
        row.addStretch(1)
        root.addLayout(row)
        root.addStretch(1)

        shadow = QGraphicsDropShadowEffect()
        shadow.setBlurRadius(36)
        shadow.setOffset(0, 6)
        shadow.setColor(QColor(15, 23, 42, 40))
        card.setGraphicsEffect(shadow)

        c_lay = QVBoxLayout(card)
        c_lay.setContentsMargins(36, 32, 36, 32)
        c_lay.setSpacing(14)

        title_lbl = QLabel('垃圾分类检测系统')
        title_lbl.setObjectName('login_card_title')
        title_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title_lbl.setWordWrap(True)

        # Tab 切换按钮
        tab_row = QHBoxLayout()
        tab_row.setSpacing(8)
        self.btn_tab_login = QPushButton('登  录')
        self.btn_tab_login.setObjectName('login_tab_btn')
        self.btn_tab_login.setCheckable(True)
        self.btn_tab_login.setChecked(True)

        self.btn_tab_reg = QPushButton('注  册')
        self.btn_tab_reg.setObjectName('login_tab_btn')
        self.btn_tab_reg.setCheckable(True)

        tab_row.addStretch()
        tab_row.addWidget(self.btn_tab_login)
        tab_row.addWidget(self.btn_tab_reg)
        tab_row.addStretch()

        # 表单堆叠
        self.stack = QStackedWidget()

        # ── 登录表单 ──
        login_form = QWidget()
        lf = QVBoxLayout(login_form)
        lf.setContentsMargins(0, 0, 0, 0)
        lf.setSpacing(8)

        self.inp_user = QLineEdit()
        self.inp_user.setObjectName('login_input')
        self.inp_user.setPlaceholderText('请输入用户名')

        self.inp_pass = QLineEdit()
        self.inp_pass.setObjectName('login_input')
        self.inp_pass.setPlaceholderText('请输入密码')
        self.inp_pass.setEchoMode(QLineEdit.EchoMode.Password)

        self.msg_login = QLabel('')
        self.msg_login.setObjectName('login_error_msg')
        self.msg_login.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.btn_submit_login = QPushButton('登  录')
        self.btn_submit_login.setObjectName('login_submit_btn')

        lf.addWidget(self.inp_user)
        lf.addWidget(self.inp_pass)
        lf.addWidget(self.msg_login)
        lf.addWidget(self.btn_submit_login)
        # 堆叠页高度按「注册」页为准，多余空白收在按钮下方，避免登录按钮被顶远
        lf.addStretch(1)

        # ── 注册表单 ──
        reg_form = QWidget()
        rf = QVBoxLayout(reg_form)
        rf.setContentsMargins(0, 0, 0, 0)
        rf.setSpacing(8)

        self.inp_reg_user  = QLineEdit()
        self.inp_reg_user.setObjectName('login_input')
        self.inp_reg_user.setPlaceholderText('设置用户名')

        self.inp_reg_pass  = QLineEdit()
        self.inp_reg_pass.setObjectName('login_input')
        self.inp_reg_pass.setPlaceholderText('设置密码')
        self.inp_reg_pass.setEchoMode(QLineEdit.EchoMode.Password)

        self.inp_reg_pass2 = QLineEdit()
        self.inp_reg_pass2.setObjectName('login_input')
        self.inp_reg_pass2.setPlaceholderText('确认密码')
        self.inp_reg_pass2.setEchoMode(QLineEdit.EchoMode.Password)

        self.btn_submit_reg = QPushButton('注  册')
        self.btn_submit_reg.setObjectName('login_submit_btn')

        rf.addWidget(self.inp_reg_user)
        rf.addWidget(self.inp_reg_pass)
        rf.addWidget(self.inp_reg_pass2)
        rf.addWidget(self.btn_submit_reg)
        rf.addStretch(1)

        self.stack.addWidget(login_form)
        self.stack.addWidget(reg_form)

        c_lay.addWidget(title_lbl)
        c_lay.addSpacing(4)
        c_lay.addLayout(tab_row)
        c_lay.addWidget(self.stack)

    # ── 信号连接 ────────────────────────────────────────────────
    def _connect_signals(self):
        self.btn_tab_login.clicked.connect(lambda: self._switch_tab(0))
        self.btn_tab_reg.clicked.connect(lambda: self._switch_tab(1))
        self.btn_submit_login.clicked.connect(self._do_login)
        self.btn_submit_reg.clicked.connect(self._do_register)
        self.inp_pass.returnPressed.connect(self._do_login)

    def _switch_tab(self, idx: int):
        self.btn_tab_login.setChecked(idx == 0)
        self.btn_tab_reg.setChecked(idx == 1)
        self.stack.setCurrentIndex(idx)
        if idx == 1:
            self._clear_msg(self.msg_login)

    # ── 登录逻辑 ────────────────────────────────────────────────
    def _do_login(self):
        username = self.inp_user.text().strip()
        password = self.inp_pass.text()
        if not username or not password:
            self._set_msg(self.msg_login, '用户名或密码不能为空', error=True)
            return
        users = _load_users()
        if username not in users:
            self._set_msg(self.msg_login, '用户不存在', error=True)
            return
        if users.get(username) != password:
            self._set_msg(self.msg_login, '密码错误', error=True)
            return
        self._clear_msg(self.msg_login)
        self._show_success_toast(username)

    def _show_success_toast(self, username: str):
        dlg = _ToastDialog(f'欢迎回来，{username} ！', parent=self)
        dlg.show()
        QTimer.singleShot(1400, lambda: self._enter_main(username, dlg))

    def _enter_main(self, username: str, dlg: 'QDialog'):
        dlg.close()
        from ui.main_window import MainWindow
        self._main = MainWindow(username)
        self._main.show()
        self.close()

    # ── 注册逻辑 ────────────────────────────────────────────────
    def _do_register(self):
        username = self.inp_reg_user.text().strip()
        password = self.inp_reg_pass.text()
        password2 = self.inp_reg_pass2.text()
        if not username or not password:
            QMessageBox.warning(self, '提示', '用户名或密码不能为空')
            return
        if password != password2:
            QMessageBox.warning(self, '提示', '两次输入的密码不一致')
            return
        users = _load_users()
        if username in users:
            QMessageBox.warning(self, '提示', '用户名已被注册')
            return
        users[username] = password
        _save_users(users)
        QMessageBox.information(self, '提示', '注册成功')
        self.inp_reg_user.clear()
        self.inp_reg_pass.clear()
        self.inp_reg_pass2.clear()
        self._switch_tab(0)

    def _set_msg(self, label: QLabel, text: str, error: bool):
        color = '#ef4444' if error else '#16a34a'
        label.setStyleSheet(
            f'color: {color}; font-family: SimSun; font-size: 12px; background: transparent;'
        )
        label.setText(text)

    def _clear_msg(self, label: QLabel):
        label.setText('')
        label.setStyleSheet('background: transparent;')


class _ToastDialog(QDialog):
    """登录成功浮动提示框（无边框、自动居中、1.4 秒后关闭）"""

    def __init__(self, message: str, parent=None):
        super().__init__(parent)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint |
            Qt.WindowType.Dialog |
            Qt.WindowType.WindowStaysOnTopHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self._build(message)
        self.adjustSize()
        self._center_on_parent(parent)

    def _build(self, message: str):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        from PyQt6.QtWidgets import QFrame
        card = QFrame(self)
        card.setStyleSheet("""
            QFrame {
                background: rgba(255,255,255,0.96);
                border: 1px solid rgba(17,24,39,0.10);
                border-radius: 16px;
            }
        """)
        card_lay = QVBoxLayout(card)
        card_lay.setContentsMargins(32, 20, 32, 20)
        card_lay.setSpacing(6)

        icon = QLabel('✓')
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon.setStyleSheet('font-size: 32px; background: transparent; border: none;')

        text = QLabel(message)
        text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        text.setStyleSheet(
            'font-size: 16px; font-weight: 800;'
            'color: #111827; background: transparent; border: none;'
        )

        sub = QLabel('正在进入系统...')
        sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub.setStyleSheet(
            'font-size: 12px;'
            'color: rgba(17, 24, 39, 0.60); background: transparent; border: none;'
        )

        card_lay.addWidget(icon)
        card_lay.addWidget(text)
        card_lay.addWidget(sub)
        layout.addWidget(card)

        from PyQt6.QtWidgets import QGraphicsDropShadowEffect
        shadow = QGraphicsDropShadowEffect()
        shadow.setBlurRadius(36)
        shadow.setOffset(0, 6)
        shadow.setColor(QColor(17, 24, 39, 40))
        card.setGraphicsEffect(shadow)

    def _center_on_parent(self, parent):
        if parent is None:
            return
        pg = parent.geometry()
        self.move(
            pg.x() + (pg.width()  - self.width())  // 2,
            pg.y() + (pg.height() - self.height()) // 2,
        )
