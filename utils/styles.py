# 全局 QSS：偏杂志/编辑器风 — 大块面用 Slate 中性灰白，青石绿仅存于交互强调与主按钮。
MAIN_STYLE = """
/* ── 全局基础 ─────────────────────────────────── */
QWidget {
    font-family: "Segoe UI", "Microsoft YaHei UI", "Microsoft YaHei", "PingFang SC", Arial, sans-serif;
    font-size: 13px;
    color: #0f172a;
}

QMainWindow {
    background: #e8ecf1;
}

QWidget#central_widget {
    background: qlineargradient(
        spread:pad, x1:0, y1:0, x2:0, y2:1,
        stop:0 #fafbfc,
        stop:0.5 #f4f6f9,
        stop:1 #eef1f6
    );
}

/* ── 顶部导航栏 ──────────────────────────────── */
QWidget#navbar {
    background: rgba(252, 252, 253, 0.98);
    border: none;
    border-bottom: 1px solid rgba(15, 23, 42, 0.06);
}

QLabel#navbar_title {
    color: #0f172a;
    font-size: 16px;
    font-weight: 700;
    letter-spacing: 0.02em;
    background: transparent;
}

QLabel#navbar_user {
    color: rgba(15, 23, 42, 0.58);
    font-size: 12px;
    background: transparent;
}

QPushButton#nav_btn {
    background: transparent;
    color: rgba(15, 23, 42, 0.62);
    border: none;
    border-bottom: 2px solid transparent;
    padding: 10px 14px;
    margin: 0 2px;
    font-size: 13px;
    font-weight: 600;
    border-radius: 0px;
}

QPushButton#nav_btn:hover {
    background: rgba(15, 23, 42, 0.04);
    color: #0f172a;
    border-radius: 8px;
    border-bottom: 2px solid transparent;
}

QPushButton#nav_btn:checked {
    background: transparent;
    color: #0f172a;
    font-weight: 700;
    border-radius: 0px;
    border-bottom: 2px solid #0d9488;
}

/* ── 页面标题区 ───────────────────────────────── */
QFrame#page_header {
    background: rgba(255, 255, 255, 0.88);
    border: none;
    border-bottom: 1px solid rgba(15, 23, 42, 0.06);
}

QLabel#page_title {
    font-size: 17px;
    font-weight: 700;
    letter-spacing: 0.01em;
    color: #0f172a;
    background: transparent;
}

QLabel#page_subtitle {
    font-size: 12px;
    color: rgba(15, 23, 42, 0.52);
    background: transparent;
}

/* ── 卡片 ────────────────────────────────────── */
QFrame#card {
    background: #ffffff;
    border: 1px solid rgba(15, 23, 42, 0.065);
    border-radius: 14px;
}

QLabel#card_title {
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 0.02em;
    color: rgba(15, 23, 42, 0.72);
    background: rgba(248, 250, 252, 1);
    border-bottom: 1px solid rgba(15, 23, 42, 0.06);
    padding: 9px 16px;
    border-top-left-radius: 14px;
    border-top-right-radius: 14px;
}

/* ── 统计卡片 ────────────────────────────────── */
QLabel#stat_value {
    font-size: 26px;
    font-weight: 700;
    color: #0f172a;
    background: transparent;
}

QLabel#stat_label {
    font-size: 12px;
    color: rgba(15, 23, 42, 0.48);
    background: transparent;
}

/* ── 主要按钮 ────────────────────────────────── */
QPushButton#primary_btn {
    background: qlineargradient(
        spread:pad, x1:0, y1:0, x2:1, y2:0,
        stop:0 #14b8a6,
        stop:1 #0d9488
    );
    color: #ffffff;
    border: none;
    border-radius: 10px;
    padding: 9px 20px;
    font-size: 13px;
    font-weight: 700;
    min-width: 88px;
}
QPushButton#primary_btn:hover {
    background: qlineargradient(
        spread:pad, x1:0, y1:0, x2:1, y2:0,
        stop:0 #2dd4bf,
        stop:1 #14b8a6
    );
}
QPushButton#primary_btn:pressed {
    background: #0f766e;
}
QPushButton#primary_btn:disabled {
    background: rgba(13, 148, 136, 0.35);
    color: rgba(255, 255, 255, 0.92);
}

/* ── 次要按钮 ────────────────────────────────── */
QPushButton#secondary_btn {
    background: #ffffff;
    color: #334155;
    border: 1px solid rgba(15, 23, 42, 0.12);
    border-radius: 10px;
    padding: 8px 18px;
    font-size: 13px;
    font-weight: 600;
    min-width: 88px;
}
QPushButton#secondary_btn:hover {
    background: rgba(15, 23, 42, 0.04);
    border-color: rgba(15, 23, 42, 0.18);
    color: #0f172a;
}
QPushButton#secondary_btn:disabled {
    color: rgba(51, 65, 85, 0.35);
    border-color: rgba(15, 23, 42, 0.09);
}

/* ── 危险按钮 ────────────────────────────────── */
QPushButton#danger_btn {
    background: #ef4444;
    color: #ffffff;
    border: none;
    border-radius: 10px;
    padding: 9px 20px;
    font-size: 13px;
    font-weight: 700;
    min-width: 88px;
}
QPushButton#danger_btn:hover { background: #dc2626; }
QPushButton#danger_btn:disabled { background: rgba(239, 68, 68, 0.38); }

/* ── 成功按钮 ────────────────────────────────── */
QPushButton#success_btn {
    background: #059669;
    color: #ffffff;
    border: none;
    border-radius: 10px;
    padding: 9px 20px;
    font-size: 13px;
    font-weight: 700;
    min-width: 88px;
}
QPushButton#success_btn:hover { background: #047857; }
QPushButton#success_btn:disabled { background: rgba(5, 150, 105, 0.38); }

/* ── 退出按钮 ────────────────────────────────── */
QPushButton#logout_btn {
    background: rgba(239, 68, 68, 0.08);
    color: #b91c1c;
    border: 1px solid rgba(239, 68, 68, 0.22);
    border-radius: 8px;
    padding: 6px 14px;
    font-size: 13px;
    font-weight: 600;
}
QPushButton#logout_btn:hover { background: rgba(239, 68, 68, 0.16); }

/* ── 输入框 ──────────────────────────────────── */
QLineEdit {
    background: #ffffff;
    border: 1px solid rgba(15, 23, 42, 0.12);
    border-radius: 10px;
    padding: 7px 12px;
    font-size: 13px;
    color: #0f172a;
    selection-background-color: rgba(13, 148, 136, 0.28);
}

QLineEdit:focus {
    border: 2px solid rgba(13, 148, 136, 0.55);
    padding: 6px 11px;
    background: #ffffff;
}

QLineEdit:read-only {
    background: rgba(15, 23, 42, 0.035);
    color: rgba(15, 23, 42, 0.72);
    border-color: rgba(15, 23, 42, 0.09);
}

/* ── 下拉框 ──────────────────────────────────── */
QComboBox {
    background: #ffffff;
    border: 1px solid rgba(15, 23, 42, 0.12);
    border-radius: 10px;
    padding: 6px 12px;
    font-size: 13px;
    color: #0f172a;
    min-width: 100px;
}
QComboBox:focus { border: 1px solid rgba(13, 148, 136, 0.55); }
QComboBox::drop-down { border: none; width: 22px; }
QComboBox QAbstractItemView {
    background: #ffffff;
    border: 1px solid rgba(15, 23, 42, 0.10);
    border-radius: 8px;
    color: #0f172a;
    selection-background-color: rgba(13, 148, 136, 0.14);
    selection-color: #0f172a;
    outline: none;
}

/* ── 数字框 ──────────────────────────────────── */
QSpinBox, QDoubleSpinBox {
    background: #ffffff;
    border: 1px solid rgba(15, 23, 42, 0.12);
    border-radius: 8px;
    padding: 5px 8px;
    font-size: 13px;
    color: #0f172a;
}
QSpinBox:focus, QDoubleSpinBox:focus {
    border: 1px solid rgba(13, 148, 136, 0.55);
}

/* ── 表格 ────────────────────────────────────── */
QTableWidget {
    background: #ffffff;
    border: 1px solid rgba(15, 23, 42, 0.08);
    border-radius: 10px;
    gridline-color: rgba(15, 23, 42, 0.07);
    color: #0f172a;
    font-size: 12px;
    selection-background-color: rgba(13, 148, 136, 0.12);
    selection-color: #0f172a;
}
QTableWidget::item { padding: 5px 8px; }
QTableWidget::item:alternate { background: rgba(15, 23, 42, 0.02); }

QHeaderView::section {
    background: rgba(248, 250, 252, 1);
    color: rgba(15, 23, 42, 0.78);
    font-size: 12px;
    font-weight: 700;
    padding: 8px 6px;
    border: none;
    border-right: 1px solid rgba(15, 23, 42, 0.06);
    border-bottom: 1px solid rgba(15, 23, 42, 0.06);
}

/* ── 进度条 ──────────────────────────────────── */
QProgressBar {
    background: rgba(15, 23, 42, 0.06);
    border: none;
    border-radius: 5px;
    height: 8px;
    text-align: center;
    font-size: 9px;
    color: transparent;
}

QProgressBar::chunk {
    background: qlineargradient(
        spread:pad, x1:0, y1:0, x2:1, y2:0,
        stop:0 #5eead4,
        stop:1 #0d9488
    );
    border-radius: 5px;
}

/* ── 滚动条 ──────────────────────────────────── */
QScrollBar:vertical {
    background: transparent;
    width: 9px;
    border-radius: 4px;
    margin: 4px 0 4px 0;
}

QScrollBar::handle:vertical {
    background: rgba(15, 23, 42, 0.16);
    border-radius: 4px;
    min-height: 28px;
    margin: 2px;
}

QScrollBar::handle:vertical:hover { background: rgba(15, 23, 42, 0.26); }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }

QScrollBar:horizontal {
    background: transparent;
    height: 9px;
    border-radius: 4px;
    margin: 0 4px 0 4px;
}

QScrollBar::handle:horizontal {
    background: rgba(15, 23, 42, 0.16);
    border-radius: 4px;
    min-width: 28px;
    margin: 2px;
}

QScrollBar::handle:horizontal:hover { background: rgba(15, 23, 42, 0.26); }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }

/* ── 标签页 ──────────────────────────────────── */
QTabWidget::pane {
    background: #ffffff;
    border: 1px solid rgba(15, 23, 42, 0.10);
    border-radius: 10px;
    border-top-left-radius: 0px;
    margin-top: -1px;
}

QTabBar::tab {
    background: rgba(15, 23, 42, 0.04);
    color: rgba(15, 23, 42, 0.58);
    border: 1px solid rgba(15, 23, 42, 0.08);
    padding: 8px 18px;
    border-top-left-radius: 10px;
    border-top-right-radius: 10px;
    margin-right: 3px;
    font-size: 13px;
    font-weight: 600;
}

QTabBar::tab:selected {
    background: #ffffff;
    color: #0f172a;
    font-weight: 700;
    border-bottom-color: #ffffff;
    border-bottom: 1px solid #ffffff;
}

QTabBar::tab:hover:!selected {
    background: rgba(15, 23, 42, 0.05);
    color: #0f172a;
}

/* ── 分割条 ──────────────────────────────────── */
QSplitter::handle:horizontal {
    background: rgba(15, 23, 42, 0.07);
    width: 5px;
    border-radius: 2px;
    margin: 0 2px;
}

QSplitter::handle:vertical {
    background: rgba(15, 23, 42, 0.07);
    height: 5px;
    border-radius: 2px;
    margin: 2px 0;
}

/* ── 文本编辑 ────────────────────────────────── */
QTextEdit {
    background: #ffffff;
    border: 1px solid rgba(15, 23, 42, 0.10);
    border-radius: 10px;
    padding: 10px;
    font-size: 12px;
    color: #0f172a;
    selection-background-color: rgba(13, 148, 136, 0.22);
}

/* ── 状态标签 ────────────────────────────────── */
QLabel#status_bar {
    background: rgba(255, 255, 255, 0.92);
    border: 1px solid rgba(15, 23, 42, 0.08);
    border-radius: 8px;
    padding: 6px 14px;
    font-size: 12px;
    color: rgba(15, 23, 42, 0.60);
}

/* ── 小节标题 / 占位提示 ─────────────────────── */
QLabel#section_title {
    font-size: 13px;
    font-weight: 700;
    color: rgba(15, 23, 42, 0.72);
    background: transparent;
}

QLabel#image_placeholder {
    background: rgba(248, 250, 252, 0.95);
    border: 2px dashed rgba(148, 163, 184, 0.55);
    border-radius: 14px;
    color: rgba(15, 23, 42, 0.45);
    font-size: 14px;
    min-height: 300px;
}

QLabel#media_placeholder {
    background: rgba(248, 250, 252, 0.95);
    border: 2px dashed rgba(148, 163, 184, 0.55);
    border-radius: 14px;
    color: rgba(15, 23, 42, 0.45);
    font-size: 14px;
}

QLabel#inline_label {
    color: rgba(15, 23, 42, 0.62);
    font-size: 13px;
    font-weight: 600;
    background: transparent;
}

QLabel#hint_text {
    color: rgba(15, 23, 42, 0.44);
    font-size: 11px;
    background: transparent;
}
"""

LOGIN_STYLE = """
QWidget#login_bg { background: transparent; }

QFrame#login_card {
    background: rgba(255,255,255,0.97);
    border: 1px solid rgba(15, 23, 42, 0.06);
    border-radius: 18px;
}

QLabel#login_card_title {
    font-size: 18px;
    font-weight: 800;
    color: #0f172a;
    letter-spacing: 0.12em;
    background: transparent;
}

QPushButton#login_tab_btn {
    background: rgba(15, 23, 42, 0.04);
    color: rgba(15, 23, 42, 0.60);
    border: 1px solid rgba(15, 23, 42, 0.10);
    border-radius: 10px;
    padding: 9px 28px;
    font-size: 13px;
    font-weight: 700;
}

QPushButton#login_tab_btn:checked {
    background: rgba(15, 23, 42, 0.06);
    color: #0f172a;
    border: 1px solid rgba(15, 23, 42, 0.14);
    border-bottom: 2px solid #0d9488;
}

QLineEdit#login_input {
    background: #ffffff;
    border: 1px solid rgba(15, 23, 42, 0.13);
    border-radius: 12px;
    padding: 12px 16px;
    font-size: 14px;
    color: #0f172a;
    min-height: 44px;
    selection-background-color: rgba(13, 148, 136, 0.25);
}

QLineEdit#login_input:focus {
    border: 2px solid rgba(13, 148, 136, 0.45);
    padding: 11px 15px;
}

QPushButton#login_submit_btn {
    background: qlineargradient(
        spread:pad, x1:0, y1:0, x2:1, y2:0,
        stop:0 #14b8a6,
        stop:1 #0f766e
    );
    color: #ffffff;
    border: none;
    border-radius: 12px;
    font-size: 14px;
    font-weight: 800;
    min-height: 48px;
}

QPushButton#login_submit_btn:hover {
    background: qlineargradient(
        spread:pad, x1:0, y1:0, x2:1, y2:0,
        stop:0 #2dd4bf,
        stop:1 #14b8a6
    );
}

QLabel#login_error_msg   { color: #dc2626; font-size: 12px; background: transparent; }
QLabel#login_success_msg { color: #15803d; font-size: 12px; background: transparent; }
"""
