# 共享 UI 组件工厂（卡片、统计卡片、页面标题）
from PyQt6.QtWidgets import QFrame, QWidget, QVBoxLayout, QHBoxLayout, QLabel
from PyQt6.QtCore import Qt


def make_card(title: str = '') -> tuple:
    """
    创建带标题的卡片容器。
    返回 (card_frame, content_layout) —— 向 content_layout 中添加子控件。
    """
    card = QFrame()
    card.setObjectName('card')
    outer = QVBoxLayout(card)
    outer.setContentsMargins(0, 0, 0, 0)
    outer.setSpacing(0)

    if title:
        title_lbl = QLabel(title)
        title_lbl.setObjectName('card_title')
        outer.addWidget(title_lbl)

    content = QVBoxLayout()
    content.setContentsMargins(12, 10, 12, 12)
    content.setSpacing(8)
    outer.addLayout(content)
    return card, content


def make_stat_card(value: str, label: str, color: str) -> tuple:
    """
    创建统计展示卡片（大数字 + 说明标签）。
    返回 (card_frame, value_label) —— 通过 value_label.setText() 更新数值。
    """
    card = QFrame()
    card.setObjectName('card')
    lay = QVBoxLayout(card)
    lay.setContentsMargins(10, 10, 10, 10)
    lay.setSpacing(4)
    lay.setAlignment(Qt.AlignmentFlag.AlignCenter)

    val_lbl = QLabel(value)
    val_lbl.setObjectName('stat_value')
    val_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
    val_lbl.setStyleSheet(f'color: {color};')
    lbl_lbl = QLabel(label)
    lbl_lbl.setObjectName('stat_label')
    lbl_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)

    lay.addWidget(val_lbl)
    lay.addWidget(lbl_lbl)
    return card, val_lbl


def make_page_header(title: str, subtitle: str) -> QFrame:
    """创建页面顶部标题区（固定高度 58px）。"""
    header = QFrame()
    header.setObjectName('page_header')
    header.setFixedHeight(58)
    header.setFrameShape(QFrame.Shape.NoFrame)

    lay = QVBoxLayout(header)
    lay.setContentsMargins(20, 8, 20, 6)
    lay.setSpacing(2)

    t = QLabel(title)
    t.setObjectName('page_title')
    s = QLabel(subtitle)
    s.setObjectName('page_subtitle')

    lay.addWidget(t)
    lay.addWidget(s)
    return header
