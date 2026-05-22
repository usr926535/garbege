# 检测历史页 —— 查看、筛选、导出检测记录
import json
import csv
from typing import List, Dict

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QLineEdit, QComboBox, QSplitter, QTableWidget, QTableWidgetItem,
    QHeaderView, QAbstractItemView, QTextEdit, QFileDialog, QMessageBox
)
from PyQt6.QtCore import Qt, pyqtSlot

from utils.db import get_records, delete_all_records
from ui.widgets import make_card, make_page_header


class HistoryPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._records: List[Dict] = []
        self._build_ui()
        self.refresh_data()

    # ── UI 构建 ─────────────────────────────────────────────────
    def _build_ui(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 6, 12, 8)
        lay.setSpacing(8)
        lay.addWidget(make_page_header('检 测 历 史', '查看所有检测记录，支持筛选与搜索'))

        # 工具栏
        tb_card, tb_lay = make_card()
        tb_card.setMaximumHeight(62)
        tb_h = QHBoxLayout()
        tb_h.setSpacing(8)

        lbl_type = QLabel('类型:')
        lbl_type.setStyleSheet(
            'color:#134e4a; font-family:KaiTi; font-size:13px; background:transparent;'
        )
        self.combo_type = QComboBox()
        self.combo_type.addItems(['全部', '图片', '视频', '摄像头'])
        self.combo_type.setFixedWidth(100)

        self.inp_search = QLineEdit()
        self.inp_search.setPlaceholderText('输入文件名或类别关键词')
        self.inp_search.setFixedWidth(220)

        self.btn_refresh = QPushButton('🔄 刷  新')
        self.btn_export  = QPushButton('📊 导出 CSV')
        self.btn_clear   = QPushButton('🗑 清空历史')
        self.btn_refresh.setObjectName('secondary_btn')
        self.btn_export.setObjectName('secondary_btn')
        self.btn_clear.setObjectName('danger_btn')

        for w in [lbl_type, self.combo_type, self.inp_search,
                  self.btn_refresh, self.btn_export, self.btn_clear]:
            tb_h.addWidget(w)
        tb_h.addStretch()
        tb_lay.addLayout(tb_h)
        lay.addWidget(tb_card)

        # 主体分割
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # 左：历史表格
        left_card, left_lay = make_card('检  测  历  史  记  录')
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(
            ['ID', '检测时间', '类型', '文件/来源', '模型', '目标总数', '类别分布']
        )
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        left_lay.addWidget(self.table)

        # 右：详情
        right_card, right_lay = make_card('记  录  详  情')
        self.detail_text = QTextEdit()
        self.detail_text.setReadOnly(True)
        self.detail_text.setPlaceholderText('点击左侧记录查看详细信息...')
        right_lay.addWidget(self.detail_text)

        splitter.addWidget(left_card)
        splitter.addWidget(right_card)
        splitter.setSizes([700, 340])
        lay.addWidget(splitter, 1)

        self.status_bar = QLabel('共加载 0 条检测记录')
        self.status_bar.setObjectName('status_bar')
        self.status_bar.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.status_bar)

        self.btn_refresh.clicked.connect(self.refresh_data)
        self.btn_export.clicked.connect(self._export_csv)
        self.btn_clear.clicked.connect(self._clear_history)
        self.combo_type.currentTextChanged.connect(self._apply_filter)
        self.inp_search.textChanged.connect(self._apply_filter)
        self.table.currentCellChanged.connect(
            lambda row, _col, _pr, _pc: self._show_detail(row)
        )

    # ── 数据操作 ─────────────────────────────────────────────────
    @pyqtSlot()
    def refresh_data(self):
        self._apply_filter()

    def _apply_filter(self):
        detect_type  = self.combo_type.currentText()
        keyword      = self.inp_search.text()
        self._records = get_records(detect_type, keyword)
        self._fill_table(self._records)
        self.status_bar.setText(f'共加载 {len(self._records)} 条检测记录')

    def _fill_table(self, records: List[Dict]):
        self.table.setRowCount(len(records))
        for row, r in enumerate(records):
            try:
                dist     = json.loads(r.get('category_dist', '{}'))
                dist_str = '  '.join(
                    f'{k}:{v}' for k, v in list(dist.items())[:6]
                )
            except Exception:
                dist_str = r.get('category_dist', '')
            vals = [
                str(r['id']), r['detect_time'], r['detect_type'],
                r.get('source', ''), r.get('model', ''),
                str(r.get('total_count', 0)), dist_str,
            ]
            for col, val in enumerate(vals):
                item = QTableWidgetItem(val)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(row, col, item)

    def _show_detail(self, row: int):
        if row < 0 or row >= len(self._records):
            return
        r = self._records[row]
        try:
            dist = json.loads(r.get('category_dist', '{}'))
        except Exception:
            dist = {}
        lines = [
            f'记录 ID：{r["id"]}',
            f'检测时间：{r["detect_time"]}',
            f'检测类型：{r["detect_type"]}',
            f'文件/来源：{r.get("source", "")}',
            f'使用模型：{r.get("model", "")}',
            f'目标总数：{r.get("total_count", 0)}',
            '',
            '═══ 类别分布 ═══',
        ]
        for name, cnt in sorted(dist.items(), key=lambda x: -x[1]):
            lines.append(f'  {name}：{cnt} 个')
        self.detail_text.setPlainText('\n'.join(lines))

    def _export_csv(self):
        if not self._records:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, '导出历史 CSV', '', 'CSV 文件 (*.csv)'
        )
        if not path:
            return
        fields = ['id', 'detect_time', 'detect_type',
                  'source', 'model', 'total_count', 'category_dist']
        with open(path, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(self._records)
        self.status_bar.setText(f'已导出 {len(self._records)} 条记录')

    def _clear_history(self):
        reply = QMessageBox.question(
            self, '确认清空',
            '确定要清空所有检测历史吗？此操作不可撤销。',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        if reply == QMessageBox.StandardButton.Yes:
            delete_all_records()
            self.refresh_data()
