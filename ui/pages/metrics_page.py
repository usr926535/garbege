# 指标展示页 —— 训练曲线可视化 + 指标汇总
import ast
import csv
import json
import math
import os
from typing import Dict, List, Optional, Tuple

from PyQt6.QtCore import QFileSystemWatcher, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ui.widgets import make_card, make_page_header, make_stat_card

try:
    import matplotlib
    import matplotlib.font_manager as _fm
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
    from matplotlib.figure import Figure

    # 自动选择可用中文字体（Windows 优先 Microsoft YaHei，兼容 SimHei）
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

_ROOT = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
)
# 旧版固定路径（无其它 run 时作兜底）
_LEGACY_CSV = os.path.join(_ROOT, 'runs', 'detect', 'train', 'results.csv')
_DATA_YAML = os.path.join(_ROOT, 'datasets', 'garbage.yaml')
_CLASSIFY_RULE_PATH = os.path.join(_ROOT, 'datasets', 'classify_rule.json')
_CLASS_METRICS_FILENAME = 'class_metrics.csv'


def _find_latest_results_csv(root: str) -> Optional[str]:
    """在 runs/detect/<name>/results.csv 中选最近修改的一份（对齐 train_lite 的 thesis_lite_ghost 等）。"""
    det = os.path.join(root, 'runs', 'detect')
    if not os.path.isdir(det):
        return None
    best: Optional[Tuple[float, str]] = None
    for name in os.listdir(det):
        sub = os.path.join(det, name)
        if not os.path.isdir(sub):
            continue
        csvp = os.path.join(sub, 'results.csv')
        if not os.path.isfile(csvp):
            continue
        try:
            m = os.path.getmtime(csvp)
        except OSError:
            continue
        if best is None or m > best[0]:
            best = (m, csvp)
    return best[1] if best else None


def _resolve_results_csv_from_weights(weights_path: Optional[str]) -> Optional[str]:
    """若权重位于 Ultralytics 标准目录 ``runs/detect/<run>/weights/xxx.pt``，返回同 run 下 ``results.csv``。"""
    if not weights_path:
        return None
    try:
        p = os.path.normpath(os.path.abspath(weights_path))
    except OSError:
        return None
    if not os.path.isfile(p):
        return None
    parent = os.path.dirname(p)
    if os.path.basename(parent).lower() != 'weights':
        return None
    run_dir = os.path.dirname(parent)
    csvp = os.path.join(run_dir, 'results.csv')
    return csvp if os.path.isfile(csvp) else None


def _resolve_weights_from_results_csv(csv_path: Optional[str]) -> Optional[str]:
    """从 ``runs/detect/<run>/results.csv`` 反推同 run 下的 best.pt / last.pt。"""
    if not csv_path:
        return None
    run_dir = os.path.dirname(os.path.abspath(csv_path))
    for name in ('best.pt', 'last.pt'):
        weights_path = os.path.join(run_dir, 'weights', name)
        if os.path.isfile(weights_path):
            return weights_path
    return None


def _enumerate_detect_results_csv(root: str) -> List[Tuple[str, str]]:
    """列出 runs/detect/<run>/results.csv，返回 [(run_name, abs_csv_path), ...] 按名称排序。"""
    det = os.path.join(root, 'runs', 'detect')
    out: List[Tuple[str, str]] = []
    if not os.path.isdir(det):
        return out
    for name in sorted(os.listdir(det)):
        sub = os.path.join(det, name)
        if not os.path.isdir(sub):
            continue
        csvp = os.path.join(sub, 'results.csv')
        if os.path.isfile(csvp):
            out.append((name, os.path.abspath(csvp)))
    return out


def _class_metrics_csv_path(results_csv_path: Optional[str]) -> Optional[str]:
    if not results_csv_path:
        return None
    return os.path.join(os.path.dirname(os.path.abspath(results_csv_path)), _CLASS_METRICS_FILENAME)


def _normalize_names(names_obj) -> List[str]:
    """兼容 Ultralytics/PyYAML 返回的 list 或 {id: name}。"""
    if isinstance(names_obj, list):
        return [str(x) for x in names_obj]
    if isinstance(names_obj, dict):
        try:
            return [str(names_obj[k]) for k in sorted(names_obj, key=lambda x: int(x))]
        except (TypeError, ValueError):
            return [str(names_obj[k]) for k in sorted(names_obj)]
    return []


def _load_dataset_class_names(path: str = _DATA_YAML) -> List[str]:
    """读取数据集 yaml 中的 names；优先用 PyYAML，缺失时兜底解析当前列表格式。"""
    if not os.path.isfile(path):
        return []
    try:
        import yaml

        with open(path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f) or {}
        return _normalize_names(data.get('names'))
    except Exception:
        pass

    names: List[str] = []
    in_names = False
    with open(path, 'r', encoding='utf-8') as f:
        for raw in f:
            line = raw.rstrip()
            stripped = line.strip()
            if stripped.startswith('names:'):
                inline = stripped.split(':', 1)[1].strip()
                if inline:
                    try:
                        return _normalize_names(ast.literal_eval(inline))
                    except (SyntaxError, ValueError):
                        return []
                in_names = True
                continue
            if not in_names:
                continue
            if stripped.startswith('- '):
                names.append(stripped[2:].strip().strip('"\''))
            elif stripped and not raw.startswith((' ', '\t')):
                break
    return names


def _load_class_category_lookup() -> Dict[str, str]:
    try:
        with open(_CLASSIFY_RULE_PATH, 'r', encoding='utf-8') as f:
            rule = json.load(f)
    except Exception:
        return {}
    lookup: Dict[str, str] = {}
    for category, names in rule.items():
        if not isinstance(names, list):
            continue
        for name in names:
            lookup[str(name)] = str(category)
    return lookup


def _safe_float(value) -> float:
    try:
        val = float(value)
    except (TypeError, ValueError):
        return float('nan')
    return val if math.isfinite(val) else float('nan')


def _metric_list(values) -> List[float]:
    if values is None:
        return []
    try:
        return [_safe_float(v) for v in values.tolist()]
    except AttributeError:
        return [_safe_float(v) for v in values]


def _metric_text(value) -> str:
    val = _safe_float(value)
    return f'{val:.4f}' if math.isfinite(val) else '--'


def _load_class_metrics_csv(path: str) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    with open(path, newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            precision = _safe_float(row.get('precision'))
            recall = _safe_float(row.get('recall'))
            f1 = _safe_float(row.get('f1'))
            if not math.isfinite(f1) and math.isfinite(precision) and math.isfinite(recall):
                f1 = 2 * precision * recall / (precision + recall + 1e-9)
            rows.append({
                'class_id': int(float(row.get('class_id', len(rows)) or len(rows))),
                'class_name': row.get('class_name', ''),
                'category': row.get('category', ''),
                'precision': precision,
                'recall': recall,
                'map50': _safe_float(row.get('map50')),
                'map50_95': _safe_float(row.get('map50_95')),
                'f1': f1,
            })
    return rows


class _ClassMetricsWorker(QThread):
    metrics_ready = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(self, weights_path: str, data_yaml: str, out_csv: str):
        super().__init__()
        self.weights_path = weights_path
        self.data_yaml = data_yaml
        self.out_csv = out_csv

    def run(self):
        try:
            from ultralytics import YOLO

            model = YOLO(self.weights_path)
            metrics = model.val(
                data=self.data_yaml,
                split='val',
                save_json=False,
                plots=False,
                verbose=False,
            )

            names = _normalize_names(getattr(metrics, 'names', None))
            if not names:
                names = _normalize_names(getattr(model, 'names', None))
            if not names:
                names = _load_dataset_class_names(self.data_yaml)
            if not names:
                raise RuntimeError('无法读取数据集类别名称')

            category_lookup = _load_class_category_lookup()
            rows: List[Dict[str, object]] = []
            for class_id, class_name in enumerate(names):
                rows.append({
                    'class_id': class_id,
                    'class_name': class_name,
                    'category': category_lookup.get(class_name, '其他'),
                    'precision': float('nan'),
                    'recall': float('nan'),
                    'map50': float('nan'),
                    'map50_95': float('nan'),
                    'f1': float('nan'),
                })

            box = getattr(metrics, 'box', None)
            if box is None:
                raise RuntimeError('验证结果中缺少 box 指标')

            class_index = [int(x) for x in _metric_list(getattr(box, 'ap_class_index', []))]
            precisions = _metric_list(getattr(box, 'p', []))
            recalls = _metric_list(getattr(box, 'r', []))
            map50s = _metric_list(getattr(box, 'ap50', []))
            map5095s = _metric_list(getattr(box, 'ap', []))
            if not map5095s:
                all_ap = getattr(box, 'all_ap', None)
                try:
                    map5095s = _metric_list(all_ap.mean(1))
                except Exception:
                    map5095s = []

            if class_index and len(class_index) == len(map50s):
                targets = class_index
            else:
                targets = list(range(max(len(precisions), len(recalls), len(map50s), len(map5095s))))

            for metric_idx, class_id in enumerate(targets):
                if class_id < 0 or class_id >= len(rows):
                    continue
                precision = precisions[metric_idx] if metric_idx < len(precisions) else float('nan')
                recall = recalls[metric_idx] if metric_idx < len(recalls) else float('nan')
                f1 = (
                    2 * precision * recall / (precision + recall + 1e-9)
                    if math.isfinite(precision) and math.isfinite(recall)
                    else float('nan')
                )
                rows[class_id].update({
                    'precision': precision,
                    'recall': recall,
                    'map50': map50s[metric_idx] if metric_idx < len(map50s) else float('nan'),
                    'map50_95': map5095s[metric_idx] if metric_idx < len(map5095s) else float('nan'),
                    'f1': f1,
                })

            os.makedirs(os.path.dirname(self.out_csv), exist_ok=True)
            with open(self.out_csv, 'w', newline='', encoding='utf-8-sig') as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        'class_id', 'class_name', 'category',
                        'precision', 'recall', 'map50', 'map50_95', 'f1',
                    ],
                )
                writer.writeheader()
                for row in rows:
                    writer.writerow(row)

            self.metrics_ready.emit(self.out_csv)
        except Exception as exc:
            self.failed.emit(str(exc))


# Matplotlib：中性纸面底色（与白卡片一致）；墨绿仅作曲线 / 柱状强调色，避免出现「整张表绿了」观感
_BG          = '#f7f8fa'
_AX_BG       = '#ffffff'
_TXT         = '#334155'
_GRID        = '#e2e8f0'
_LEGEND_FACE = '#ffffff'

_ACCENT      = (0.051, 0.647, 0.584, 1.0)
_ACCENTM     = (0.059, 0.463, 0.431, 1.0)
_SPINE       = (0.82, 0.86, 0.90, 1.0)

# 曲线颜色（RGBA 元组，0-1 范围）
_COLORS = {
    'train_box':  (0.878, 0.361, 0.267, 0.9),
    'train_cls':  (0.902, 0.502, 0.133, 0.9),
    'train_dfl':  (0.945, 0.612, 0.071, 0.9),
    'val_box':    (0.157, 0.502, 0.733, 0.9),
    'val_cls':    (0.051, 0.647, 0.584, 0.9),
    'val_dfl':    (0.086, 0.627, 0.522, 0.9),
    'precision':  (0.153, 0.678, 0.376, 0.9),
    'recall':     (0.180, 0.800, 0.443, 0.9),
    'mAP50':      (0.063, 0.725, 0.659, 0.9),
    'mAP5095':    (0.020, 0.588, 0.553, 0.9),
}


def _load_csv(path: str) -> Dict[str, List[float]]:
    """读取 Ultralytics results.csv；utf-8-sig 去 BOM；非法数值记为 nan 以免绘图炸刻度。"""
    data: Dict[str, List[float]] = {}
    with open(path, newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            for k, v in row.items():
                if k is None:
                    continue
                kk = k.strip()
                if not kk:
                    continue
                raw = (v or '').strip()
                if raw == '':
                    continue
                try:
                    val = float(raw)
                except ValueError:
                    val = float('nan')
                if not math.isfinite(val):
                    val = float('nan')
                data.setdefault(kk, []).append(val)
    return data


def _series(data: Dict[str, List[float]], *keys: str) -> List[float]:
    """兼容不同 Ultralytics 版本的列名，返回第一个存在的序列。"""
    for k in keys:
        if k in data and data[k]:
            return data[k]
    return []


def _best_max(data: Dict[str, List[float]], *keys: str) -> float:
    s = _series(data, *keys)
    return max(s) if s else 0.0


class MetricsPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._data: Dict[str, List[float]] = {}
        self._csv_path: Optional[str] = None
        # 与「模型管理」中已加载权重对齐：.../weights/best.pt → 同 run 的 results.csv
        self._preferred_csv: Optional[str] = None
        self._preferred_weights_path: Optional[str] = None
        # 用户在界面手动指定的 results.csv（如 thesis_psatt，无权重也能看图）
        self._manual_override_csv: Optional[str] = None
        self._class_names = _load_dataset_class_names()
        self._class_category_lookup = _load_class_category_lookup()
        self._class_metrics_thread: Optional[_ClassMetricsWorker] = None
        self._watched_path: Optional[str] = None
        self._fsw = QFileSystemWatcher(self)
        self._fsw.fileChanged.connect(self._on_csv_file_changed)
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(500)
        self._debounce.timeout.connect(self._load_data)
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(5_000)  # 文件监视在部分系统上不可靠，保留短轮询
        self._poll_timer.timeout.connect(self._load_data)
        self._nav_active = False
        self._build_ui()

    def on_nav_shown(self):
        """主窗口切换到「指标展示」时调用（比子控件 showEvent 更可靠）。"""
        self._nav_active = True
        self._populate_source_combo()
        self._load_data()
        self._poll_timer.start()

    def on_nav_hidden(self):
        self._nav_active = False
        self._poll_timer.stop()
        self._debounce.stop()
        for p in list(self._fsw.files()):
            self._fsw.removePath(p)
        self._watched_path = None

    def _on_csv_file_changed(self, _path: str):
        self._debounce.start()

    # ── UI 构建 ─────────────────────────────────────────────────
    def _build_ui(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 6, 12, 8)
        lay.setSpacing(8)
        lay.addWidget(make_page_header('指 标 展 示', '训练结果可视化，展示各项评估指标曲线'))

        # 工具栏
        tb_card, tb_lay = make_card()
        tb_h = QHBoxLayout()
        lbl_src = QLabel('训练记录：')
        lbl_src.setStyleSheet(
            'font-family:Microsoft YaHei; font-size:12px; color:rgba(91,33,182,0.85);'
        )
        self._combo_source = QComboBox()
        self._combo_source.setMinimumWidth(220)
        self._combo_source.setToolTip(
            '选择 runs/detect/<目录>/results.csv；选「自动」则优先跟当前加载模型同目录，否则取最近修改'
        )
        self.csv_info = QLabel('数据源：自动检测 runs/detect/*/results.csv')
        self.csv_info.setStyleSheet(
            'font-family:SimSun; font-size:12px;'
            ' color:rgba(91,33,182,0.70); background:transparent;'
        )
        self.btn_reload = QPushButton('🔄 重新加载')
        self.btn_reload.setObjectName('secondary_btn')
        self.btn_follow_latest = QPushButton('用最新训练日志')
        self.btn_follow_latest.setObjectName('secondary_btn')
        self.btn_follow_latest.setToolTip(
            '取消与当前模型路径绑定，改为使用 runs/detect 下最近修改的 results.csv'
        )
        tb_h.addWidget(lbl_src)
        tb_h.addWidget(self._combo_source)
        tb_h.addWidget(self.csv_info)
        tb_h.addStretch()
        tb_h.addWidget(self.btn_follow_latest)
        tb_h.addWidget(self.btn_reload)
        tb_lay.addLayout(tb_h)
        self._health_hint = QLabel('')
        self._health_hint.setWordWrap(True)
        self._health_hint.setStyleSheet(
            'font-family:Microsoft YaHei; font-size:11px; color:#b45309; '
            'background: rgba(254, 243, 199, 0.65); padding:4px 8px; border-radius:6px;'
        )
        self._health_hint.hide()
        tb_lay.addWidget(self._health_hint)
        lay.addWidget(tb_card)

        # 标签页
        self.tabs = QTabWidget()

        # ── Tab1: 训练曲线 ──
        tab_curves = QWidget()
        tc = QVBoxLayout(tab_curves)
        tc.setContentsMargins(4, 4, 4, 4)
        if _MPL_OK:
            self._curves_fig    = Figure(figsize=(12, 8), facecolor=_BG)
            self._curves_canvas = FigureCanvas(self._curves_fig)
            tc.addWidget(self._curves_canvas)
        else:
            tc.addWidget(QLabel('需安装 matplotlib'))

        # ── Tab2: 指标汇总 ──
        tab_summary = QWidget()
        ts = QVBoxLayout(tab_summary)
        ts.setContentsMargins(8, 8, 8, 8)
        ts.setSpacing(10)

        stat_row = QHBoxLayout()
        stat_row.setSpacing(12)
        self._c_map50,   self._v_map50   = make_stat_card('--', 'mAP@0.5',      '#0d9488')
        self._c_map5095, self._v_map5095 = make_stat_card('--', 'mAP@0.5:0.95', '#14b8a6')
        self._c_prec,    self._v_prec    = make_stat_card('--', '最优 Precision','#22c55e')
        self._c_recall,  self._v_recall  = make_stat_card('--', '最优 Recall',   '#f59e0b')
        for c in [self._c_map50, self._c_map5095, self._c_prec, self._c_recall]:
            stat_row.addWidget(c)
        ts.addLayout(stat_row)

        bar_card, bar_lay = make_card('最终轮次各指标对比（Best Epoch）')
        if _MPL_OK:
            self._bar_fig    = Figure(figsize=(10, 4), facecolor=_BG)
            self._bar_canvas = FigureCanvas(self._bar_fig)
            bar_lay.addWidget(self._bar_canvas)
        ts.addWidget(bar_card, 1)

        # ── Tab3: 综合分析 ──
        tab_radar = QWidget()
        tr = QHBoxLayout(tab_radar)
        tr.setContentsMargins(8, 8, 8, 8)
        tr.setSpacing(10)

        # 左：雷达图卡片
        radar_card, radar_lay = make_card('综  合  性  能  雷  达  图')
        if _MPL_OK:
            self._radar_fig    = Figure(figsize=(5, 5), facecolor=_BG)
            self._radar_canvas = FigureCanvas(self._radar_fig)
            radar_lay.addWidget(self._radar_canvas)
        tr.addWidget(radar_card, 5)

        # 右：两个辅助图垂直排列
        right_col = QVBoxLayout()
        right_col.setSpacing(10)

        lr_card, lr_lay = make_card('学  习  率  衰  减  曲  线')
        if _MPL_OK:
            self._lr_fig    = Figure(figsize=(5, 3), facecolor=_BG)
            self._lr_canvas = FigureCanvas(self._lr_fig)
            lr_lay.addWidget(self._lr_canvas)
        right_col.addWidget(lr_card, 1)

        f1_card, f1_lay = make_card('F1  分  数  变  化  曲  线')
        if _MPL_OK:
            self._f1_fig    = Figure(figsize=(5, 3), facecolor=_BG)
            self._f1_canvas = FigureCanvas(self._f1_fig)
            f1_lay.addWidget(self._f1_canvas)
        right_col.addWidget(f1_card, 1)

        tr.addLayout(right_col, 5)

        # ── Tab4: 细类指标 ──
        tab_classes = QWidget()
        tcls = QVBoxLayout(tab_classes)
        tcls.setContentsMargins(8, 8, 8, 8)
        tcls.setSpacing(10)

        class_card, class_lay = make_card('44 个垃圾细类验证指标')
        class_top = QHBoxLayout()
        self._class_metrics_hint = QLabel(
            'results.csv 只包含整体指标；若本 run 已生成 class_metrics.csv，将自动读取。'
        )
        self._class_metrics_hint.setWordWrap(True)
        self._class_metrics_hint.setStyleSheet(
            'font-family:Microsoft YaHei; font-size:12px; color:#475569;'
        )
        self.btn_class_metrics = QPushButton('生成 / 刷新细类指标')
        self.btn_class_metrics.setObjectName('secondary_btn')
        self.btn_class_metrics.setToolTip('使用当前训练记录对应的 best.pt 在验证集上计算每个细类的指标')
        class_top.addWidget(self._class_metrics_hint, 1)
        class_top.addWidget(self.btn_class_metrics)
        class_lay.addLayout(class_top)

        self._class_metrics_table = QTableWidget(0, 8)
        self._class_metrics_table.setHorizontalHeaderLabels([
            'ID', '细类', '大类', 'Precision', 'Recall',
            'mAP@0.5', 'mAP@0.5:0.95', 'F1',
        ])
        self._class_metrics_table.verticalHeader().setVisible(False)
        self._class_metrics_table.setAlternatingRowColors(True)
        self._class_metrics_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._class_metrics_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        header = self._class_metrics_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(True)
        class_lay.addWidget(self._class_metrics_table, 1)
        tcls.addWidget(class_card, 1)

        self.tabs.addTab(tab_curves,  '📈 训练曲线')
        self.tabs.addTab(tab_summary, '📊 指标汇总')
        self.tabs.addTab(tab_classes, '📋 细类指标')
        self.tabs.addTab(tab_radar,   '🎯 综合分析')
        lay.addWidget(self.tabs, 1)

        self.btn_reload.clicked.connect(self._load_data)
        self.btn_follow_latest.clicked.connect(self._use_latest_csv_only)
        self.btn_class_metrics.clicked.connect(self._run_class_metrics_validation)
        self._combo_source.currentIndexChanged.connect(self._on_source_combo_changed)
        self._populate_source_combo()

    def _populate_source_combo(self) -> None:
        """扫描 runs/detect 下各次训练的 results.csv，填充下拉框。"""
        preserve = self._manual_override_csv
        self._combo_source.blockSignals(True)
        self._combo_source.clear()
        self._combo_source.addItem('自动（模型绑定 / 最新修改）', None)
        for run_name, csv_path in _enumerate_detect_results_csv(_ROOT):
            self._combo_source.addItem(run_name, csv_path)
        self._combo_source.blockSignals(False)
        # 尽量保留上次手动选的 run
        if preserve:
            for i in range(self._combo_source.count()):
                if self._combo_source.itemData(i) == preserve:
                    self._combo_source.setCurrentIndex(i)
                    return
        self._combo_source.setCurrentIndex(0)
        self._manual_override_csv = None

    def _on_source_combo_changed(self, _index: int) -> None:
        path = self._combo_source.currentData()
        if path is None:
            self._manual_override_csv = None
        else:
            self._manual_override_csv = str(path)
        if self._nav_active:
            self._load_data()

    def sync_results_csv_from_weights(self, weights_path: str) -> None:
        """模型加载成功后由主窗口调用：尽量绑定同一次训练的 results.csv。"""
        self._preferred_weights_path = weights_path if weights_path and os.path.isfile(weights_path) else None
        self._preferred_csv = _resolve_results_csv_from_weights(weights_path)
        if self._nav_active:
            self._load_data()

    def _use_latest_csv_only(self) -> None:
        self._preferred_csv = None
        self._preferred_weights_path = None
        self._manual_override_csv = None
        self._combo_source.blockSignals(True)
        self._combo_source.setCurrentIndex(0)
        self._combo_source.blockSignals(False)
        self._load_data()

    # ── 数据加载 ─────────────────────────────────────────────────
    def _ensure_csv_watch(self, path: Optional[str]) -> None:
        if not self._nav_active:
            return
        if path == self._watched_path:
            return
        for p in list(self._fsw.files()):
            self._fsw.removePath(p)
        self._watched_path = path
        if path and os.path.isfile(path):
            self._fsw.addPath(path)

    def _load_data(self):
        path: Optional[str] = None
        if self._manual_override_csv and os.path.isfile(self._manual_override_csv):
            path = self._manual_override_csv
        elif self._preferred_csv and os.path.isfile(self._preferred_csv):
            path = self._preferred_csv
        if not path:
            path = _find_latest_results_csv(_ROOT)
        if not path and os.path.isfile(_LEGACY_CSV):
            path = _LEGACY_CSV
        self._csv_path = path
        if self._nav_active:
            self._ensure_csv_watch(path)
        if not path or not os.path.isfile(path):
            tip = '⚠️ 找不到 results.csv（请先训练；若已加载模型但无同目录 results.csv，可点「用最新训练日志」）'
            self.csv_info.setText(tip)
            self._health_hint.hide()
            self._update_class_metrics_table()
            return
        try:
            self._data = _load_csv(path)
            self._plot_curves()
            self._update_summary()
            self._plot_radar()
            self._update_class_metrics_table()
            n = len(self._data.get('epoch', []))
            rel = os.path.relpath(path, _ROOT)
            if self._manual_override_csv and os.path.abspath(path) == os.path.abspath(
                self._manual_override_csv
            ):
                mode = '手动选择的训练记录'
            elif self._preferred_csv and os.path.abspath(path) == os.path.abspath(
                self._preferred_csv
            ):
                mode = '已绑定当前模型同次训练'
            else:
                mode = '最近修改的训练日志'
            self.csv_info.setText(
                f'✅ 已加载 {n} 轮  |  {rel}  |  {mode}；变更后自动刷新 / 可重载'
            )
            self._update_health_hint()
        except Exception as e:
            self.csv_info.setText(f'⚠️ 加载失败：{e}')
            self._health_hint.hide()

    def _empty_class_metric_rows(self) -> List[Dict[str, object]]:
        rows: List[Dict[str, object]] = []
        for class_id, class_name in enumerate(self._class_names):
            rows.append({
                'class_id': class_id,
                'class_name': class_name,
                'category': self._class_category_lookup.get(class_name, '其他'),
                'precision': float('nan'),
                'recall': float('nan'),
                'map50': float('nan'),
                'map50_95': float('nan'),
                'f1': float('nan'),
            })
        return rows

    def _set_class_metrics_rows(self, rows: List[Dict[str, object]]) -> None:
        self._class_metrics_table.setRowCount(len(rows))
        for row_idx, row in enumerate(rows):
            values = [
                str(row.get('class_id', '')),
                str(row.get('class_name', '')),
                str(row.get('category', '')),
                _metric_text(row.get('precision')),
                _metric_text(row.get('recall')),
                _metric_text(row.get('map50')),
                _metric_text(row.get('map50_95')),
                _metric_text(row.get('f1')),
            ]
            for col_idx, value in enumerate(values):
                item = QTableWidgetItem(value)
                if col_idx == 0:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                elif col_idx >= 3:
                    item.setTextAlignment(
                        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                    )
                else:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignVCenter)
                self._class_metrics_table.setItem(row_idx, col_idx, item)

    def _update_class_metrics_table(self) -> None:
        metrics_path = _class_metrics_csv_path(self._csv_path)
        if metrics_path and os.path.isfile(metrics_path):
            try:
                rows = _load_class_metrics_csv(metrics_path)
            except Exception as exc:
                self._set_class_metrics_rows(self._empty_class_metric_rows())
                self._class_metrics_hint.setText(f'⚠️ 细类指标读取失败：{exc}')
                return
            rel = os.path.relpath(metrics_path, _ROOT)
            self._set_class_metrics_rows(rows)
            self._class_metrics_hint.setText(
                f'✅ 已加载细类指标：{rel}；可点击按钮重新基于验证集计算。'
            )
            return

        self._set_class_metrics_rows(self._empty_class_metric_rows())
        if self._csv_path:
            self._class_metrics_hint.setText(
                '当前训练记录尚未生成细类指标。点击“生成 / 刷新细类指标”后，'
                f'会在同目录保存 {_CLASS_METRICS_FILENAME}。'
            )
        else:
            self._class_metrics_hint.setText('请先选择或生成训练记录，再查看细类指标。')

    def _resolve_class_metrics_weights(self) -> Optional[str]:
        from_selected_run = _resolve_weights_from_results_csv(self._csv_path)
        if from_selected_run:
            return from_selected_run
        if self._preferred_weights_path and os.path.isfile(self._preferred_weights_path):
            return self._preferred_weights_path
        return None

    def _run_class_metrics_validation(self) -> None:
        if self._class_metrics_thread and self._class_metrics_thread.isRunning():
            return
        if not os.path.isfile(_DATA_YAML):
            QMessageBox.warning(self, '无法生成细类指标', '找不到 datasets/garbage.yaml')
            return

        weights_path = self._resolve_class_metrics_weights()
        if not weights_path:
            QMessageBox.warning(
                self,
                '无法生成细类指标',
                '找不到当前训练记录对应的 best.pt / last.pt。请先在“模型管理”加载模型，'
                '或将权重放在 runs/detect/<训练记录>/weights/ 下。',
            )
            return

        metrics_path = _class_metrics_csv_path(self._csv_path)
        if not metrics_path:
            resolved_csv = _resolve_results_csv_from_weights(weights_path)
            if resolved_csv:
                metrics_path = _class_metrics_csv_path(resolved_csv)
        if not metrics_path:
            QMessageBox.warning(self, '无法生成细类指标', '找不到可写入细类指标的训练记录目录。')
            return

        self.btn_class_metrics.setEnabled(False)
        self.btn_class_metrics.setText('正在验证...')
        self._class_metrics_hint.setText('正在使用验证集计算 44 个细类指标，请稍候。')

        self._class_metrics_thread = _ClassMetricsWorker(weights_path, _DATA_YAML, metrics_path)
        self._class_metrics_thread.metrics_ready.connect(self._on_class_metrics_ready)
        self._class_metrics_thread.failed.connect(self._on_class_metrics_error)
        self._class_metrics_thread.start()

    def _on_class_metrics_ready(self, metrics_path: str) -> None:
        self.btn_class_metrics.setEnabled(True)
        self.btn_class_metrics.setText('生成 / 刷新细类指标')
        self._update_class_metrics_table()
        rel = os.path.relpath(metrics_path, _ROOT)
        self._class_metrics_hint.setText(f'✅ 细类指标已生成：{rel}')

    def _on_class_metrics_error(self, msg: str) -> None:
        self.btn_class_metrics.setEnabled(True)
        self.btn_class_metrics.setText('生成 / 刷新细类指标')
        self._class_metrics_hint.setText(f'⚠️ 细类指标生成失败：{msg}')
        QMessageBox.critical(self, '细类指标生成失败', msg)

    def _update_health_hint(self) -> None:
        """若 CSV 显示验证异常，提示用户（数值低往往来自训练本身，而非图表）。"""
        if not self._data:
            self._health_hint.hide()
            return
        vcls = _series(self._data, 'val/cls_loss')
        bad_cls = any(not math.isfinite(x) for x in vcls) if vcls else False
        m50 = _series(self._data, 'metrics/mAP50(B)', 'metrics/mAP50')
        all_zero_m = bool(m50) and all(abs(x) < 1e-12 for x in m50)
        tip = ''
        if bad_cls:
            tip = '检测到 val/cls_loss 存在非有限值，验证阶段可能异常，CSV 里 mAP 长期为 0 与此有关；请检查标签、类别数与验证集。'
        elif all_zero_m and len(m50) >= 5:
            tip = '当前 mAP 在多轮内均为 0：若训练仍在进行可再观察；若已结束请检查数据与模型结构是否匹配。'
        if tip:
            self._health_hint.setText(tip)
            self._health_hint.show()
        else:
            self._health_hint.hide()

    # ── 辅助：配置 Axes ──────────────────────────────────────────
    def _setup_ax(self, ax, title: str):
        ax.set_facecolor(_AX_BG)
        ax.set_title(title, color=_TXT, fontsize=10, fontweight='bold')
        ax.tick_params(colors=_TXT, labelsize=8)
        ax.grid(True, alpha=0.55, color=_GRID, linestyle='--')
        for sp in ax.spines.values():
            sp.set_color(_SPINE)

    # ── 训练曲线（2×2 子图）────────────────────────────────────
    def _first_key(self, *candidates: str) -> Optional[str]:
        for k in candidates:
            if k in self._data and self._data[k]:
                return k
        return None

    def _plot_curves(self):
        if not _MPL_OK or not self._data:
            return
        epochs = self._data.get('epoch', [])
        self._curves_fig.clear()

        subplots = [
            (('train/box_loss',), ('val/box_loss',),
             '训练 / 验证  Box Loss',        'train_box',  'val_box'),
            (('train/cls_loss',), ('val/cls_loss',),
             '训练 / 验证  Cls Loss',         'train_cls',  'val_cls'),
            (('metrics/mAP50(B)', 'metrics/mAP50'),
             ('metrics/mAP50-95(B)', 'metrics/mAP50-95'),
             'mAP@0.5  &  mAP@0.5:0.95',    'mAP50',      'mAP5095'),
            (('metrics/precision(B)', 'metrics/precision'),
             ('metrics/recall(B)', 'metrics/recall'),
             'Precision  &  Recall',          'precision',  'recall'),
        ]

        for i, (opts1, opts2, title, ck1, ck2) in enumerate(subplots):
            ax = self._curves_fig.add_subplot(2, 2, i + 1)
            self._setup_ax(ax, title)
            k1 = self._first_key(*opts1)
            if k1:
                ax.plot(epochs, self._data[k1],
                        color=_COLORS[ck1], linewidth=1.8,
                        label=k1.split('/')[-1].replace('(B)', ''))
            k2 = self._first_key(*opts2)
            if k2:
                ax.plot(epochs, self._data[k2],
                        color=_COLORS[ck2], linewidth=1.8,
                        linestyle='--',
                        label=k2.split('/')[-1].replace('(B)', ''))
            ax.legend(fontsize=8, facecolor=_LEGEND_FACE,
                      edgecolor='#e2e8f0', labelcolor=_TXT)
            ax.set_xlabel('Epoch', fontsize=8, color=_TXT)

        self._curves_fig.set_facecolor(_BG)
        self._curves_fig.tight_layout(pad=1.8)
        self._curves_canvas.draw()

    # ── 指标汇总 ─────────────────────────────────────────────────
    def _update_summary(self):
        if not self._data:
            return

        map50   = _best_max(self._data, 'metrics/mAP50(B)', 'metrics/mAP50')
        map5095 = _best_max(self._data, 'metrics/mAP50-95(B)', 'metrics/mAP50-95')
        prec    = _best_max(self._data, 'metrics/precision(B)', 'metrics/precision')
        recall  = _best_max(self._data, 'metrics/recall(B)', 'metrics/recall')

        self._v_map50.setText(f'{map50:.4f}')
        self._v_map5095.setText(f'{map5095:.4f}')
        self._v_prec.setText(f'{prec:.4f}')
        self._v_recall.setText(f'{recall:.4f}')

        if not _MPL_OK:
            return

        self._bar_fig.clear()
        ax = self._bar_fig.add_subplot(111)
        ax.set_facecolor(_AX_BG)
        self._bar_fig.set_facecolor(_BG)

        metrics = ['mAP@0.5', 'mAP@0.5:0.95', 'Precision', 'Recall']
        values  = [map50, map5095, prec, recall]
        colors  = [
            _ACCENT[:3] + (0.85,),
            (0.078, 0.722, 0.651, 0.85),
            (0.133, 0.769, 0.369, 0.85),
            (0.965, 0.616, 0.047, 0.85),
        ]
        bars = ax.bar(metrics, values, color=colors, width=0.5, edgecolor='none')
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.006,
                f'{val:.4f}',
                ha='center', va='bottom',
                fontsize=9, color=_TXT
            )
        ax.set_ylim(0, 1.08)
        ax.set_ylabel('指标值', color=_TXT, fontsize=9)
        ax.set_title('各指标最优值对比', color=_TXT, fontsize=10, fontweight='bold')
        ax.tick_params(colors=_TXT, labelsize=9)
        ax.grid(True, axis='y', alpha=0.55, color=_GRID, linestyle='--')
        for sp in ax.spines.values():
            sp.set_color(_SPINE)

        self._bar_fig.tight_layout()
        self._bar_canvas.draw()

    # ── 综合分析（雷达图 + LR + F1）───────────────────────────────
    def _plot_radar(self):
        if not _MPL_OK or not self._data:
            return

        import numpy as np

        def last_key(*keys: str) -> float:
            v = _series(self._data, *keys)
            return v[-1] if v else 0.0

        # ── 1. 雷达图 ────────────────────────────────────────────
        map50   = _best_max(self._data, 'metrics/mAP50(B)', 'metrics/mAP50')
        map5095 = _best_max(self._data, 'metrics/mAP50-95(B)', 'metrics/mAP50-95')
        prec    = _best_max(self._data, 'metrics/precision(B)', 'metrics/precision')
        recall  = _best_max(self._data, 'metrics/recall(B)', 'metrics/recall')
        f1_best = 2 * prec * recall / (prec + recall + 1e-9)
        # 损失收敛度：以最终验证损失反推（归一化到 0-1，值越低越好则取反）
        vbox_conv = max(0.0, 1.0 - last_key('val/box_loss') / 2.0)
        lvcls = last_key('val/cls_loss')
        vcls_conv = max(0.0, 1.0 - lvcls / 5.0) if math.isfinite(lvcls) else 0.0

        labels = ['mAP@0.5', 'mAP\n@0.5:0.95', 'Precision',
                  'Recall', 'F1', 'Box\n收敛度', 'Cls\n收敛度']
        values = [map50, map5095, prec, recall,
                  f1_best, vbox_conv, vcls_conv]
        N = len(labels)
        angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
        vals   = values + [values[0]]
        angs   = angles + [angles[0]]

        self._radar_fig.clear()
        ax = self._radar_fig.add_subplot(111, polar=True)
        self._radar_fig.set_facecolor(_BG)
        ax.set_facecolor(_AX_BG)

        # 网格与刻度
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_ylim(0, 1)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'],
                           color=_TXT, fontsize=7, alpha=0.7)
        ax.set_xticks(angles)
        ax.set_xticklabels(labels, color=_TXT, fontsize=9, fontweight='bold')
        ax.grid(color=_GRID, linestyle='--', linewidth=0.85, alpha=0.9)
        for spine in ax.spines.values():
            spine.set_color(_SPINE)

        # 雷达填充：极低饱和冷灰层 + 单色描边（主色仅存于轮廓线）
        fill_color  = (0.91, 0.93, 0.96, 0.65)
        line_color  = _ACCENT
        fill_color2 = (0.94, 0.96, 0.98, 0.45)

        ax.fill(angs, vals, color=fill_color)
        ax.fill(angs, [v * 0.6 for v in vals], color=fill_color2)
        ax.plot(angs, vals, color=line_color, linewidth=2.2)
        ax.scatter(angles, values,
                   color=_ACCENT,
                   s=50, zorder=5, edgecolors='white', linewidth=1.2)

        # 数值标注
        for angle, val, lbl in zip(angles, values, labels):
            offset = 0.10
            ax.text(angle, val + offset, f'{val:.3f}',
                    ha='center', va='center',
                    fontsize=8, color=_TXT, fontweight='bold')

        ax.set_title('综合性能雷达图', color=_TXT,
                     fontsize=11, fontweight='bold', pad=18)
        self._radar_fig.tight_layout()
        self._radar_canvas.draw()

        # ── 2. 学习率衰减曲线 ─────────────────────────────────────
        epochs = self._data.get('epoch', [])
        lr_data = self._data.get('lr/pg0', [])

        self._lr_fig.clear()
        ax2 = self._lr_fig.add_subplot(111)
        self._lr_fig.set_facecolor(_BG)
        ax2.set_facecolor(_AX_BG)

        if lr_data:
            ax2.plot(epochs, lr_data,
                     color=_ACCENT,
                     linewidth=2.0, label='lr/pg0')
            ax2.fill_between(epochs, lr_data,
                             color=(*_ACCENT[:3], 0.07))

        ax2.set_title('学习率衰减', color=_TXT, fontsize=10, fontweight='bold')
        ax2.set_xlabel('Epoch', color=_TXT, fontsize=8)
        ax2.set_ylabel('Learning Rate', color=_TXT, fontsize=8)
        ax2.tick_params(colors=_TXT, labelsize=8)
        ax2.grid(True, alpha=0.25, color=_GRID, linestyle='--')
        for sp in ax2.spines.values():
            sp.set_color(_SPINE)
        self._lr_fig.tight_layout()
        self._lr_canvas.draw()

        # ── 3. F1 分数曲线 ────────────────────────────────────────
        prec_vals   = _series(self._data, 'metrics/precision(B)', 'metrics/precision')
        recall_vals = _series(self._data, 'metrics/recall(B)', 'metrics/recall')
        f1_vals = [
            2 * p * r / (p + r + 1e-9)
            for p, r in zip(prec_vals, recall_vals)
        ]

        self._f1_fig.clear()
        ax3 = self._f1_fig.add_subplot(111)
        self._f1_fig.set_facecolor(_BG)
        ax3.set_facecolor(_AX_BG)

        if f1_vals:
            ax3.plot(epochs, prec_vals,
                     color=_COLORS['precision'], linewidth=1.6,
                     label='Precision', linestyle='--')
            ax3.plot(epochs, recall_vals,
                     color=_COLORS['recall'], linewidth=1.6,
                     label='Recall', linestyle=':')
            ax3.plot(epochs, f1_vals,
                     color=_ACCENTM,
                     linewidth=2.2, label='F1')
            ax3.fill_between(epochs, f1_vals,
                             color=(*_ACCENTM[:3], 0.06))

            # 标注最佳 F1
            best_f1_idx = f1_vals.index(max(f1_vals))
            ax3.annotate(
                f'Best F1={f1_vals[best_f1_idx]:.3f}',
                xy=(epochs[best_f1_idx], f1_vals[best_f1_idx]),
                xytext=(epochs[best_f1_idx] + len(epochs) * 0.05,
                        f1_vals[best_f1_idx] - 0.06),
                fontsize=8, color=_TXT,
                arrowprops=dict(arrowstyle='->', color=_TXT, lw=1.0),
            )

        ax3.set_title('P / R / F1 曲线', color=_TXT, fontsize=10, fontweight='bold')
        ax3.set_xlabel('Epoch', color=_TXT, fontsize=8)
        ax3.set_ylim(0, 1.05)
        ax3.tick_params(colors=_TXT, labelsize=8)
        ax3.grid(True, alpha=0.25, color=_GRID, linestyle='--')
        ax3.legend(fontsize=8, facecolor=_LEGEND_FACE,
                   edgecolor='#e2e8f0', labelcolor=_TXT, loc='lower right')
        for sp in ax3.spines.values():
            sp.set_color(_SPINE)
        self._f1_fig.tight_layout()
        self._f1_canvas.draw()
