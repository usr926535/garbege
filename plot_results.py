# 训练结果可视化脚本：读取 results.csv，为每个指标单独生成一张折线图
import argparse
import csv
import os
from typing import Optional, Tuple

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# ── 字体配置（兼容中文）────────────────────────────────────────────
matplotlib.rcParams['axes.unicode_minus'] = False
for font in ['SimHei', 'Microsoft YaHei', 'PingFang SC', 'WenQuanYi Micro Hei']:
    if any(f.name == font for f in fm.fontManager.ttflist):
        matplotlib.rcParams['font.sans-serif'] = [font]
        break

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ── 指标定义：(csv列名, 图表标题, y轴标签, 颜色) ─────────────────────
METRICS = [
    ('train/box_loss',      '训练 Box Loss',          'Loss',      '#E74C3C'),
    ('train/cls_loss',      '训练 Classification Loss','Loss',      '#E67E22'),
    ('train/dfl_loss',      '训练 DFL Loss',           'Loss',      '#F39C12'),
    ('val/box_loss',        '验证 Box Loss',            'Loss',      '#2980B9'),
    ('val/cls_loss',        '验证 Classification Loss', 'Loss',      '#8E44AD'),
    ('val/dfl_loss',        '验证 DFL Loss',            'Loss',      '#16A085'),
    ('metrics/precision(B)','Precision',               'Precision', '#27AE60'),
    ('metrics/recall(B)',   'Recall',                  'Recall',    '#2ECC71'),
    ('metrics/mAP50(B)',    'mAP@0.5',                 'mAP',       '#3498DB'),
    ('metrics/mAP50-95(B)', 'mAP@0.5:0.95',            'mAP',       '#1ABC9C'),
    ('lr/pg0',              '学习率 (Learning Rate)',   'LR',        '#95A5A6'),
]


def find_latest_results_csv(root: str) -> Optional[str]:
    """在 runs/detect/<name>/results.csv 中选最近修改的一份（与 metrics_page 一致）。"""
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


def load_csv(path: str) -> dict:
    """读取 CSV，返回 {列名: [值列表]} 的字典（值为 float）"""
    data: dict = {}
    with open(path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            for key, val in row.items():
                key = key.strip()
                data.setdefault(key, []).append(float(val.strip()))
    return data


def plot_metric(epochs, values, col, title, ylabel, color, out_dir):
    """为单个指标生成并保存折线图"""
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epochs, values, color=color, linewidth=2, alpha=0.9)
    ax.fill_between(epochs, values, alpha=0.12, color=color)

    ax.set_title(title, fontsize=15, fontweight='bold', pad=12)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # 标注最优值（损失取最小，其余取最大）
    is_loss = 'loss' in col.lower() or 'lr' in col.lower()
    best_idx = values.index(min(values)) if is_loss else values.index(max(values))
    best_val = values[best_idx]
    best_ep  = epochs[best_idx]
    label    = f'最小: {best_val:.4f} (epoch {best_ep})' if is_loss else f'最大: {best_val:.4f} (epoch {best_ep})'
    ax.annotate(
        label,
        xy=(best_ep, best_val),
        xytext=(best_ep + max(epochs) * 0.04, best_val),
        fontsize=9,
        color=color,
        arrowprops=dict(arrowstyle='->', color=color, lw=1.2),
    )

    plt.tight_layout()
    safe_name = col.replace('/', '_').replace('(', '').replace(')', '')
    save_path = os.path.join(out_dir, f'{safe_name}.png')
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  已保存: {save_path}')


def main():
    parser = argparse.ArgumentParser(description='从 results.csv 生成各指标折线图')
    parser.add_argument(
        '--csv',
        type=str,
        default=None,
        help='指定 results.csv 路径；默认取 runs/detect 下最近修改的一份',
    )
    parser.add_argument(
        '--out',
        type=str,
        default=None,
        help='图表输出目录；默认同级 charts/（与 csv 所在 run 目录并列）',
    )
    args = parser.parse_args()

    csv_path = args.csv
    if not csv_path:
        csv_path = find_latest_results_csv(SCRIPT_DIR)
        if not csv_path:
            fallback = os.path.join(SCRIPT_DIR, 'runs', 'detect', 'train', 'results.csv')
            if os.path.isfile(fallback):
                csv_path = fallback
    if not csv_path or not os.path.isfile(csv_path):
        raise SystemExit(
            '找不到 results.csv。请先训练，或使用: python plot_results.py --csv runs/detect/<run名>/results.csv'
        )

    run_dir = os.path.dirname(os.path.abspath(csv_path))
    out_dir = args.out or os.path.join(run_dir, 'charts')
    os.makedirs(out_dir, exist_ok=True)

    print(f'读取数据: {csv_path}')
    data = load_csv(csv_path)
    epochs = [int(e) for e in data['epoch']]

    print(f'生成图表 -> {out_dir}')
    for col, title, ylabel, color in METRICS:
        if col not in data:
            print(f'  [跳过] 列不存在: {col}')
            continue
        plot_metric(epochs, data[col], col, title, ylabel, color, out_dir)

    print(f'\n完成！目录: {out_dir}')


if __name__ == '__main__':
    main()
