#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Generate publication-style significance plots from statistical results text.

Input: e.g. ghl_bd_vs_sabd_spark_statistical_analysis_results.txt
Output: ghl_bd_vs_sabd_significance_plot.png / .svg

Figure design:
- X-axis: metrics (RR@1, RR@5, RR@10, RR@20, MAP)
- Grouped bars: SABD vs GHL_BD means (95% CI error bars)
- Top annotations: p-value and Cohen's d
- Theme: clean palette, grid, Y-axis 0–1
"""

import re
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from math import sqrt


def parse_stat_text(path: Path):
    text = path.read_text(encoding='utf-8')

    metrics = ["RR@1", "RR@5", "RR@10", "RR@20", "MAP"]
    data = {}

    for m in metrics:
        # GHL_BD: 0.3136 ± 0.0229
        ghl_bd_match = re.search(rf"{re.escape(m)}:\s*\n\s*GHL_BD:\s*([0-9.]+)\s*[±\+\-]\s*([0-9.]+)", text)
        sabd_match = re.search(rf"{re.escape(m)}:\s*\n.*?SABD:\s*([0-9.]+)\s*[±\+\-]\s*([0-9.]+)", text, flags=re.S)
        diff_match = re.search(rf"{re.escape(m)}:[\s\S]*?Difference:\s*([0-9.]+)", text)
        t_match = re.search(rf"{re.escape(m)}:[\s\S]*?t-statistic:\s*([-+]?[0-9.]+)", text)
        p_match = re.search(rf"{re.escape(m)}:[\s\S]*?p-value:\s*([0-9.]+)", text)
        d_match = re.search(rf"{re.escape(m)}:[\s\S]*?Cohen's d:\s*([-+]?[0-9.]+)", text)

        if not (ghl_bd_match and sabd_match):
            continue

        data[m] = {
            'ghl_bd_mean': float(ghl_bd_match.group(1)),
            'ghl_bd_std': float(ghl_bd_match.group(2)),
            'sabd_mean': float(sabd_match.group(1)),
            'sabd_std': float(sabd_match.group(2)),
            'diff': float(diff_match.group(1)) if diff_match else None,
            't': float(t_match.group(1)) if t_match else None,
            'p': float(p_match.group(1)) if p_match else None,
            'd': float(d_match.group(1)) if d_match else None,
        }

    return data


def format_p(p):
    if p is None:
        return "p = NA"
    if p < 1e-4:
        return "p < 1e-4"
    return f"p = {p:.4f}"


def _t_critical_975(df: int) -> float:
    """Two-sided 95% CI critical t value t_(0.975, df).

    Prefer scipy; otherwise table lookup / interpolation;
    for df >= 30 use 1.96.
    """
    try:
        from scipy import stats  # type: ignore
        return float(stats.t.ppf(0.975, df))
    except Exception:
        lookup = {
            1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
            7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179,
            13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101,
            19: 2.093, 20: 2.086, 25: 2.060, 30: 2.042
        }
        if df in lookup:
            return lookup[df]
        if df < 30:
            low_keys = [k for k in lookup.keys() if k < df]
            high_keys = [k for k in lookup.keys() if k > df]
            low = max(low_keys) if low_keys else 1
            high = min(high_keys) if high_keys else 30
            t_low, t_high = lookup[low], lookup[high]
            return t_low + (t_high - t_low) * ((df - low) / (high - low))
        return 1.96


def plot_significance(data: dict, out_dir: Path, n: int = 5):
    sns.set_theme(style='whitegrid', palette='Set2')
    metrics = [k for k in ["RR@1", "RR@5", "RR@10", "RR@20", "MAP"] if k in data]
    x = np.arange(len(metrics))
    width = 0.35

    ghl_bd_means = [data[m]['ghl_bd_mean'] for m in metrics]
    ghl_bd_stds = [data[m]['ghl_bd_std'] for m in metrics]
    sabd_means = [data[m]['sabd_mean'] for m in metrics]
    sabd_stds = [data[m]['sabd_std'] for m in metrics]

    # Error bars: 95% CI
    df = max(n - 1, 1)
    tcrit = _t_critical_975(df)
    ghl_bd_ci = [tcrit * s / sqrt(n) for s in ghl_bd_stds]
    sabd_ci = [tcrit * s / sqrt(n) for s in sabd_stds]

    fig, ax = plt.subplots(figsize=(12, 7))

    b1 = ax.bar(x - width/2, sabd_means, width, yerr=sabd_ci, capsize=4, label='SABD', color='#9ecae1')
    b2 = ax.bar(x + width/2, ghl_bd_means, width, yerr=ghl_bd_ci, capsize=4, label='GHL_BD', color='#fb6a4a')

    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1)
    ax.set_ylabel('Performance Score')
    ax.set_title('GHL_BD vs SABD: Statistical Significance (t-test) and 95% CI; Effect Size (Cohen\'s d)', fontsize=14)
    ax.legend(loc='upper left')

    # Annotate p and d above each group
    for i, m in enumerate(metrics):
        meta = data[m]
        ymax = max(sabd_means[i] + sabd_stds[i], ghl_bd_means[i] + ghl_bd_stds[i])
        y = min(0.98, ymax + 0.05)
        txt = f"{format_p(meta['p'])}, d={meta['d']:.2f}"
        ax.text(i, y, txt, ha='center', va='bottom', fontsize=10)

    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()

    out_dir.mkdir(exist_ok=True)
    fig.savefig(out_dir / 'ghl_bd_vs_sabd_significance_plot.png', dpi=300, bbox_inches='tight')
    fig.savefig(out_dir / 'ghl_bd_vs_sabd_significance_plot.svg', bbox_inches='tight')
    plt.close(fig)


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Build significance plot from statistical results text (95% CI error bars)')
    parser.add_argument('--input', type=str, default='ghl_bd_vs_sabd_spark_statistical_analysis_results.txt', help='Path to statistical results text')
    parser.add_argument('--out-dir', type=str, default='.', help='Output directory')
    parser.add_argument('--n', type=int, default=5, help='Runs per group for 95% CI (default 5)')
    args = parser.parse_args()

    input_path = Path(args.input)
    out_dir = Path(args.out_dir)

    data = parse_stat_text(input_path)
    if not data:
        print('Could not parse metric data from the text file.')
        return 1

    plot_significance(data, out_dir, n=args.n)
    print(f'Figure saved: {out_dir / "ghl_bd_vs_sabd_significance_plot.png"} and .svg')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

