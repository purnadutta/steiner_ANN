"""
Plot Steiner point experiment results.

Reads ParlayANN CSV output files and generates:
  1. Recall vs. Avg Distance Computations (K-Means variants)
  2. Recall vs. Avg Distance Computations (Midpoint variants)
  3. Combined comparison plot

ParlayANN CSV format (from check_nn_recall.h write_to_csv):
  Row 1: GRAPH, Parameters, Size, Build time, Avg degree, Max degree
  Row 2: <values>
  Row 3: blank
  Row 4: Num queries, Target recall, Actual recall, QPS, Average Cmps, Tail Cmps, Average Visited, Tail Visited, k, Q
  Row 5+: data rows
"""

import argparse
import csv
import os
import sys
import numpy as np

# matplotlib config before import
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def parse_parlayann_csv(filepath: str) -> list:
    """Parse a ParlayANN results CSV file.

    Returns list of dicts with keys:
        recall, avg_cmps, tail_cmps, avg_visited, tail_visited, qps, k, Q
    """
    results = []
    with open(filepath, 'r') as f:
        reader = csv.reader(f)
        rows = list(reader)

    # Find the data header row (starts with "Num queries")
    data_start = None
    for i, row in enumerate(rows):
        if len(row) > 0 and row[0].strip() == 'Num queries':
            data_start = i + 1
            break

    if data_start is None:
        print(f"  WARNING: Could not find data header in {filepath}")
        return results

    for row in rows[data_start:]:
        if len(row) < 10 or row[0].strip() == '':
            continue
        try:
            results.append({
                'num_queries': int(row[0]),
                'target_recall': float(row[1]),
                'recall': float(row[2]),
                'qps': float(row[3]),
                'avg_cmps': float(row[4]),
                'tail_cmps': float(row[5]),
                'avg_visited': float(row[6]),
                'tail_visited': float(row[7]),
                'k': int(row[8]),
                'Q': int(row[9]),
            })
        except (ValueError, IndexError):
            continue

    return results


def load_all_results(results_dir: str) -> dict:
    """Load all experiment results from the results directory.

    Returns dict mapping config_name -> list of result dicts
    """
    all_results = {}
    for fname in sorted(os.listdir(results_dir)):
        if fname.startswith('results_') and fname.endswith('.csv'):
            config = fname.replace('results_', '').replace('.csv', '')
            filepath = os.path.join(results_dir, fname)
            data = parse_parlayann_csv(filepath)
            if data:
                all_results[config] = data
                print(f"  Loaded {config}: {len(data)} data points")
            else:
                print(f"  WARNING: No data found in {filepath}")
    return all_results


# Style configuration
STYLES = {
    'baseline': {'color': '#333333', 'marker': 's', 'linewidth': 2.5, 'label': 'Baseline (no Steiner)'},
    'km-5':     {'color': '#2196F3', 'marker': 'o', 'linewidth': 1.5, 'label': 'K-Means 5%'},
    'km-10':    {'color': '#1976D2', 'marker': 'D', 'linewidth': 1.5, 'label': 'K-Means 10%'},
    'km-20':    {'color': '#0D47A1', 'marker': '^', 'linewidth': 1.5, 'label': 'K-Means 20%'},
    'km-50':    {'color': '#01579B', 'marker': 'v', 'linewidth': 1.5, 'label': 'K-Means 50%'},
    'mp-5':     {'color': '#FF9800', 'marker': 'o', 'linewidth': 1.5, 'label': 'Midpoint 5%'},
    'mp-10':    {'color': '#F57C00', 'marker': 'D', 'linewidth': 1.5, 'label': 'Midpoint 10%'},
    'mp-20':    {'color': '#E65100', 'marker': '^', 'linewidth': 1.5, 'label': 'Midpoint 20%'},
    'mp-50':    {'color': '#BF360C', 'marker': 'v', 'linewidth': 1.5, 'label': 'Midpoint 50%'},
}


def plot_recall_vs_cmps(all_results: dict, output_dir: str):
    """Generate the main recall vs distance computations plots."""

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # --- Plot 1: K-Means Steiner Points ---
    ax = axes[0]
    km_configs = ['baseline', 'km-5', 'km-10', 'km-20', 'km-50']
    for config in km_configs:
        if config not in all_results:
            continue
        data = all_results[config]
        recalls = [d['recall'] for d in data]
        cmps = [d['avg_cmps'] for d in data]

        # Sort by recall for clean line
        sorted_idx = np.argsort(recalls)
        recalls = [recalls[i] for i in sorted_idx]
        cmps = [cmps[i] for i in sorted_idx]

        style = STYLES.get(config, {'color': 'gray', 'marker': 'x', 'linewidth': 1, 'label': config})
        ax.plot(recalls, cmps, marker=style['marker'], color=style['color'],
                linewidth=style['linewidth'], label=style['label'],
                markersize=4, alpha=0.8)

    ax.set_xlabel('Recall@10', fontsize=12)
    ax.set_ylabel('Avg Distance Computations', fontsize=12)
    ax.set_title('K-Means Centroids as Steiner Points', fontsize=13)
    ax.legend(fontsize=9, loc='upper left')
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1.02])

    # --- Plot 2: Midpoint Steiner Points ---
    ax = axes[1]
    mp_configs = ['baseline', 'mp-5', 'mp-10', 'mp-20', 'mp-50']
    for config in mp_configs:
        if config not in all_results:
            continue
        data = all_results[config]
        recalls = [d['recall'] for d in data]
        cmps = [d['avg_cmps'] for d in data]

        sorted_idx = np.argsort(recalls)
        recalls = [recalls[i] for i in sorted_idx]
        cmps = [cmps[i] for i in sorted_idx]

        style = STYLES.get(config, {'color': 'gray', 'marker': 'x', 'linewidth': 1, 'label': config})
        ax.plot(recalls, cmps, marker=style['marker'], color=style['color'],
                linewidth=style['linewidth'], label=style['label'],
                markersize=4, alpha=0.8)

    ax.set_xlabel('Recall@10', fontsize=12)
    ax.set_ylabel('Avg Distance Computations', fontsize=12)
    ax.set_title('Random Midpoints as Steiner Points', fontsize=13)
    ax.legend(fontsize=9, loc='upper left')
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1.02])

    plt.tight_layout()
    out_path = os.path.join(output_dir, 'recall_vs_dist_cmps.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"\nSaved: {out_path}")
    plt.close()


def plot_combined_comparison(all_results: dict, output_dir: str):
    """Plot all configs on a single chart for direct comparison."""

    fig, ax = plt.subplots(figsize=(10, 7))

    for config in ['baseline', 'km-5', 'km-10', 'km-20', 'km-50',
                    'mp-5', 'mp-10', 'mp-20', 'mp-50']:
        if config not in all_results:
            continue
        data = all_results[config]
        recalls = [d['recall'] for d in data]
        cmps = [d['avg_cmps'] for d in data]

        sorted_idx = np.argsort(recalls)
        recalls = [recalls[i] for i in sorted_idx]
        cmps = [cmps[i] for i in sorted_idx]

        style = STYLES.get(config, {'color': 'gray', 'marker': 'x', 'linewidth': 1, 'label': config})
        ax.plot(recalls, cmps, marker=style['marker'], color=style['color'],
                linewidth=style['linewidth'], label=style['label'],
                markersize=4, alpha=0.8)

    ax.set_xlabel('Recall@10', fontsize=13)
    ax.set_ylabel('Avg Distance Computations', fontsize=13)
    ax.set_title('DiskANN + Steiner Points: Distance Computations vs Recall', fontsize=14)
    ax.legend(fontsize=9, loc='upper left', ncol=2)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 1.02])

    out_path = os.path.join(output_dir, 'combined_comparison.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {out_path}")
    plt.close()


def plot_improvement_at_fixed_recall(all_results: dict, output_dir: str):
    """Bar chart: % improvement in distance computations at ~90% recall."""

    target_recall = 0.9
    baseline_cmps = None

    if 'baseline' in all_results:
        # Find the data point closest to target recall
        data = all_results['baseline']
        best = min(data, key=lambda d: abs(d['recall'] - target_recall))
        baseline_cmps = best['avg_cmps']
        print(f"\nBaseline at recall={best['recall']:.3f}: avg_cmps={baseline_cmps:.0f}")

    if baseline_cmps is None or baseline_cmps == 0:
        print("Cannot compute improvement: no baseline data")
        return

    configs = []
    improvements = []
    colors = []

    for config in ['km-5', 'km-10', 'km-20', 'km-50', 'mp-5', 'mp-10', 'mp-20', 'mp-50']:
        if config not in all_results:
            continue
        data = all_results[config]
        best = min(data, key=lambda d: abs(d['recall'] - target_recall))
        pct = (baseline_cmps - best['avg_cmps']) / baseline_cmps * 100
        configs.append(STYLES[config]['label'])
        improvements.append(pct)
        colors.append(STYLES[config]['color'])
        print(f"  {config}: recall={best['recall']:.3f}, cmps={best['avg_cmps']:.0f}, "
              f"improvement={pct:+.1f}%")

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(range(len(configs)), improvements, color=colors, alpha=0.8)
    ax.set_xticks(range(len(configs)))
    ax.set_xticklabels(configs, rotation=30, ha='right', fontsize=10)
    ax.set_ylabel('% Fewer Distance Computations vs Baseline', fontsize=12)
    ax.set_title(f'Improvement at ~{target_recall*100:.0f}% Recall', fontsize=13)
    ax.axhline(y=0, color='black', linewidth=0.5)
    ax.grid(True, alpha=0.3, axis='y')

    # Add value labels
    for bar, val in zip(bars, improvements):
        ypos = bar.get_height() + (1 if val >= 0 else -3)
        ax.text(bar.get_x() + bar.get_width()/2, ypos,
                f'{val:+.1f}%', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    out_path = os.path.join(output_dir, 'improvement_at_90_recall.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {out_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description='Plot Steiner point experiment results')
    parser.add_argument('--results_dir', type=str, required=True,
                        help='Directory containing results_*.csv files')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='Output directory for plots (default: results_dir)')
    args = parser.parse_args()

    output_dir = args.output_dir or args.results_dir
    os.makedirs(output_dir, exist_ok=True)

    print("Loading results...")
    all_results = load_all_results(args.results_dir)

    if not all_results:
        print("ERROR: No results found!")
        sys.exit(1)

    print(f"\nLoaded {len(all_results)} configs:")
    for name, data in all_results.items():
        print(f"  {name}: {len(data)} points, "
              f"recall range [{min(d['recall'] for d in data):.3f}, "
              f"{max(d['recall'] for d in data):.3f}]")

    print("\nGenerating plots...")
    plot_recall_vs_cmps(all_results, output_dir)
    plot_combined_comparison(all_results, output_dir)
    plot_improvement_at_fixed_recall(all_results, output_dir)
    print("\nDone!")


if __name__ == '__main__':
    main()
