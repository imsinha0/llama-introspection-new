#!/usr/bin/env python3
"""Generate strength comparison plots from a saved .pt file.

Usage: python plot_strength_comparison_multi.py path/to/strength_comparison_all_concepts_best_<short>.pt [output_dir]
"""

import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def plot(pt_path: Path, out_dir: Path, label: str):
    data = torch.load(pt_path, weights_only=False)
    layers = data['layers']
    strength_pairs = data['strength_pairs']
    concepts = data['concepts']
    avg_raw_acc = data['avg_raw_acc']
    avg_adj_acc = data['avg_adj_acc']
    num_trials = data['num_trials']

    out_dir.mkdir(parents=True, exist_ok=True)

    # Plot 1: raw accuracy per pair across layers
    fig, ax = plt.subplots(figsize=(12, 7))
    colors = plt.cm.viridis(np.linspace(0, 1, len(strength_pairs)))
    markers = ['o', 's', '^', 'D', 'v', 'P', '*', 'X']
    for idx, pair in enumerate(strength_pairs):
        accs, errs = [], []
        for layer in layers:
            key = (layer, pair)
            if key in avg_raw_acc:
                accs.append(avg_raw_acc[key]['mean'])
                errs.append(avg_raw_acc[key]['std'] / np.sqrt(avg_raw_acc[key]['n']))
            else:
                accs.append(0.5)
                errs.append(0)
        ax.errorbar(layers, accs, yerr=errs, label=f"α=({pair[0]},{pair[1]})",
                    color=colors[idx], marker=markers[idx % len(markers)],
                    linewidth=2, markersize=8, capsize=4)
    ax.axhline(0.5, color='red', linestyle='--', linewidth=1.5, label='Chance (50%)')
    ax.set_xlabel("Injection layer", fontsize=13)
    ax.set_ylabel("Raw accuracy", fontsize=13)
    ax.set_title(f"Strength comparison ({label}) — averaged over {len(concepts)} concepts, "
                 f"{num_trials} trials each", fontsize=13)
    ax.set_ylim(0.3, 1.0)
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    raw_png = out_dir / f"strength_comparison_avg_best_{label}.png"
    plt.savefig(raw_png, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"saved {raw_png}")

    # Plot 2: adjusted accuracy per pair across layers
    fig, ax = plt.subplots(figsize=(12, 7))
    for idx, pair in enumerate(strength_pairs):
        accs, errs = [], []
        for layer in layers:
            key = (layer, pair)
            if key in avg_adj_acc:
                accs.append(avg_adj_acc[key]['mean'])
                errs.append(avg_adj_acc[key]['std'] / np.sqrt(avg_adj_acc[key]['n']))
            else:
                accs.append(0.5)
                errs.append(0)
        ax.errorbar(layers, accs, yerr=errs, label=f"α=({pair[0]},{pair[1]})",
                    color=colors[idx], marker=markers[idx % len(markers)],
                    linewidth=2, markersize=8, capsize=4)
    ax.axhline(0.5, color='red', linestyle='--', linewidth=1.5, label='Chance (50%)')
    ax.set_xlabel("Injection layer", fontsize=13)
    ax.set_ylabel("Adjusted accuracy", fontsize=13)
    ax.set_title(f"Strength comparison ({label}) — adjusted accuracy across {len(concepts)} concepts",
                 fontsize=13)
    ax.set_ylim(0.3, 1.0)
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    adj_png = out_dir / f"strength_comparison_avg_best_{label}_accuracy.png"
    plt.savefig(adj_png, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"saved {adj_png}")


def main():
    if len(sys.argv) < 2:
        print("usage: plot_strength_comparison_multi.py <pt_path> [out_dir] [label]")
        sys.exit(1)
    pt_path = Path(sys.argv[1])
    project_root = Path(__file__).resolve().parent.parent.parent
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else project_root / "figures"
    # Derive label from filename: strength_comparison_all_concepts_best_<label>.pt
    stem = pt_path.stem
    if 'best_' in stem:
        label = stem.split('best_', 1)[1]
    else:
        label = stem
    if len(sys.argv) > 3:
        label = sys.argv[3]
    plot(pt_path, out_dir, label)


if __name__ == "__main__":
    main()
