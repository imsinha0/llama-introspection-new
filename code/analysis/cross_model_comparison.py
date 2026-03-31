#!/usr/bin/env python3
"""
Cross-Model Comparison: Load localization and strength comparison results
from all three models and generate comparison figures.
"""

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict
import argparse

MODEL_KEYS = ["llama", "gemma", "qwen"]
MODEL_LABELS = {
    "llama": "Llama-3.1-8B",
    "gemma": "Gemma-2-9B",
    "qwen": "Qwen2.5-7B",
}
MODEL_COLORS = {
    "llama": "#1f77b4",
    "gemma": "#ff7f0e",
    "qwen": "#2ca02c",
}


def load_localization_csv(model_key, results_dir="new_results", num_sentences=10):
    """Load localization CSV results for a model."""
    csv_path = Path(results_dir) / model_key / f"output_localization_{num_sentences}sent.csv"
    if not csv_path.exists():
        print(f"  Warning: {csv_path} not found")
        return None
    return pd.read_csv(csv_path)


def load_strength_results(model_key, results_dir="plots"):
    """Load strength comparison .pt results for a model."""
    pt_path = Path(results_dir) / model_key / "strength_comparison_all_concepts_best.pt"
    if not pt_path.exists():
        # Try alternative naming
        for f in (Path(results_dir) / model_key).glob("strength_comparison_*.pt"):
            pt_path = f
            break
    if not pt_path.exists():
        print(f"  Warning: No strength comparison results found for {model_key}")
        return None
    return torch.load(pt_path, weights_only=False)


def plot_localization_comparison(results_dir="new_results", output_dir="plots/cross_model", num_sentences=10):
    """Plot localization accuracy across models on one figure."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(1, 1, figsize=(14, 8))

    for model_key in MODEL_KEYS:
        df = load_localization_csv(model_key, results_dir, num_sentences)
        if df is None:
            continue

        # Average accuracy per layer across all concepts, vec_types, coeffs
        layer_acc = df.groupby("layer")["accuracy"].mean()
        layers = sorted(layer_acc.index)
        accs = [layer_acc[l] * 100 for l in layers]

        ax.plot(layers, accs, marker='o', color=MODEL_COLORS[model_key],
                label=MODEL_LABELS[model_key], linewidth=2, markersize=6)

    chance = 100.0 / num_sentences
    ax.axhline(y=chance, color='red', linestyle='--', linewidth=2, alpha=0.7,
               label=f'Chance ({chance:.0f}%)')

    ax.set_xlabel('Layer', fontsize=12)
    ax.set_ylabel('Accuracy (%)', fontsize=12)
    ax.set_title(f'Localization Accuracy Across Models ({num_sentences} Sentences)', fontsize=14)
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 100)

    fig.tight_layout()
    figure_path = output_path / f'cross_model_localization_{num_sentences}sent.png'
    fig.savefig(figure_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {figure_path}")


def plot_localization_by_coeff(results_dir="new_results", output_dir="plots/cross_model", num_sentences=10):
    """Plot localization per-coefficient comparison across models (subplots per coeff)."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load all data
    all_data = {}
    all_coeffs = set()
    for model_key in MODEL_KEYS:
        df = load_localization_csv(model_key, results_dir, num_sentences)
        if df is not None:
            all_data[model_key] = df
            all_coeffs.update(df["coeff"].unique())

    if not all_data:
        print("No localization data found for any model.")
        return

    coeffs = sorted(all_coeffs)
    n_coeffs = len(coeffs)
    fig, axes = plt.subplots(1, min(n_coeffs, 4), figsize=(5*min(n_coeffs, 4), 6), sharey=True)
    if n_coeffs == 1:
        axes = [axes]

    for idx, coeff in enumerate(coeffs[:4]):
        ax = axes[idx]
        for model_key, df in all_data.items():
            subset = df[df["coeff"] == coeff]
            if subset.empty:
                continue
            layer_acc = subset.groupby("layer")["accuracy"].mean()
            layers = sorted(layer_acc.index)
            accs = [layer_acc[l] * 100 for l in layers]
            ax.plot(layers, accs, marker='o', color=MODEL_COLORS[model_key],
                    label=MODEL_LABELS[model_key], linewidth=2, markersize=5)

        chance = 100.0 / num_sentences
        ax.axhline(y=chance, color='red', linestyle='--', linewidth=1.5, alpha=0.5)
        ax.set_title(f'Coeff = {coeff}', fontsize=11)
        ax.set_xlabel('Layer', fontsize=10)
        if idx == 0:
            ax.set_ylabel('Accuracy (%)', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 100)
        ax.legend(fontsize=8, loc='best')

    fig.suptitle(f'Localization by Injection Strength ({num_sentences} Sentences)', fontsize=13)
    fig.tight_layout()
    figure_path = output_path / f'cross_model_localization_by_coeff_{num_sentences}sent.png'
    fig.savefig(figure_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {figure_path}")


def plot_strength_comparison(results_dir="plots", output_dir="plots/cross_model"):
    """Plot strength comparison accuracy across models."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(1, 1, figsize=(14, 8))

    for model_key in MODEL_KEYS:
        data = load_strength_results(model_key, results_dir)
        if data is None:
            continue

        avg_adj_acc = data.get('avg_adj_acc', {})
        layers = sorted(set(k[0] for k in avg_adj_acc.keys()))
        if not layers:
            continue

        # Average across all strength pairs
        layer_means = {}
        for layer in layers:
            vals = [v['mean'] for k, v in avg_adj_acc.items() if k[0] == layer]
            if vals:
                layer_means[layer] = np.mean(vals) * 100

        if layer_means:
            sorted_layers = sorted(layer_means.keys())
            ax.plot(sorted_layers, [layer_means[l] for l in sorted_layers],
                    marker='o', color=MODEL_COLORS[model_key],
                    label=MODEL_LABELS[model_key], linewidth=2, markersize=6)

    ax.axhline(y=50, color='red', linestyle='--', linewidth=2, alpha=0.7, label='Chance (50%)')
    ax.set_xlabel('Layer', fontsize=12)
    ax.set_ylabel('Adjusted Accuracy (%)', fontsize=12)
    ax.set_title('Strength Comparison Accuracy Across Models', fontsize=14)
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 100)

    fig.tight_layout()
    figure_path = output_path / 'cross_model_strength_comparison.png'
    fig.savefig(figure_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {figure_path}")


def main():
    parser = argparse.ArgumentParser(description="Cross-model comparison plots")
    parser.add_argument('--results_dir', type=str, default='new_results',
                       help='Directory with per-model result CSVs')
    parser.add_argument('--strength_dir', type=str, default='plots',
                       help='Directory with per-model strength .pt results')
    parser.add_argument('--output_dir', type=str, default='plots/cross_model',
                       help='Output directory for comparison figures')
    parser.add_argument('--num_sentences', type=int, default=10,
                       help='Number of sentences for localization (5 or 10)')
    args = parser.parse_args()

    print("Generating cross-model comparison figures...")
    print(f"  Results dir: {args.results_dir}")
    print(f"  Output dir: {args.output_dir}")

    plot_localization_comparison(args.results_dir, args.output_dir, args.num_sentences)
    plot_localization_by_coeff(args.results_dir, args.output_dir, args.num_sentences)
    plot_strength_comparison(args.strength_dir, args.output_dir)

    print("\nDone!")


if __name__ == "__main__":
    main()
