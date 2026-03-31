#!/usr/bin/env python3
"""Generate strength comparison plots from saved llama results."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / 'code' / 'utils'))
sys.path.insert(0, str(Path(__file__).resolve().parent / 'code' / 'experiments'))
import torch
from collections import defaultdict
from strength_comparison import plot_results

data = torch.load('plots/llama/strength_comparison_all_concepts_best.pt', weights_only=False)

# Merge per-concept results into flat dicts
merged_results = defaultdict(lambda: {'correct_order': [], 'reversed_order': []})
merged_baselines = defaultdict(list)
for concept in data['all_results']:
    for key, val in data['all_results'][concept].items():
        merged_results[key]['correct_order'].extend(val.get('correct_order', []))
        merged_results[key]['reversed_order'].extend(val.get('reversed_order', []))
    for layer, vals in data['all_baselines'][concept].items():
        merged_baselines[layer].extend(vals)

save_path = 'plots/llama/strength_comparison_avg_best.png'
plot_results(dict(merged_results), dict(merged_baselines), data['layers'], data['strength_pairs'], save_path)
print("Done!")
