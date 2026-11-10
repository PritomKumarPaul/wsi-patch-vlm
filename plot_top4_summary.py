"""Plot recorded top-K retrieval and Qwen yes/no results without inference."""

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--topk-summary', type=Path, required=True)
    parser.add_argument('--qwen-report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    top = json.loads(args.topk_summary.read_text())
    qwen = json.loads(args.qwen_report.read_text())
    tumor = [s for s in top['slides'] if s['known_class'] == 'tumor']
    summary = top['summary']
    counts = Counter((s['patch_set_ground_truth'], s['qwen']['parsed_answer'])
                     for s in qwen['slides'])
    n = summary['positive_slides']
    k_hits = [summary['positive_slides_with_top4_hit'], summary['positive_slides_with_top8_hit']]
    coverage = [100 * np.median([s[f'top{k}_mask_area_fraction_approx'] for s in tumor])
                for k in (4, 8)]

    plt.rcParams.update({'font.size': 12, 'axes.titlesize': 14, 'axes.labelsize': 11})
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0),
                             gridspec_kw={'width_ratios': [1, 1, 1.28]})
    fig.patch.set_facecolor('white')
    colors = ['#3274a1', '#66a38c']
    xs = np.arange(2)
    axes[0].bar(xs, k_hits, color=colors, width=.58)
    axes[0].set_xticks(xs, ['Top 4', 'Top 8'])
    axes[0].set_ylim(0, n * 1.12)
    axes[0].set_ylabel('Tumor slides with ≥1 mask hit')
    axes[0].set_title('Selector reaches tumor')
    for x, value in zip(xs, k_hits):
        axes[0].text(x, value - .5, f'{value}/{n}', ha='center', va='top',
                     color='white', weight='bold', fontsize=15)

    axes[1].bar(xs, coverage, color=colors, width=.58)
    axes[1].set_xticks(xs, ['Top 4', 'Top 8'])
    axes[1].set_ylim(0, max(coverage) * 1.33)
    axes[1].set_ylabel('Median tumor-mask area covered (%)')
    axes[1].set_title('Coverage remains limited')
    for x, value in zip(xs, coverage):
        axes[1].text(x, value + .3, f'{value:.1f}%', ha='center', va='bottom',
                     weight='bold', fontsize=13)

    matrix = np.asarray([[counts['YES', 'YES'], counts['YES', 'NO']],
                         [counts['NO', 'YES'], counts['NO', 'NO']]])
    axes[2].imshow(np.zeros((2, 2)), cmap='gray', vmin=0, vmax=1)
    cell_colors = [['#cfe7dd', '#f4d6d1'], ['#f4d6d1', '#cfe7dd']]
    for i in range(2):
        for j in range(2):
            axes[2].add_patch(plt.Rectangle((j-.5, i-.5), 1, 1,
                                             facecolor=cell_colors[i][j],
                                             edgecolor='white', linewidth=4))
            axes[2].text(j, i, str(matrix[i, j]), ha='center', va='center',
                         fontsize=26, weight='bold', color='#203247')
    axes[2].set_xticks([0, 1], ['YES', 'NO'])
    axes[2].set_yticks([0, 1], ['Tumor patch present', 'No tumor patch'])
    axes[2].set_xlabel('Qwen answer')
    axes[2].set_title('Qwen on top-4 sets')
    axes[2].tick_params(length=0)
    for ax in axes[:2]:
        ax.grid(axis='y', color='#e2e8ee', linewidth=.8)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
    for spine in axes[2].spines.values():
        spine.set_visible(False)
    fig.suptitle('Local WSI pipeline check · CAMELYON16 size-selected subset',
                 fontsize=17, weight='bold', y=1.01)
    fig.text(.5, -.035,
             'Mask hit uses native level-0 labels; area coverage is approximate from a mask pyramid. '
             'Exploratory training slides; no clinical accuracy claim.',
             ha='center', va='top', fontsize=10, color='#526477')
    fig.tight_layout(w_pad=3)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=220, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('Wrote', args.output)


if __name__ == '__main__':
    main()
