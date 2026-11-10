"""Plot archived CONCH-Z score distributions and replay a no-GPT margin gate.

The replay uses already recorded GPT answers; it makes no API call and does
not claim independent diagnostic accuracy. Zero margin means the tumor prompt
is equally similar to the normal prompt, not a calibrated probability.
"""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
DEFAULT_CACHE = HERE / 'outputs/conchz_top4_features/manifest.json'
DEFAULT_GPT = HERE / 'outputs/gpt_top4_camelyon/report.json'
DEFAULT_REPORTS = [HERE / 'examples/top4_qwen_int8/topk_19_report.json',
                   HERE / 'examples/top4_qwen_int8/tumor105_report.json']


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def confusion(rows, key):
    return {
        'true_positive': sum(x['mask_truth'] == 'YES' and x[key] == 'YES' for x in rows),
        'false_negative': sum(x['mask_truth'] == 'YES' and x[key] == 'NO' for x in rows),
        'false_positive': sum(x['mask_truth'] == 'NO' and x[key] == 'YES' for x in rows),
        'true_negative': sum(x['mask_truth'] == 'NO' and x[key] == 'NO' for x in rows),
    }


def load(args):
    cache = json.loads(args.cache.read_text())
    feature_path = args.cache.parent / cache['feature_file']
    if sha256(feature_path) != cache['feature_sha256']:
        raise ValueError('Feature cache hash mismatch')
    with np.load(feature_path) as features:
        if tuple(features['embeddings'].shape) != tuple(cache['embedding_shape']):
            raise ValueError('Feature cache shape mismatch')
    groups = defaultdict(list)
    for row in cache['rows']:
        groups[row['slide']].append(row)
    if len(groups) != 20 or any(len(rows) != 4 for rows in groups.values()):
        raise ValueError('Expected four cached features on each of 20 slides')
    gpt = {x['slide']: x for x in json.loads(args.gpt_report.read_text())['slides']}
    if any('gpt' not in gpt[stem] for stem in groups):
        raise ValueError('GPT report must have a recorded answer for every slide')
    rankings = {}
    for path in args.reports:
        data = json.loads(path.read_text())
        for slide in data['slides']:
            rankings[slide['slide']] = slide
    if set(rankings) != set(groups):
        raise ValueError('Ranking reports and cache contain different slides')
    records = []
    for stem, patches in groups.items():
        score = max(float(p['cached_margin']) for p in patches)
        truth = 'YES' if any(p['tumor_hit'] for p in patches) else 'NO'
        if truth != gpt[stem]['patch_set_ground_truth']:
            raise ValueError(f'Mask truth mismatch: {stem}')
        records.append({'slide': stem, 'mask_truth': truth, 'top1_margin': score,
                        'top4_margins': [float(p['cached_margin']) for p in patches],
                        'local_zero_answer': 'YES' if score > 0 else 'NO',
                        'gpt_answer': gpt[stem]['gpt']['parsed_answer'],
                        'gpt_prompt': gpt[stem].get('question_sent')})
    return sorted(records, key=lambda r: r['slide']), rankings, cache


def gate_replay(records, threshold):
    output = []
    for record in records:
        call = record['top1_margin'] > threshold
        output.append({**record, 'call_gpt': call,
                       'gate_answer': record['gpt_answer'] if call else 'NO'})
    matrix = confusion(output, 'gate_answer')
    return {'threshold': threshold, 'calls': sum(x['call_gpt'] for x in output),
            'skipped': sum(not x['call_gpt'] for x in output),
            'skipped_tumor_slides': [x['slide'] for x in output if not x['call_gpt'] and x['mask_truth'] == 'YES'],
            'correct': matrix['true_positive'] + matrix['true_negative'],
            'confusion': matrix, 'slides': output}


def loo_midpoint(records):
    outcomes = []
    for held_out in records:
        train = [r for r in records if r is not held_out]
        max_normal = max(r['top1_margin'] for r in train if r['mask_truth'] == 'NO')
        min_tumor = min(r['top1_margin'] for r in train if r['mask_truth'] == 'YES')
        threshold = (max_normal + min_tumor) / 2
        answer = 'YES' if held_out['top1_margin'] > threshold else 'NO'
        outcomes.append({'slide': held_out['slide'], 'threshold': threshold,
                         'truth': held_out['mask_truth'], 'answer': answer,
                         'correct': answer == held_out['mask_truth']})
    return {'method': 'leave-one-slide-out midpoint of training max normal and min tumor',
            'correct': sum(x['correct'] for x in outcomes), 'slides': outcomes}


def plot(records, rankings, output):
    plt.rcParams.update({'font.size': 12, 'axes.titlesize': 15, 'axes.labelsize': 13})
    fig, axes = plt.subplots(1, 2, figsize=(16, 8.5), constrained_layout=True)
    colors = {'NO': '#3479a8', 'YES': '#c7514b'}
    ax = axes[0]
    for x, truth in enumerate(('NO', 'YES')):
        group = sorted((r for r in records if r['mask_truth'] == truth),
                       key=lambda r: r['top1_margin'])
        offsets = np.linspace(-0.17, 0.17, len(group))
        for offset, row in zip(offsets, group):
            ax.scatter(x + offset, row['top1_margin'], s=70,
                       color=colors[truth], edgecolors='white', linewidths=.8, zorder=3)
            if row['slide'] in ('normal_016', 'normal_150', 'tumor_081', 'tumor_087'):
                ax.annotate(row['slide'], (x + offset, row['top1_margin']),
                            xytext=(5, 7), textcoords='offset points', fontsize=10)
    ax.axhline(0, color='#222222', lw=1.3, ls='--', label='Zero margin')
    ax.set_xticks([0, 1], ['No tumor mask in top 4\n(10 slides)',
                           'Tumor mask in top 4\n(10 slides)'])
    ax.set_ylabel('Highest top-4 tumor − normal similarity')
    ax.set_title('Slide-level CONCH-Z margin')
    ax.grid(axis='y', alpha=.2)
    ax.legend(loc='upper left', frameon=False)

    ax = axes[1]
    ax.axvspan(.5, 4.5, color='#f7d9cf', alpha=.55, label='Top 4 sent to GPT')
    for truth in ('NO', 'YES'):
        curves = []
        for row in records:
            if row['mask_truth'] != truth:
                continue
            candidates = rankings[row['slide']]['all_candidates']
            curves.append([p['score_margin'] for p in sorted(
                candidates, key=lambda p: (-p['score_margin'], p['candidate_id']))])
        longest = max(map(len, curves))
        stack = np.full((len(curves), longest), np.nan)
        for i, curve in enumerate(curves):
            stack[i, :len(curve)] = curve
        mid = np.nanmedian(stack, axis=0)
        ax.plot(np.arange(1, longest + 1), mid, color=colors[truth], lw=2.5,
                label=('No tumor mask' if truth == 'NO' else 'Tumor mask'))
        for curve in curves:
            ax.plot(np.arange(1, len(curve) + 1), curve,
                    color=colors[truth], lw=.6, alpha=.12)
    ax.axhline(0, color='#222222', lw=1.1, ls='--')
    ax.set(xlim=(1, 128), xlabel='Rank among shortlisted tissue patches',
           ylabel='Tumor − normal similarity margin',
           title='Distribution across up to 128 candidates per slide')
    ax.grid(alpha=.18)
    ax.legend(frameon=False)
    fig.suptitle('CAMELYON16 exploratory subset · CONCH-Z score distributions',
                 fontsize=18, weight='bold')
    fig.savefig(output / 'margin_distribution.png', dpi=300, facecolor='white')
    fig.savefig(output / 'margin_distribution.pdf', facecolor='white')
    plt.close(fig)

    near = sorted((r for r in records if abs(r['top1_margin']) < .02),
                  key=lambda r: r['top1_margin'])
    fig, ax = plt.subplots(figsize=(10, 5.5), constrained_layout=True)
    for y, row in enumerate(near):
        ax.scatter(row['top1_margin'], y, s=125, color=colors[row['mask_truth']], zorder=3)
        ax.text(row['top1_margin'] + .00045, y, f"{row['top1_margin']:+.4f}",
                va='center', fontsize=11)
    ax.axvline(0, color='#222222', ls='--', lw=1.4, label='Natural zero margin')
    ax.axvline(.003, color='#9b6a2d', ls=':', lw=1.3,
               label='Post-hoc 0.003 cutoff (not validated)')
    ax.set_yticks(range(len(near)), [r['slide'] for r in near])
    ax.set(xlim=(-.009, .022), xlabel='Highest top-4 tumor − normal similarity',
           title='Near the decision boundary: a narrow observed gap')
    ax.grid(axis='x', alpha=.2)
    ax.legend(frameon=False, loc='lower right')
    fig.savefig(output / 'margin_boundary_zoom.png', dpi=300, facecolor='white')
    fig.savefig(output / 'margin_boundary_zoom.pdf', facecolor='white')
    plt.close(fig)


def run(args):
    records, rankings, cache = load(args)
    local = confusion(records, 'local_zero_answer')
    gpt = confusion(records, 'gpt_answer')
    zero = gate_replay(records, 0.0)
    thresholds = [gate_replay(records, t) for t in (-.02, -.01, 0.0, .003, .01, .02)]
    args.output.mkdir(parents=True, exist_ok=True)
    plot(records, rankings, args.output)
    result = {
        'purpose': 'Retrospective exploratory threshold replay; no new GPT call',
        'feature_cache': str(args.cache), 'feature_sha256': cache['feature_sha256'],
        'gpt_report_sha256': sha256(args.gpt_report),
        'ranking_report_sha256': {str(path): sha256(path) for path in args.reports},
        'margin_definition': 'cosine(tumor prompt class) minus cosine(normal prompt class)',
        'decision_score': 'maximum of four selected patch margins',
        'truth': 'YES iff any of four submitted patches overlaps native tumor mask label 2',
        'local_zero_rule': 'YES iff score > 0; zero is equal relative prompt similarity, not a probability',
        'local_zero_confusion': local,
        'always_gpt_confusion': gpt,
        'zero_threshold_gate': zero,
        'threshold_examples': [{k: v for k, v in x.items() if k != 'slides'} for x in thresholds],
        'leave_one_out_midpoint_local': loo_midpoint(records),
        'slides': zero['slides'],
        'limitations': ['20 size-selected CAMELYON16 training slides, not an independent test set',
                        'Thresholds and replay use these same slides and recorded GPT answers',
                        'A zero margin is not calibrated diagnostic confidence',
                        'Future slides may have tumor missed before patch ranking'],
    }
    (args.output / 'analysis.json').write_text(json.dumps(result, indent=2) + '\n')
    print('Local zero:', local)
    print('Always GPT:', gpt)
    print('Zero gate: calls', zero['calls'], 'correct', zero['correct'], '/20')
    print('LOO midpoint local correct:', result['leave_one_out_midpoint_local']['correct'], '/20')
    print('Wrote', args.output)
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=DEFAULT_CACHE)
    parser.add_argument('--gpt-report', type=Path, default=DEFAULT_GPT)
    parser.add_argument('--reports', nargs='+', type=Path, default=DEFAULT_REPORTS)
    parser.add_argument('--output', type=Path, default=HERE / 'examples/top4_gate')
    return parser.parse_args()


if __name__ == '__main__':
    run(parse_args())
