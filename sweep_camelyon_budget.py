"""Reuse recorded CONCH-Z scores to test 32/64/128 spatial shortlist prefixes.

The shortlist uses deterministic greedy farthest-point sampling, so its first B
positions are exactly the positions a run stopped at budget B would encode.
No model inference or download is performed by this analysis script.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from summarize_camelyon_topk import overview_coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reports', type=Path, nargs='+')
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--budgets', type=int, nargs='+', default=[32, 64, 128])
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    slides = [slide for path in args.reports
              for slide in json.loads(path.read_text())['slides']]
    positives = [s for s in slides if s['known_class_from_filename'] == 'tumor']
    results = {'purpose': 'Nested prefix of the fixed spatial shortlist; top-4 mask retrieval only',
               'source_reports': [str(p) for p in args.reports], 'top_k': 4,
               'budgets': []}
    for budget in args.budgets:
        if budget < 4:
            raise ValueError('Budget must be at least 4')
        rows = []
        for slide in positives:
            candidates = sorted(slide['all_candidates'], key=lambda p: p['candidate_id'])[:budget]
            ranked = sorted(candidates, key=lambda p: (-p['score_margin'], p['candidate_id']))
            coverage = overview_coverage(args.data / 'masks' / f"{slide['slide']}_mask.tif",
                                         slide['dimensions'], candidates, ranked)
            rows.append({'slide': slide['slide'], 'encoded_candidates': len(candidates),
                         'candidate_tumor_hits': sum(p['tumor_hit'] for p in candidates),
                         'top4_tumor_hits': sum(p['tumor_hit'] for p in ranked[:4]),
                         'top4_candidate_ids': [p['candidate_id'] for p in ranked[:4]],
                         'top4_mask_area_fraction_approx': coverage['top4_mask_area_fraction_approx'],
                         'candidate_mask_area_fraction_approx': coverage['candidate_mask_area_fraction_approx']})
        result = {'candidate_budget': budget,
                  'positive_slides': len(positives),
                  'slides_with_candidate_hit': sum(r['candidate_tumor_hits'] > 0 for r in rows),
                  'slides_with_top4_hit': sum(r['top4_tumor_hits'] > 0 for r in rows),
                  'top4_hit_patches': sum(r['top4_tumor_hits'] for r in rows),
                  'median_top4_mask_area_fraction_approx': float(np.median(
                      [r['top4_mask_area_fraction_approx'] for r in rows])),
                  'slides': rows}
        results['budgets'].append(result)
        print(budget, 'candidates: candidate hits', result['slides_with_candidate_hit'],
              'top-4 slide hits', result['slides_with_top4_hit'],
              'patch hits', result['top4_hit_patches'], flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + '\n')
        print('Wrote', args.output)


if __name__ == '__main__':
    main()
