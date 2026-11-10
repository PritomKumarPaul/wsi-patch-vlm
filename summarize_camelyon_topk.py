"""Summarize mask overlap for top-4 and top-8 from a CONCH-Z pilot report."""

import argparse
import json
from pathlib import Path

import numpy as np
import openslide


def overview_coverage(mask_path, dimensions, candidates, ranked, max_side=2048):
    """Approximate mask-area coverage using the source mask's own pyramid."""
    with openslide.OpenSlide(str(mask_path)) as mask:
        choices = [level for level, (w, h) in enumerate(mask.level_dimensions)
                   if max(w, h) <= max_side]
        if not choices:
            raise ValueError(f'No small mask pyramid level: {mask_path}')
        level = min(choices)
        ow, oh = mask.level_dimensions[level]
        labels = np.asarray(mask.read_region((0, 0), level, (ow, oh)).convert('RGB'))[:, :, 0]
    tumor = labels == 2
    total = int(tumor.sum())
    def cover(items):
        area = np.zeros_like(tumor, dtype=bool)
        for p in items:
            x0 = max(0, int(np.floor(p['x'] * ow / dimensions[0])))
            y0 = max(0, int(np.floor(p['y'] * oh / dimensions[1])))
            x1 = min(ow, int(np.ceil((p['x'] + 1024) * ow / dimensions[0])))
            y1 = min(oh, int(np.ceil((p['y'] + 1024) * oh / dimensions[1])))
            area[y0:y1, x0:x1] = True
        return int((tumor & area).sum()) / total if total else None
    return {'overview_mask_level': level, 'overview_tumor_pixels': total,
            'candidate_mask_area_fraction_approx': cover(candidates),
            'top4_mask_area_fraction_approx': cover(ranked[:4]),
            'top8_mask_area_fraction_approx': cover(ranked[:8])}


def summarize(report, data=None):
    slides = []
    for item in report['slides']:
        ranked = sorted(item['all_candidates'],
                        key=lambda p: (-p['score_margin'], p['candidate_id']))
        positive = item['known_class_from_filename'] == 'tumor'
        row = {
            'slide': item['slide'], 'known_class': item['known_class_from_filename'],
            'candidates': len(ranked),
            'positive_candidates': sum(bool(p['tumor_hit']) for p in ranked),
            'top4_hits': sum(bool(p['tumor_hit']) for p in ranked[:4]),
            'top8_hits': sum(bool(p['tumor_hit']) for p in ranked[:8]),
            'top4_ids': [p['candidate_id'] for p in ranked[:4]],
            'top8_ids': [p['candidate_id'] for p in ranked[:8]],
        }
        row['has_candidate_hit'] = row['positive_candidates'] > 0
        row['top4_any_hit'] = row['top4_hits'] > 0
        row['top8_any_hit'] = row['top8_hits'] > 0
        if positive and data is not None:
            row.update(overview_coverage(data / 'masks' / f"{item['slide']}_mask.tif",
                                         item['dimensions'], item['all_candidates'], ranked))
        slides.append(row)
    tumors = [s for s in slides if s['known_class'] == 'tumor']
    if not tumors:
        raise ValueError('No tumor slides in report')
    candidate_reached = sum(s['has_candidate_hit'] for s in tumors)
    overall = {
        'positive_slides': len(tumors),
        'normal_slides': len(slides) - len(tumors),
        'positive_slides_with_any_candidate_hit': candidate_reached,
        'positive_slides_with_top4_hit': sum(s['top4_any_hit'] for s in tumors),
        'positive_slides_with_top8_hit': sum(s['top8_any_hit'] for s in tumors),
        'top4_mask_positive_patches_on_positive_slides': sum(s['top4_hits'] for s in tumors),
        'top8_mask_positive_patches_on_positive_slides': sum(s['top8_hits'] for s in tumors),
        'candidate_positive_patches_on_positive_slides': sum(s['positive_candidates'] for s in tumors),
        'total_shortlisted_patches_on_positive_slides': sum(s['candidates'] for s in tumors),
        'expected_random_top4_hits_on_positive_slides': sum(4*s['positive_candidates']/s['candidates'] for s in tumors),
        'expected_random_top8_hits_on_positive_slides': sum(8*s['positive_candidates']/s['candidates'] for s in tumors),
        'interpretation': 'Mask overlap is retrieval evidence, not diagnostic accuracy or whole-slide tumor-pixel recall.',
    }
    return {'source_model': report['model'], 'settings': report['settings'],
            'summary': overall, 'slides': slides}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reports', type=Path, nargs='+')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--data', type=Path, help='Optional local CAMELYON16 subset for approximate overview-mask area coverage')
    args = parser.parse_args()
    reports = [json.loads(path.read_text()) for path in args.reports]
    combined = dict(reports[0])
    combined['slides'] = [slide for report in reports for slide in report['slides']]
    if any(report['settings'] != combined['settings'] for report in reports[1:]):
        raise ValueError('All reports must use identical preprocessing and ranking settings')
    names = [slide['slide'] for slide in combined['slides']]
    if len(names) != len(set(names)):
        raise ValueError('Duplicate slide across reports')
    result = summarize(combined, args.data)
    result['source_reports'] = [str(path) for path in args.reports]
    s = result['summary']
    print(f"Tumor slides: {s['positive_slides']}; candidate hit on {s['positive_slides_with_any_candidate_hit']}")
    print(f"Top-4 slide hits: {s['positive_slides_with_top4_hit']}/{s['positive_slides']}; top-8: {s['positive_slides_with_top8_hit']}/{s['positive_slides']}")
    print(f"Top-4 hit patches: {s['top4_mask_positive_patches_on_positive_slides']}; top-8: {s['top8_mask_positive_patches_on_positive_slides']}")
    for row in result['slides']:
        if row['known_class'] == 'tumor':
            print(row['slide'], 'candidate+', row['positive_candidates'],
                  'top4+', row['top4_hits'], 'top8+', row['top8_hits'],
                  'overview top4 area', row.get('top4_mask_area_fraction_approx'))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + '\n')
        print('Wrote', args.output)


if __name__ == '__main__':
    main()
