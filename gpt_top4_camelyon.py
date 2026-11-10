"""Ask GPT for a YES/NO verdict on CONCH-Z's top four patches.

Reads recorded FP32 CONCH-Z rankings and the local CAMELYON16 slides. It
recreates the exact four 512x512 PNG inputs using qwen_top4_camelyon.py's crop
and resize settings. Tumor masks and slide labels are used only for evaluation;
they are never sent to GPT. No model or dataset download is performed.

The API key is requested with getpass in the user's terminal only when a live
request is about to be made. Do not pass it on the command line or paste it into
this chat. Use --dry-run to inspect inputs and the request plan without a key.
Optional --skip-below-margin 0 locally answers NO when no selected patch is
more similar to the tumor prompt than the normal prompt. This is exploratory.
"""

import argparse
import base64
import getpass
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import openslide
from PIL import Image


HERE = Path(__file__).resolve().parent
DEFAULT_DATA = Path('/net/dsp/yyan7_vlm3d/vlm3d-challenge2026/camelyon16_subset_ppaul11')
DEFAULT_REPORTS = [HERE / 'examples/top4_qwen_int8/topk_19_report.json',
                   HERE / 'examples/top4_qwen_int8/tumor105_report.json']
LEGACY_QUESTION = ('These are four H&E-stained lymph-node tissue patches. '
                   'Is metastatic carcinoma visible in at least one of the four patches? '
                   'Reply with YES or NO on the first line. On the second line give one short visual reason. '
                   'If you cannot decide, reply UNCERTAIN instead of guessing.')
QUESTION = ('These are four H&E-stained lymph-node tissue patches. '
            'Is metastatic carcinoma visible in at least one of the four patches? '
            'Reply with exactly YES or NO. Do not explain.')
PATCH_SIDE = 1024
INPUT_SIDE = 512


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_rankings(paths):
    entries = []
    for path in paths:
        report = json.loads(path.read_text())
        for slide in report['slides']:
            patches = slide['top_k'][:4]
            if len(patches) != 4:
                raise ValueError(f'{slide["slide"]}: fewer than four ranked patches')
            entries.append({
                'slide': slide['slide'],
                'known_slide_class': slide['known_class_from_filename'],
                'source_report': str(path),
                'source_report_sha256': sha256(path),
                'top4': patches,
            })
    if len({x['slide'] for x in entries}) != len(entries):
        raise ValueError('Duplicate slide across input reports')
    return entries


def select_slides(entries, names, all_slides):
    if names:
        lookup = {item['slide']: item for item in entries}
        missing = set(names) - set(lookup)
        if missing:
            raise ValueError(f'Slides absent from reports: {sorted(missing)}')
        return [lookup[name] for name in dict.fromkeys(names)]
    if all_slides:
        return entries
    normal = next((x for x in entries if x['known_slide_class'] == 'normal'), None)
    tumor = next((x for x in entries if x['known_slide_class'] == 'tumor'), None)
    if not normal or not tumor:
        raise ValueError('Default pilot requires one normal and one tumor slide; use --slides')
    return [normal, tumor]


def make_inputs(slide_path, patches, destination):
    destination.mkdir(parents=True, exist_ok=True)
    files = []
    with openslide.OpenSlide(str(slide_path)) as slide:
        for i, patch in enumerate(patches, 1):
            # Match qwen_top4_camelyon.py: level-0 1024px RGB and INTER_AREA.
            region = np.asarray(slide.read_region((patch['x'], patch['y']), 0,
                                                   (PATCH_SIDE, PATCH_SIDE)).convert('RGB'))
            image = Image.fromarray(cv2.resize(region, (INPUT_SIDE, INPUT_SIDE),
                                               interpolation=cv2.INTER_AREA))
            path = destination / f'patch_{i}.png'
            image.save(path)
            files.append(path)
    return files


def request_content(files):
    content = []
    for i, path in enumerate(files, 1):
        data = base64.b64encode(path.read_bytes()).decode('ascii')
        content.extend([
            {'type': 'input_text', 'text': f'Patch {i}:'},
            {'type': 'input_image', 'image_url': f'data:image/png;base64,{data}',
             'detail': 'high'},
        ])
    content.append({'type': 'input_text', 'text': QUESTION})
    return content


def parse_answer(raw):
    first = raw.splitlines()[0].strip() if raw else ''
    match = re.match(r'^(YES|NO|UNCERTAIN)\b', first, flags=re.I)
    return match.group(1).upper() if match else 'UNPARSEABLE'


def save_report(path, report):
    # The report contains responses and image paths, but never the API key.
    temporary = path.with_suffix('.json.tmp')
    with temporary.open('w') as handle:
        json.dump(report, handle, indent=2)
        handle.write('\n')
    temporary.chmod(0o600)
    temporary.replace(path)


def run(args, client=None):
    os.umask(0o077)
    entries = select_slides(load_rankings(args.reports), args.slides, args.all)
    args.output.mkdir(parents=True, exist_ok=True)
    args.output.chmod(0o700)
    report_path = args.output / 'report.json'
    previous = json.loads(report_path.read_text()) if report_path.is_file() else None
    if previous and previous.get('model') != args.model:
        raise ValueError('Existing report uses a different model; choose another --output')
    if previous and previous.get('question') not in (QUESTION, LEGACY_QUESTION):
        raise ValueError('Existing report uses an unknown prompt; choose another --output')
    gate_threshold = getattr(args, 'skip_below_margin', None)
    if previous and previous.get('gate_threshold') != gate_threshold:
        raise ValueError('Existing report uses a different gate threshold; choose another --output')
    previous_by_slide = {item['slide']: item for item in previous['slides']} if previous else {}
    report = {
        'purpose': 'Zero-shot GPT yes/no check on FP32 CONCH-Z top-4 CAMELYON16 patches',
        'model': args.model, 'question': QUESTION, 'dry_run': args.dry_run,
        'gate_threshold': gate_threshold,
        'settings': {'top_k': 4, 'source_patch_size_level0': PATCH_SIDE,
                     'image_side': INPUT_SIDE, 'image_detail': 'high',
                     'mask_not_shown_to_model': True,
                     'answer_format': 'YES or NO only',
                     'gate_rule': 'local NO when max top-four CONCH-Z margin <= threshold; otherwise ask GPT',
                     'ground_truth_rule': 'YES if any of four patches has level-0 mask label 2'},
        'slides': [],
    }
    for entry in entries:
        slide_path = args.data / 'images' / f'{entry["slide"]}.tif'
        if not slide_path.is_file():
            raise FileNotFoundError(slide_path)
        top1_margin = max(float(p['score_margin']) for p in entry['top4'])
        skip = gate_threshold is not None and top1_margin <= gate_threshold
        files = [] if skip else make_inputs(slide_path, entry['top4'], args.output / entry['slide'])
        truth = 'YES' if any(p['tumor_hit'] for p in entry['top4']) else 'NO'
        record = {
            'slide': entry['slide'],
            'known_slide_class': entry['known_slide_class'],
            'top1_margin': top1_margin,
            'patch_set_ground_truth': truth,
            'top4_mask_positive_count': sum(bool(p['tumor_hit']) for p in entry['top4']),
            'selected_patches': [{key: p[key] for key in
                                  ('candidate_id', 'x', 'y', 'score_margin',
                                   'tumor_pixels', 'tumor_fraction', 'tumor_hit')}
                                 for p in entry['top4']],
            'source_report': entry['source_report'],
            'source_report_sha256': entry['source_report_sha256'],
            'input_files': [str(path.relative_to(args.output)) for path in files],
            'input_sha256': [sha256(path) for path in files],
        }
        if skip:
            record['local_gate'] = {'answer': 'NO', 'threshold': gate_threshold,
                                    'reason': 'top1 CONCH-Z margin <= threshold'}
            record['matches_patch_set_ground_truth'] = truth == 'NO'
        old = previous_by_slide.get(entry['slide'])
        if not skip and old and 'gpt' in old and (old.get('input_sha256') == record['input_sha256']
                                   and old.get('source_report_sha256') == record['source_report_sha256']):
            record['gpt'] = old['gpt']
            record['matches_patch_set_ground_truth'] = old['matches_patch_set_ground_truth']
            record['question_sent'] = old.get('question_sent', previous['question'])
        report['slides'].append(record)
        status = 'local NO; no API input prepared' if skip else 'four patch PNGs ready'
        print(f'{entry["slide"]}: {status}; mask truth={truth}', flush=True)
    save_report(report_path, report)
    local_count = sum('local_gate' in item for item in report['slides'])
    completed_count = sum('gpt' in item for item in report['slides'])
    pending_count = len(report['slides']) - local_count - completed_count
    print(f'Plan: {local_count} local NO, {completed_count} reused GPT, '
          f'{pending_count} GPT calls pending', flush=True)
    if args.dry_run:
        print(f'Dry run: no key requested, no API call. Plan: {report_path}')
        return report

    pending = [item for item in report['slides'] if 'gpt' not in item and 'local_gate' not in item]
    if not pending:
        print(f'No GPT calls pending in {report_path}; no key needed')
        return report

    if client is None:
        if not sys.stdin.isatty():
            raise RuntimeError('Live mode requires an interactive terminal for the hidden API-key prompt')
        from openai import OpenAI
        key = getpass.getpass('OpenAI API key (hidden; not saved): ')
        if not key:
            raise ValueError('Empty API key')
        client = OpenAI(api_key=key, timeout=120.0, max_retries=1)
        del key

    for record in pending:
        files = [args.output / name for name in record['input_files']]
        print(f'Asking {args.model} about {record["slide"]}...', flush=True)
        start = time.perf_counter()
        response = client.responses.create(
            model=args.model,
            input=[{'role': 'user', 'content': request_content(files)}],
            max_output_tokens=16,  # Responses API minimum; prompt still asks for YES or NO only.
            store=False,
        )
        raw = (response.output_text or '').strip()
        parsed = parse_answer(raw)
        usage = getattr(response, 'usage', None)
        input_details = getattr(usage, 'input_tokens_details', None)
        output_details = getattr(usage, 'output_tokens_details', None)
        record['gpt'] = {
            'raw_answer': raw,
            'parsed_answer': parsed,
            'response_id': getattr(response, 'id', None),
            'response_status': getattr(response, 'status', None),
            'usage': {'input_tokens': getattr(usage, 'input_tokens', None),
                      'cached_input_tokens': getattr(input_details, 'cached_tokens', None),
                      'output_tokens': getattr(usage, 'output_tokens', None),
                      'reasoning_output_tokens': getattr(output_details, 'reasoning_tokens', None),
                      'total_tokens': getattr(usage, 'total_tokens', None)},
            'request_seconds': round(time.perf_counter() - start, 3),
        }
        record['question_sent'] = QUESTION
        record['matches_patch_set_ground_truth'] = parsed == record['patch_set_ground_truth']
        save_report(report_path, report)
        print(f'  truth={record["patch_set_ground_truth"]} GPT={parsed}', flush=True)
    print(f'Wrote {report_path}')
    return report


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--reports', nargs='+', type=Path, default=DEFAULT_REPORTS)
    parser.add_argument('--output', type=Path, default=HERE / 'outputs/gpt_top4_camelyon')
    parser.add_argument('--model', default='gpt-5.4-mini', help='Vision-capable Responses API model')
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument('--slides', nargs='+', metavar='SLIDE', help='Exact slide IDs from reports')
    choice.add_argument('--all', action='store_true', help='Run all slides in reports; calls depend on resume and gate')
    parser.add_argument('--dry-run', action='store_true', help='Prepare inputs without prompting for a key or calling API')
    parser.add_argument('--skip-below-margin', type=float, default=None,
                        help='Optional local NO gate on max top-4 CONCH-Z margin; use 0 for exploratory zero rule')
    return parser.parse_args()


if __name__ == '__main__':
    run(parse_args())
