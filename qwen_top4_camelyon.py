"""Ask local Qwen3-VL whether CONCH-Z's top-4 patches show metastatic carcinoma.

Uses the recorded CONCH-Z rankings; no model or slide is downloaded. The mask
labels are read from those reports only for evaluation, never included in the
Qwen prompt or images. This is an exploratory pipeline test, not a diagnosis.
"""

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np
import openslide
import torch
from PIL import Image, ImageDraw

from qwen_local import QwenVerifier


HERE = Path(__file__).resolve().parent
DEFAULT_DATA = Path('/net/dsp/yyan7_vlm3d/vlm3d-challenge2026/camelyon16_subset_ppaul11')
DEFAULT_QWEN = Path.home() / '.cache/huggingface/hub/models--Qwen--Qwen3-VL-2B-Instruct/snapshots/89644892e4d85e24eaac8bacfd4f463576704203'
DEFAULT_REPORTS = [HERE / 'examples/conchz_pilot/pair1_report.json',
                   HERE / 'examples/conchz_pilot/pair2_report.json']
QUESTION = ('These are four H&E-stained lymph-node tissue patches. '
            'Is metastatic carcinoma visible in at least one of the four patches? '
            'Reply with YES or NO on the first line. On the second line give one short visual reason. '
            'If you cannot decide, reply UNCERTAIN instead of guessing.')


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_rankings(paths, k):
    slides = []
    for path in paths:
        record = json.loads(path.read_text())
        for item in record['slides']:
            top = item['top_k'][:k]
            if len(top) != k:
                raise ValueError(f'{item["slide"]} has fewer than {k} ranked patches')
            slides.append({'slide': item['slide'], 'known_class': item['known_class_from_filename'],
                           'source_report': str(path), 'source_report_sha256': sha256(path),
                           'top_k': top})
    if len(set(item['slide'] for item in slides)) != len(slides):
        raise ValueError('Duplicate slide in input reports')
    return slides


def make_inputs(slide_path, items, side, output):
    images = []
    with openslide.OpenSlide(str(slide_path)) as slide:
        for index, item in enumerate(items, 1):
            patch = np.asarray(slide.read_region((item['x'], item['y']), 0,
                                                 (1024, 1024)).convert('RGB'))
            resized = cv2.resize(patch, (side, side), interpolation=cv2.INTER_AREA)
            image = Image.fromarray(resized)
            image.save(output / f'patch_{index}.png')
            images.append(image)
    canvas = Image.new('RGB', (side * 2, side * 2 + 32), 'white')
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 7), 'Qwen inputs: reading order 1, 2 / 3, 4', fill='#172536')
    for j, image in enumerate(images):
        canvas.paste(image, ((j % 2) * side, 32 + (j // 2) * side))
    canvas.save(output / 'qwen_input_montage.jpg', quality=90)
    return images


def ask_qwen(verifier, images):
    content = []
    for number, image in enumerate(images, 1):
        content.extend([{'type': 'text', 'text': f'Patch {number}:'},
                        {'type': 'image', 'image': image}])
    content.append({'type': 'text', 'text': QUESTION})
    inputs = verifier.processor.apply_chat_template(
        [{'role': 'user', 'content': content}], tokenize=True,
        add_generation_prompt=True, return_dict=True, return_tensors='pt'
    ).to(verifier.model.device)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        output = verifier.model.generate(**inputs, max_new_tokens=96, do_sample=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    continuation = output[0][inputs['input_ids'].shape[-1]:]
    answer = verifier.processor.decode(continuation, skip_special_tokens=True).strip()
    first_line = answer.splitlines()[0].strip() if answer else ''
    match = re.match(r'^(YES|NO|UNCERTAIN)\b', first_line, flags=re.I)
    parsed = match.group(1).upper() if match else 'UNPARSEABLE'
    return {'raw_answer': answer, 'parsed_answer': parsed,
            'input_tokens': int(inputs['input_ids'].shape[-1]),
            'generated_tokens': int(continuation.numel()),
            'image_grid_thw': inputs['image_grid_thw'].tolist(),
            'generation_seconds': round(elapsed, 3)}


def run(args):
    if args.top_k != 4:
        raise ValueError('This experiment fixes top-k=4 to keep the question and image layout identical')
    if not (args.qwen_model / 'model.safetensors').is_file():
        raise FileNotFoundError(f'Qwen weights missing locally: {args.qwen_model}')
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    slides = load_rankings(args.reports, args.top_k)
    start = time.perf_counter()
    print('Loading local Qwen3-VL-2B-Instruct...', flush=True)
    verifier = QwenVerifier(args.qwen_model)
    model_load_seconds = time.perf_counter() - start
    report = {
        'purpose': 'Exploratory yes/no Qwen check on CONCH-Z top-4 CAMELYON16 patches',
        'question': QUESTION, 'qwen_model': verifier.name,
        'qwen_model_path': str(args.qwen_model), 'qwen_model_revision': args.qwen_model.name,
        'model_load_seconds': round(model_load_seconds, 3),
        'settings': {'top_k': 4, 'source_patch_size_level0': 1024,
                     'qwen_input_side': args.image_side, 'decoding': 'greedy, max_new_tokens=96',
                     'ground_truth_rule': 'YES if any of four patches has level-0 mask label 2',
                     'mask_not_shown_to_qwen': True},
        'slides': []
    }
    for entry in slides:
        stem = entry['slide']
        slide_path = args.data / 'images' / f'{stem}.tif'
        if not slide_path.is_file():
            raise FileNotFoundError(slide_path)
        out_dir = args.output / stem
        out_dir.mkdir(exist_ok=True)
        images = make_inputs(slide_path, entry['top_k'], args.image_side, out_dir)
        print(f'Asking Qwen about {stem}...', flush=True)
        prediction = ask_qwen(verifier, images)
        truth_yes = any(p['tumor_hit'] for p in entry['top_k'])
        item = {
            'slide': stem, 'known_slide_class': entry['known_class'],
            'patch_set_ground_truth': 'YES' if truth_yes else 'NO',
            'top4_mask_positive_count': sum(bool(p['tumor_hit']) for p in entry['top_k']),
            'selected_patches': [{key: p[key] for key in
                                  ['candidate_id', 'x', 'y', 'score_margin',
                                   'tumor_pixels', 'tumor_fraction', 'tumor_hit']}
                                 for p in entry['top_k']],
            'source_report': entry['source_report'],
            'source_report_sha256': entry['source_report_sha256'],
            'qwen_input_files': [f'{stem}/patch_{j}.png' for j in range(1, 5)],
            'qwen_input_montage': f'{stem}/qwen_input_montage.jpg',
            'qwen': prediction,
            'matches_patch_set_ground_truth': prediction['parsed_answer'] == ('YES' if truth_yes else 'NO'),
        }
        report['slides'].append(item)
        (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
        print(f"  truth={item['patch_set_ground_truth']} qwen={prediction['parsed_answer']} "
              f"raw={prediction['raw_answer']!r}", flush=True)
    report['total_seconds'] = round(time.perf_counter() - start, 3)
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f"Wrote {args.output / 'report.json'}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--qwen-model', type=Path, default=DEFAULT_QWEN)
    parser.add_argument('--reports', type=Path, nargs='+', default=DEFAULT_REPORTS)
    parser.add_argument('--output', type=Path, default=HERE / 'outputs/qwen_top4_camelyon')
    parser.add_argument('--top-k', type=int, default=4)
    parser.add_argument('--image-side', type=int, default=512)
    return parser.parse_args()


if __name__ == '__main__':
    run(parse_args())
