"""Cache FP32 CONCH-Z visual embeddings for the 80 archived top-four patches.

Uses only local model weights and CAMELYON16 slides; no download or API call.
The cache is small (80 x 768 float32 embeddings) and stays under ignored
outputs/. It never uses tumor masks to select patches or compute embeddings.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import openslide
import torch
from transformers import AutoModel

from camelyon_conchz_pilot import DEFAULT_DATA, DEFAULT_MODEL, MODEL_REVISION, encode_candidates


HERE = Path(__file__).resolve().parent
DEFAULT_REPORTS = [HERE / 'examples/top4_qwen_int8/topk_19_report.json',
                   HERE / 'examples/top4_qwen_int8/tumor105_report.json']


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_selected(paths):
    selected = []
    for path in paths:
        record = json.loads(path.read_text())
        for slide in record['slides']:
            top4 = slide['top_k'][:4]
            if len(top4) != 4:
                raise ValueError(f'{slide["slide"]} has fewer than four patches')
            selected.append((slide, top4, path))
    if len({slide['slide'] for slide, _, _ in selected}) != len(selected):
        raise ValueError('Duplicate slide in ranking reports')
    return selected


def run(args):
    if not (args.model / 'model.safetensors').is_file():
        raise FileNotFoundError(f'CONCH-Z weights missing locally: {args.model}')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    selected = load_selected(args.reports)
    prompts = json.loads(args.prompts.read_text())
    start = time.perf_counter()
    print('Loading local FP32 CONCH-Z...', flush=True)
    model = AutoModel.from_pretrained(str(args.model), trust_remote_code=True,
                                      local_files_only=True).eval().to(device)
    with torch.inference_mode():
        classifier = model.zero_shot_classifier(
            [prompts['classes']['tumor'], prompts['classes']['normal']],
            prompts['templates'], device=device).float().cpu().numpy()
    rows, vectors = [], []
    for slide_record, top4, report_path in selected:
        stem = slide_record['slide']
        path = args.data / 'images' / f'{stem}.tif'
        if not path.is_file():
            raise FileNotFoundError(path)
        with openslide.OpenSlide(str(path)) as slide:
            if list(slide.dimensions) != slide_record['dimensions']:
                raise ValueError(f'Slide dimensions changed: {stem}')
            features = encode_candidates(slide, model, top4, 1024, device, args.batch_size).numpy()
        similarities = features @ classifier
        for rank, (patch, feature, similarity) in enumerate(zip(top4, features, similarities), 1):
            margin = float(similarity[0] - similarity[1])
            archived = float(patch['score_margin'])
            rows.append({
                'slide': stem, 'known_slide_class': slide_record['known_class_from_filename'],
                'rank': rank, 'candidate_id': patch['candidate_id'],
                'x': patch['x'], 'y': patch['y'],
                'archived_margin': archived, 'cached_margin': margin,
                'tumor_hit': bool(patch['tumor_hit']),
                'tumor_fraction': patch['tumor_fraction'],
                'source_report': str(report_path), 'source_report_sha256': sha256(report_path),
            })
            vectors.append(feature)
        print(f'{stem}: four features cached', flush=True)
    max_error = max(abs(row['cached_margin'] - row['archived_margin']) for row in rows)
    if max_error > args.max_margin_error:
        raise ValueError(f'Recomputed margins differ from archived scores by up to {max_error:.5f}; '
                         'cache not saved')
    args.output.mkdir(parents=True, exist_ok=True)
    matrix = np.stack(vectors).astype(np.float32)
    feature_path = args.output / 'features.npz'
    np.savez_compressed(feature_path, embeddings=matrix,
                        class_vectors=classifier.astype(np.float32))
    manifest = {
        'purpose': 'FP32 CONCH-Z selected patch feature cache; no new ranking',
        'model': 'MahmoodLab/CONCH-Z', 'model_revision': MODEL_REVISION,
        'model_path': str(args.model), 'prompts_path': str(args.prompts),
        'prompts_sha256': sha256(args.prompts), 'source_patch_side_level0': 1024,
        'top_k': 4, 'rows': rows, 'feature_file': feature_path.name,
        'feature_sha256': sha256(feature_path), 'embedding_shape': list(matrix.shape),
        'class_vector_shape': list(classifier.shape),
        'max_abs_margin_error_vs_archived': max_error,
        'seconds': round(time.perf_counter() - start, 3),
    }
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Saved {matrix.shape} float32 feature cache ({feature_path.stat().st_size:,} bytes); '
          f'max margin error {max_error:.6f}', flush=True)
    return manifest


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--prompts', type=Path, default=HERE / 'prompts_camelyon16.json')
    parser.add_argument('--reports', nargs='+', type=Path, default=DEFAULT_REPORTS)
    parser.add_argument('--output', type=Path, default=HERE / 'outputs/conchz_top4_features')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--max-margin-error', type=float, default=0.003)
    return parser.parse_args()


if __name__ == '__main__':
    run(parse_args())
