#!/usr/bin/env python3
"""Reproduce the WSI patch-selection and local Qwen visual-question demo."""

import argparse
import json
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from wsi_core import (
    encode, load_pathology_encoder, patch_grid,
    select_diverse_one_per_fragment, spatial_shortlist, tissue_mask,
)

import openslide


QUESTION = (
    "Is there a clearly visible green or turquoise area in the supplied "
    "microscopy image or images? Start with Yes or No. If Yes, identify "
    "the patch number when multiple patches are shown, or briefly state "
    "where it appears when one image is shown. Base the answer only on "
    "visible color; do not infer an organ or diagnosis."
)
HERE = Path(__file__).resolve().parent


def green_mask(rgb):
    """Simple color proxy for auditing, not a clinical artifact detector."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return ((hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 100) &
            (hsv[:, :, 1] > 60) & (hsv[:, :, 2] < 235)).astype(np.uint8)


def densest_color_crop(rgb, side=384):
    """Locate the fixed-size crop containing most green-mask pixels."""
    mask = green_mask(rgb)
    integral = cv2.integral(mask, sdepth=cv2.CV_32S)
    sums = (integral[side:, side:] - integral[:-side, side:] -
            integral[side:, :-side] + integral[:-side, :-side])
    y, x = np.unravel_index(np.argmax(sums), sums.shape)
    return rgb[y:y + side, x:x + side], (int(x), int(y), side, side), int(sums[y, x])


def ask_qwen(verifier, patches, question):
    content = []
    for number, rgb in enumerate(patches, start=1):
        rgb = cv2.resize(rgb, (384, 384), interpolation=cv2.INTER_AREA)
        content.extend([
            {"type": "text", "text": f"Patch {number}:"},
            {"type": "image", "image": Image.fromarray(rgb)},
        ])
    content.append({"type": "text", "text": question})
    inputs = verifier.processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt",
    ).to(verifier.model.device)
    with torch.inference_mode():
        output = verifier.model.generate(
            **inputs, max_new_tokens=72, do_sample=False
        )
    continuation = output[0][inputs["input_ids"].shape[-1]:]
    return {
        "answer": verifier.processor.decode(
            continuation, skip_special_tokens=True
        ).strip(),
        "input_tokens": int(inputs["input_ids"].shape[-1]),
        "image_grid_thw": inputs["image_grid_thw"].tolist(),
    }


def save_comparison(patches, coverage_ids, diversity_ids, path):
    fig, axes = plt.subplots(2, 4, figsize=(14, 7.5))
    for row, (name, indices) in enumerate([
        ("Coverage only", coverage_ids),
        ("Kaiko feature diversity", diversity_ids),
    ]):
        for col, candidate_id in enumerate(indices):
            ax = axes[row, col]
            ax.imshow(patches[candidate_id])
            ax.set_title(f"Patch {col + 1}  |  candidate {candidate_id}", fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 1 and candidate_id == 20:
                for spine in ax.spines.values():
                    spine.set_color("#00b5ad")
                    spine.set_linewidth(5)
        axes[row, 0].set_ylabel(name, fontsize=13, labelpad=12)
    fig.suptitle("Same WSI, same 32 candidates, four patches per Qwen call",
                 fontsize=16, weight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_selection_map(overview, candidates, coverage_ids, diversity_ids,
                       slide_size, path):
    width, height = slide_size
    oh, ow = overview.shape[:2]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    for ax, (name, indices, color) in zip(axes, [
        ("Coverage only", coverage_ids, "#ffa500"),
        ("Kaiko diversity", diversity_ids, "#00c8da"),
    ]):
        ax.imshow(overview)
        for number, candidate_id in enumerate(indices, start=1):
            item = candidates[candidate_id]
            x, y = item["x"] * ow / width, item["y"] * oh / height
            rw, rh = 1024 * ow / width, 1024 * oh / height
            ax.add_patch(plt.Rectangle((x, y), rw, rh, fill=False,
                                       edgecolor=color, linewidth=2.6))
            ax.text(x, max(y - 4, 0), str(number), color=color,
                    fontsize=12, weight="bold")
        ax.set_title(name, fontsize=14)
        ax.axis("off")
    fig.suptitle("Four Qwen input regions per method", fontsize=16, weight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_focus_figure(rgb, crop, crop_xywh, path):
    x, y, w, h = crop_xywh
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4))
    axes[0].imshow(rgb)
    axes[0].add_patch(plt.Rectangle((x, y), w, h, fill=False,
                                    edgecolor="#00c8da", linewidth=5))
    axes[0].set_title("Full 1024-pixel candidate; turquoise box is local crop")
    axes[1].imshow(crop)
    axes[1].set_title("384-pixel crop sent to Qwen at native detail")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slide", type=Path, default=HERE / "data/CMU-1.svs")
    parser.add_argument("--output", type=Path, default=HERE / "outputs/run")
    parser.add_argument("--kaiko-weights", type=Path,
                        default=HERE / "models/kaiko/model.safetensors")
    parser.add_argument("--qwen-model", type=Path, default=HERE / "models/qwen")
    parser.add_argument("--skip-qwen", action="store_true",
                        help="Run through patch selection without loading the VLM")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if not args.slide.is_file():
        parser.error(f"Slide missing: {args.slide}. Run download_assets.py --slide")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    started = time.monotonic()
    slide = openslide.OpenSlide(str(args.slide))
    width, height = slide.dimensions
    overview = np.asarray(slide.get_thumbnail((1200, 1200)).convert("RGB"))
    mask = tissue_mask(overview)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    fragments = sorted(
        (i for i in range(1, len(stats))
         if stats[i, cv2.CC_STAT_AREA] >= 1000),
        key=lambda i: stats[i, cv2.CC_STAT_AREA], reverse=True,
    )
    grid = patch_grid(width, height, overview.shape, mask, labels, 1024)
    candidates = spatial_shortlist(grid, fragments, per_fragment=8,
                                   min_tissue=0.5)
    overview_s = time.monotonic() - started

    t = time.monotonic()
    patches = [
        np.asarray(slide.read_region((item["x"], item["y"]), 0,
                                     (1024, 1024)).convert("RGB"))
        for item in candidates
    ]
    slide.close()
    read_s = time.monotonic() - t

    t = time.monotonic()
    encoder, weights = load_pathology_encoder(args.kaiko_weights)
    encoder_load_s = time.monotonic() - t
    t = time.monotonic()
    features = encode(encoder, patches)
    encode_s = time.monotonic() - t
    groups = [[i for i, item in enumerate(candidates)
               if item["component"] == fragment] for fragment in fragments]
    coverage_ids = [max(group, key=lambda i: candidates[i]["tissue_fraction"])
                    for group in groups]
    diversity_ids, diversity_score = select_diverse_one_per_fragment(
        features, groups
    )
    green = [float(green_mask(rgb).mean()) for rgb in patches]
    save_comparison(patches, coverage_ids, diversity_ids,
                    args.output / "comparison.png")
    save_selection_map(overview, candidates, coverage_ids, diversity_ids,
                       (width, height), args.output / "selection_map.png")
    focus_id = max(diversity_ids, key=lambda i: green[i])
    focus_crop, focus_xywh, focus_green_pixels = densest_color_crop(
        patches[focus_id], side=384
    )
    save_focus_figure(patches[focus_id], focus_crop, focus_xywh,
                      args.output / "focused_region.png")
    Image.fromarray(patches[focus_id]).resize((768, 768)).save(
        args.output / f"focused_candidate_{focus_id}.jpg", quality=90
    )
    Image.fromarray(focus_crop).save(args.output / "qwen_focused_crop.png")
    for name, indices in [("coverage", coverage_ids),
                          ("diversity", diversity_ids)]:
        for patch_number, candidate_id in enumerate(indices, 1):
            Image.fromarray(patches[candidate_id]).resize((384, 384)).save(
                args.output / f"qwen_{name}_patch_{patch_number}.jpg", quality=90
            )

    verifier = None
    qwen_load_s = None
    answers = {}
    if not args.skip_qwen:
        from qwen_local import QwenVerifier
        t = time.monotonic()
        verifier = QwenVerifier(args.qwen_model)
        qwen_load_s = time.monotonic() - t
        for name, images in [
            ("coverage", [patches[i] for i in coverage_ids]),
            ("diversity", [patches[i] for i in diversity_ids]),
            ("candidate_full", [patches[focus_id]]),
            ("focused_crop", [focus_crop]),
        ]:
            t = time.monotonic()
            answers[name] = ask_qwen(verifier, images, QUESTION)
            answers[name]["generation_s"] = round(time.monotonic() - t, 2)
            print(name, answers[name]["answer"], flush=True)

    report = {
        "slide": str(args.slide),
        "slide_dimensions": [width, height],
        "question": QUESTION,
        "question_provenance": "Chosen after visual inspection of the 32 candidates; exploratory demonstration, not a blinded benchmark",
        "virtual_grid": len(grid),
        "tissue_mask": "HSV S>35 and V<250, 3x3 opening, 5x5 closing",
        "eligible_overview_tissue_fraction": 0.5,
        "fragments": fragments,
        "candidates_per_fragment": 8,
        "decoded_and_encoded_candidates": len(candidates),
        "patch_size_level0": 1024,
        "encoder": "Kaiko ViT-S/16 pathology",
        "encoder_weights_bytes": Path(weights).stat().st_size,
        "encoder_parameters": sum(p.numel() for p in encoder.parameters()),
        "feature_dimension": int(features.shape[1]),
        "coverage_rule": "one candidate per fragment with highest overview tissue fraction; ties use earliest spatial shortlist index",
        "diversity_rule": "one candidate per fragment maximizing sum of six pairwise cosine distances",
        "diversity_combinations": 8 ** 4,
        "diversity_score": round(diversity_score, 6),
        "coverage_indices": coverage_ids,
        "diversity_indices": diversity_ids,
        "green_hsv_rule": "hue 35..100, saturation >60, value <235 in OpenCV 8-bit HSV; descriptive proxy only",
        "green_fractions_32": [round(x, 6) for x in green],
        "coverage_green_fractions": [round(green[i], 6) for i in coverage_ids],
        "diversity_green_fractions": [round(green[i], 6) for i in diversity_ids],
        "focused_candidate_index": focus_id,
        "focused_crop_xywh_in_candidate": list(focus_xywh),
        "focused_crop_green_pixels": focus_green_pixels,
        "focused_crop_green_fraction": round(focus_green_pixels / (384 * 384), 6),
        "manual_visual_reference": {
            "coverage": "No noticeable green/turquoise area in four displayed patches",
            "diversity": "Candidate 20, shown as patch 3, has a noticeable green/turquoise area"
        },
        "qwen_model": verifier.name if verifier else None,
        "qwen_patch_input_side": 384,
        "qwen_calls": len(answers),
        "qwen_answers": answers,
        "timing_s": {
            "overview_and_grid": round(overview_s, 2),
            "read_32_patches": round(read_s, 2),
            "encoder_load": round(encoder_load_s, 2),
            "encode_32": round(encode_s, 2),
            "qwen_load": round(qwen_load_s, 2) if qwen_load_s is not None else None,
            "total": round(time.monotonic() - started, 2),
        },
        "limitations": "One slide; question selected post hoc; visible color task only; green color is not a pathology diagnosis; no Jetson Nano or GPT API",
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Saved", args.output / "report.json", flush=True)


if __name__ == "__main__":
    main()
