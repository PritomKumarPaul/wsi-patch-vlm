# Cached top-four CONCH-Z features and a local no-call gate

This exploratory follow-up reuses the same 20 size-selected CAMELYON16 training slides, the same FP32 CONCH-Z top-four patches, and the already recorded GPT answers. It makes no new GPT request and downloads nothing. The cached visual embeddings stay in ignored `outputs/`; no model weights or slide images are committed here.

## Reproduce

From the repository root in the `vlm_clean` environment:

```bash
python cache_conchz_top4_features.py --device cuda:0
python analyze_top4_gate.py
```

The cache contains **80 × 768 FP32 image embeddings** and the two class-prompt vectors in `outputs/conchz_top4_features/features.npz` (234,260 compressed bytes on this run). `manifest.json` records every slide, rank, candidate ID, native coordinates, source-report hash, mask hit for evaluation, and the embedding-to-prompt margin. The maximum absolute difference between recomputed and archived margins was about **0.000001**. The cache avoids re-encoding these 80 selected patches for later threshold analyses; a *new* WSI still needs local patch extraction and CONCH-Z inference.

[`margin_distribution.png`](margin_distribution.png) extends the ranked-score distribution shown just after the eighth code cell of `camelyon_conchz_walkthrough.ipynb` to all 20 slides. The left panel plots each slide's highest top-four margin; the right panel shows the ranked candidate-score curves. [`margin_boundary_zoom.png`](margin_boundary_zoom.png) enlarges the near-zero scores. Both plots also have PDF versions. All curves and annotations come from the recorded reports and cache.

## Threshold replay

The margin is `similarity(tumor prompts) − similarity(normal prompts)` for a patch. The slide score is the **maximum margin among the four selected patches**. Zero means equal relative similarity to the two handcrafted prompt classes; it is **not** a calibrated cancer probability.

The proposed negative gate is:

```text
If max(top-four margin) <= 0: answer NO locally; do not call GPT.
Otherwise: send all four patches to GPT for YES/NO.
```

| Retrospective rule on the same 20 slides | GPT calls | Mask-based correct | False positives | False negatives |
|---|---:|---:|---:|---:|
| Always GPT (recorded) | 20 | 14/20 | 5 | 1 |
| Local NO at margin ≤ 0, otherwise recorded GPT answer | 11 | 19/20 | 0 | 1 |
| Local YES if margin > 0, otherwise local NO; never GPT | 0 | 19/20 | 1 | 0 |

At the zero cutoff, **nine normal slide sets** would have been answered NO locally and **no tumor slide set** would have been skipped. The remaining 11 sets include 10 tumor slides and one normal slide. `tumor_087` remains a false negative in the GPT-gated replay because GPT answered NO for it. These are *hypothetical* call counts using already paid-for GPT responses; they are not realized cost savings.

The apparent separation is fragile: `normal_016` scores about **+0.0027** and `tumor_081` about **+0.0050**. A threshold at +0.003 separates all 20 observed slide sets, but it was chosen after seeing their labels. A leave-one-slide-out midpoint threshold fitted on the other 19 slides gets **18/20**, missing `normal_016` and `tumor_081`. Raising the negative gate to +0.01 already skips `tumor_081`. The complete per-slide numbers and threshold examples are in [`analysis.json`](analysis.json).

The source slides were chosen for manageable download size, and there are only 10 tumor slides. This is not an independent validation set. More importantly, a tumor missed by the 128-candidate spatial shortlist cannot be recovered by a score threshold on its selected patches. Use the zero rule as an **opt-in research experiment**, then validate on independent slides before trusting it to avoid GPT calls.

The live script supports the optional gate. Use a **new output directory** because the original 20-call report has no gate:

```bash
python gpt_top4_camelyon.py --all --skip-below-margin 0 \
  --output outputs/gpt_top4_zero_gate --dry-run

# Remove --dry-run only when you actually want new paid API calls.
```

The dry run prepares 11 four-patch inputs and records nine local NO decisions without requesting a key. It does not call GPT. Existing `outputs/gpt_top4_camelyon/report.json` remains unchanged.
