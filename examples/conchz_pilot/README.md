# CONCH-Z patch ranking pilot (10 November 2026)

These are recorded outputs from `camelyon_conchz_pilot.py` using two completed normal/tumor pairs from the size-selected CAMELYON16 training subset. The full slide TIFFs, masks, and gated model weights are not in Git. Both runs used one A100 workstation GPU; GPT and Jetson Nano were not used.

## Exact procedure

1. Read each WSI's 2,048-pixel thumbnail. Keep level-0 1,024 × 1,024 grid positions with at least 50% tissue under the HSV plus morphology mask.
2. Select 128 positions by deterministic spatial farthest-point sampling, seeded by the position with highest tissue fraction. This step sees no tumor labels.
3. Decode those 128 level-0 patches and apply CONCH-Z's official 448 × 448 evaluation transform. Encode the images and the tumor/normal synonym-template prompts in `prompts_camelyon16.json`. Rank by cosine similarity to the tumor class embedding minus cosine similarity to the normal class embedding. The two class embeddings are normalized averages of normalized prompt embeddings.
4. Select top 8. Only then read the corresponding level-0 mask pixels, counting a hit when at least one pixel has label 2. Compare with 8 candidates sampled at fixed seed 42 from the same shortlist. The random expectation is `8 × candidate tumor hits / 128`.

The fixed model revision was `60211fced9c25a014494e248eedb6a6be80109f7`. Run reports include every candidate's coordinate, score, and tumor-mask fraction. The prompt description in the original run metadata said "mean ... cosine"; the implementation actually uses the official CONCH-Z normalized class-average embeddings as described above. This wording correction does not alter scores or selections.

| Slide | Grid positions | Tissue eligible | Encoded | Mask-positive candidates | Top-8 hits | Fixed random-8 hits | Random expectation |
|---|---:|---:|---:|---:|---:|---:|---:|
| normal_108 | 1,540 | 324 | 128 | 0 | 0 | 0 | 0 |
| tumor_091 | 3,180 | 727 | 128 | 12 | 8 | 1 | 0.75 |
| normal_150 | 3,840 | 885 | 128 | 0 | 0 | 0 | 0 |
| tumor_084 | 5,376 | 1,059 | 128 | 8 | 5 | 0 | 0.50 |

The two tumor slides each have at least one selected overlap. Combined across them, 13 of 16 selected patches overlap a tumor mask, compared with 20 of 256 shortlisted candidates. This is a small pipeline demonstration, not a performance estimate: the slides were selected by download size, the prompt wording was handcrafted, and only two positive slides were examined. Normal-slide mask hits are zero by definition and do not prove that the model has no false positives. Scores are similarity margins, not probabilities or clinical conclusions.

## Files

- `pair1_report.json`: `normal_108`, `tumor_091`; wall time 59.849 s including model load and image decoding.
- `pair2_report.json`: `normal_150`, `tumor_084`; wall time 57.083 s.
- Four `*_top8.jpg` montages: actual selected level-0 image patches, downsampled for display and annotated with rank score and tumor-mask pixel fraction.

The slide and mask source is the public CAMELYON16 AWS mirror linked in the project README. The data mirror declares CC0. CONCH-Z is a gated model with CC-BY-NC-ND 4.0 terms; no model weights are redistributed here.
