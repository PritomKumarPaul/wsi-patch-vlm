# Top-4 local Qwen and CONCH-Z INT8 fidelity checks

These exploratory runs use only the previously planned 20-slide CAMELYON16 subset and locally cached model weights. Qwen ran locally; no GPT API was called. They do not establish a clinical diagnosis or a deployment speedup.

## Top 4 versus top 8 on the full planned subset

The fixed training-free CONCH-Z pipeline scored up to 128 tissue candidates per slide on **10 normal and 10 tumor slides**. Four normal slides had fewer than 128 eligible positions; all 10 tumor slides had 128. From each ranking we compared the first four and first eight patches with native level-0 tumor-mask label 2.

| Retrieval measure on 10 tumor slides | Top 4 | Top 8 |
|---|---:|---:|
| Slides with at least one selected mask-overlapping patch | 10/10 | 10/10 |
| Selected patches with any tumor-mask overlap | 27/40 | 45/80 |
| Median approximate whole-slide tumor-mask area covered | 5.5% | 7.8% |

All 10 tumor slides had a mask-overlapping patch in the candidate pool. Across them, 116 of 1,280 candidate patches overlapped tumor. Randomly selecting K from each pool would yield about 3.63 tumor-overlapping patches at K=4 or 7.25 at K=8 in expectation. **Top 4 included annotated tumor on every tumor slide in this subset; it did not cover most tumor tissue.** Area percentages use low-resolution mask pyramids and are approximate. Exact selected-patch hit counts use native level-0 masks. These size-selected training slides do not give an independent generalization estimate. Changing K from 8 to 4 does **not** reduce the 128 local CONCH-Z encodes; it reduces the number of images passed to Qwen or GPT.

The source rankings and `topk_20_summary.json` are included here. Recompute the summary from those reports and local masks:

```bash
python summarize_camelyon_topk.py \
  examples/top4_qwen_int8/topk_19_report.json \
  examples/top4_qwen_int8/tumor105_report.json \
  --data /net/dsp/yyan7_vlm3d/vlm3d-challenge2026/camelyon16_subset_ppaul11
```

`summary.png` plots the top-K slide hits, approximate tumor-area coverage, and Qwen yes/no counts directly from the archived JSON. Regenerate it with `plot_top4_summary.py`.

### Can we encode fewer local candidates?

The spatial shortlist is greedy and deterministic, so its first 32 or 64 positions are exactly the positions that a run stopped at those limits would select. Reusing the recorded scores and masks gives:

| Local candidate budget | Tumor slides with any candidate hit | Tumor slides with a top-4 hit |
|---:|---:|---:|
| 32 | 5/10 | 5/10 |
| 64 | 8/10 | 8/10 |
| 128 | 10/10 | 10/10 |

At 64 candidates, `tumor_081` and `tumor_087` were missed before ranking; at 32, five tumor slides were missed. This small subset suggests that cutting candidate count is riskier than cutting the downstream handoff from eight to four. The method and all slide-level results are in `sweep_camelyon_budget.py` and `candidate_budget_summary.json`.

## Qwen yes/no test

`qwen_top4_camelyon.py` reads recorded CONCH-Z rankings. It takes the first **four** ranked 1,024 × 1,024 level-0 patches from each slide, resizes each to 512 × 512, and sends four separate images in one local Qwen3-VL-2B-Instruct call. The prompt asks if metastatic carcinoma is visible in **any** patch; greedy decoding uses at most 96 new tokens. The mask and filename are not shown to Qwen. Ground truth for this input set is YES if at least one of its four patch masks contains label 2. The report records the exact raw response, coordinates, scores, input token count, model snapshot, and SHA256 of each CONCH-Z source report.

| Slide | Tumor-mask-positive patches in top 4 | Patch-set truth | Qwen answer |
|---|---:|---|---|
| normal_108 | 0/4 | NO | YES |
| tumor_091 | 4/4 | YES | YES |
| normal_150 | 0/4 | NO | YES |
| tumor_084 | 3/4 | YES | YES |

In the first four-slide pilot, Qwen answered YES to every set, including both normal controls. The full 20-slide run showed more variation:

| Mask-based truth for the supplied four patches | Qwen YES | Qwen NO |
|---|---:|---:|
| At least one tumor-mask-positive patch (10 slides) | 8 | 2 |
| No tumor-mask-positive patch (10 slides) | 5 | 5 |

Qwen agreed with the patch-set mask status on **13/20** slides: 8/10 tumor sets and 5/10 normal sets. It missed `tumor_081` and `tumor_093`, each with a mask-positive patch in top 4, and answered YES on five normal sets. This remains a small, size-selected training subset, not a clinical accuracy estimate. Qwen's behavior cannot predict GPT's capability. The JPEG montages here show selected Qwen inputs for review; exact PNG copies of every submitted input remain in ignored `outputs/`.

Run with existing files:

```bash
python qwen_top4_camelyon.py \
  --data /net/dsp/yyan7_vlm3d/vlm3d-challenge2026/camelyon16_subset_ppaul11 \
  --qwen-model /home/ppaul11/.cache/huggingface/hub/models--Qwen--Qwen3-VL-2B-Instruct/snapshots/89644892e4d85e24eaac8bacfd4f463576704203 \
  --reports examples/top4_qwen_int8/topk_19_report.json examples/top4_qwen_int8/tumor105_report.json
```

The first cold Qwen load took 279.447 seconds because reading the cached checkpoint was slow; a later warm load for the 20-slide run took 2.146 seconds and the full run took 45.442 seconds. These are observed workstation timings, not an API cost or general latency estimate. `qwen_four_slide_pilot.json` and `qwen_20_report.json` preserve the raw answers and input metadata.

## CONCH-Z INT8 weight fidelity

`conchz_int8_fidelity.py` re-encoded the **same 128 candidates per slide** with the FP32 model, then replaced 99 vision `nn.Linear` layers with symmetric, per-output-channel INT8-stored weights. The text class embeddings were computed once in FP32 and reused. During inference, the reference layer dequantizes weights back to FP32 before dense matrix multiplication. This tests numerical and ranking fidelity and persistent weight storage; it is **not** an optimized INT8 kernel or a Jetson Nano benchmark.

| Measure | Result |
|---|---:|
| Vision-tower stored state, FP32 | 1,229,204,480 bytes |
| Vision-tower stored state, INT8 reference | 315,874,304 bytes |
| Persistent vision-state reduction | 74.3% |
| Top-4 set overlap with FP32 | 4/4 patches on every slide |
| Top-4 tumor-mask hit count | Unchanged on every slide |
| Worst minimum image-embedding cosine across slides | 0.999947 |
| Largest score-margin absolute difference | 0.001618 |

FP32 and INT8 reference scoring took 65.128 and 64.168 seconds for all 512 patches on one A100. Those timings are not evidence of an INT8 speedup: dequantization still performs dense FP32 computation, and the run was not a deployment benchmark. The quantized weights are not redistributed.

The same quantized reference was then scored against archived FP32 margins for **all 20 slides**. Exact top-4 candidate sets were unchanged on **19/20** slides. On `tumor_096`, candidate 123 (FP32 margin −0.074176) was replaced by candidate 41 (−0.074763); both are mask-negative. The top-4 tumor-mask hit count was therefore unchanged on **20/20** slides, and all 10 tumor slides still had at least one selected hit. Across all slides, mean absolute margin difference averaged 0.000394; the largest individual margin difference was 0.001676. The full result is `int8_fidelity_20_report.json`. It used archived FP32 scores to avoid a redundant second baseline run, so it provides no direct full-subset speed comparison.

Run with existing files:

```bash
python conchz_int8_fidelity.py --device cuda:1

# Larger fidelity check against the archived FP32 margins:
python conchz_int8_fidelity.py \
  --reports examples/top4_qwen_int8/topk_19_report.json examples/top4_qwen_int8/tumor105_report.json \
  --reuse-archived-baseline --device cuda:1
```

## What this means for a smaller local model

For fixed prompts, we can precompute the two 768-dimensional class embeddings and use only CONCH-Z's vision tower during patch selection. INT8 weight storage preserved the selected top four on this small check, but a real inference backend must be tested on the eventual device before claiming memory or speed benefits in use. Training-free magnitude pruning is easy to apply, but zeroing weights in dense tensors by itself does not reduce dense-kernel work; practical gains need a sparse representation and supported kernels ([PyTorch sparsity overview](https://docs.pytorch.org/ao/stable/contributing/sparsity.html), [semi-structured pruning tutorial](https://docs.pytorch.org/tutorials/advanced/semi_structured_sparse.html)). The original Jetson Nano has a [Maxwell GPU and 4 GB RAM](https://developer.nvidia.com/embedded/jetson-nano), while NVIDIA's [2:4 structured-sparsity acceleration needs Ampere or later](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/data-formats-tensors.html). That pruning route should not be assumed to speed up the Nano.

Knowledge distillation would require a student architecture and enough diverse training/validation patches to check generalization beyond these slides. Transfer patches need not all have labels because teacher outputs provide targets ([original distillation paper](https://research.google.com/pubs/archive/44873.pdf)), but both normal and tumor morphologies and independent slide-level validation matter. It is a later experiment, and CONCH-Z's [research-use terms](https://huggingface.co/MahmoodLab/CONCH-Z) apply to models trained from its outputs. This run did not train or prune a model, and did not initiate a new download.
