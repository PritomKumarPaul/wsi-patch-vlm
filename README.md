# WSI patch selection and local VLM demo

A small, reproducible computer vision experiment on one public whole-slide image (WSI). It reads a low-resolution overview, filters blank background, decodes a limited number of tissue patches, uses a pretrained **Kaiko ViT-S/16 vision encoder** to choose four diverse patches, and asks a local **Qwen3-VL-2B-Instruct** visual question. It also compares four-patch and focused single-patch Qwen inputs.

This is an exploratory pipeline check, **not** a diagnostic system or an accuracy benchmark. The question was chosen after inspecting the candidate patches. GPT API and Jetson Nano were not used. The final VLM is called for every Qwen-enabled run; the local stage selects what to send.

![Recorded WSI pipeline](examples/pipeline.png)

## Reproduce the experiment

Tested on Linux x86-64 with Python 3.11. The recorded run used a CPU workstation. An NVIDIA GPU can accelerate Qwen if a compatible PyTorch build is installed. Qwen's model files need several GB of disk space and additional memory at inference time.

```bash
# From a clone of this repository:
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# CPU reference install. For CUDA, install the appropriate PyTorch build instead.
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt

# Download the public 170 MB slide and ~87 MB Kaiko weights first.
python download_assets.py --slide --kaiko

# Fast pipeline check without Qwen.
python wsi_demo.py --skip-qwen
python verify_reference.py outputs/run/report.json

# Download Qwen separately; this is the large download.
python download_assets.py --qwen
python wsi_demo.py --output outputs/qwen_run
python verify_reference.py outputs/qwen_run/report.json
```

`download_assets.py --all` downloads all three assets. It pins both model repository revisions, verifies the slide and Kaiko SHA-256 values, and puts them under ignored `data/` and `models/` directories. These assets are **not** committed to Git. `wsi_demo.py` loads from local files and does not silently download at runtime. `--slide`, `--kaiko-weights`, and `--qwen-model` can point to existing local copies; `--threads` sets CPU threads.

If OpenSlide cannot load on your platform, follow the [OpenSlide Python installation guide](https://openslide.org/api/python/). The pinned `openslide-bin` wheel supplies the native library on supported platforms.

## What the script does

1. Opens the public [CMU-1 Aperio SVS](https://openslide.cs.cmu.edu/download/openslide-testdata/Aperio/CMU-1.svs) with OpenSlide. Level 0 is **46,000 × 32,914** pixels. The full slide is never loaded as one image.
2. Generates a 1,200-pixel overview. An HSV mask (`S > 35`, `V < 250`) with 3 × 3 opening and 5 × 5 closing marks tissue. Connected components with at least 1,000 overview pixels form tissue fragments.
3. Scores a virtual grid of **1,485** 1,024 × 1,024 level-0 positions using only the overview mask. It spatially shortlists eight tissue-rich positions per fragment and decodes **32** patches on this slide.
4. Resizes the 32 patches to 224 × 224, encodes them with [Kaiko ViT-S/16](https://huggingface.co/1aurent/vit_small_patch16_224.kaiko_ai_towards_large_pathology_fms), and selects one patch per fragment. It checks all 4,096 combinations and maximizes the sum of pairwise cosine distances. This is a **training-free diversity heuristic**, not a learned pathology importance score.
5. Sends four 384 × 384 patches to [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct). It then asks the same question using the most color-rich selected patch alone and a 384 × 384 crop of that patch. The crop is chosen by a simple HSV green/turquoise color proxy; that color is not labeled as cancer or an artifact.

The fixed question is: “Is there a clearly visible green or turquoise area in the supplied microscopy image or images?” The full prompt in `wsi_demo.py` asks for a Yes/No answer based only on visible color.

## Recorded single-slide result

| Qwen input | Recorded answer |
| --- | --- |
| Four coverage-selected patches | No |
| Four Kaiko-diversity patches (IDs 7, 14, 20, 25) | No |
| Candidate 20 alone | Yes |
| Focused 384 × 384 crop of candidate 20 | Yes |

The four-patch Kaiko input included candidate 20, which visibly contains a green/turquoise area. Its “No” answer shows that selection alone did not ensure Qwen noticed the region. The single-patch and crop responses were “Yes.” This is one visually inspected slide, not an estimate of general performance. The stored [reference report](examples/reference_report.json) contains indices, input token counts, responses, coordinates, and workstation timings. Generated outputs include `overview.jpg`, `tissue_mask.png`, `comparison.png`, `selection_map.png`, `focused_region.png`, Qwen input JPEGs, and `report.json`.

## Repository layout

```text
wsi_demo.py            Complete WSI experiment; --skip-qwen is the quick check
wsi_core.py            Tissue mask, grid, Kaiko encoding, diversity selection
qwen_local.py           Local Qwen model loader
download_assets.py      Pinned slide and model downloads
verify_reference.py     Compare new results with the recorded run
examples/               Small recorded report and presentation pipeline figure
requirements.txt        Python dependencies except PyTorch
```

The code was extracted from the earlier course prototype into a WSI-only package. `examples/reference_report.json` describes the **recorded** run; rerunning can change timings and Qwen wording. No slide, model weights, generated patch set, older photo/video experiments, or third-party vendored code is included.

### Source and model terms

The [Kaiko model card](https://huggingface.co/1aurent/vit_small_patch16_224.kaiko_ai_towards_large_pathology_fms) marks its weights `kaiko-non-commercial`; the [Qwen model card](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) marks its weights Apache 2.0. The downloaded slide and models remain with their original providers. This repository does not redistribute them. No clinical ground truth was used.
