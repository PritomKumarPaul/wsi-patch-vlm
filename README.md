# WSI patch selection and local VLM demo

**Current CAMELYON16 direction:** use CONCH-Z to rank tissue patches, send the
top four from each slide to a visual model, and compare its zero-shot YES/NO
answer with the provided tumor mask. We are no longer targeting Jetson Nano.
The local stage should still be reasonably fast and compute-efficient.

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
download_camelyon16_subset.py  Bounded annotated CAMELYON16 subset downloader
prompts_camelyon16.json        Paired tumor/normal CONCH-Z prompt templates
verify_reference.py     Compare new results with the recorded run
examples/               Small recorded report and presentation pipeline figure
examples/camelyon16_subset_manifest.json  Exact 20-slide public file list and MD5s
camelyon16_sanity_check.ipynb  Executed slide, mask, and patch visualization
requirements.txt        Python dependencies except PyTorch
```

The code was extracted from the earlier course prototype into a WSI-only package. `examples/reference_report.json` describes the **recorded** run; rerunning can change timings and Qwen wording. No slide, model weights, generated patch set, older photo/video experiments, or third-party vendored code is included.

## CAMELYON16 annotated subset

`download_camelyon16_subset.py` uses the [public CAMELYON AWS mirror](https://registry.opendata.aws/camelyon/). It chooses the **10 smallest normal and 10 smallest fully annotated tumor training slides** that have matching mask TIFFs; tumor slides must also have an XML annotation. The source README's list of incompletely annotated tumor slides is excluded. This is a small *pipeline-development* subset selected for download size, not a representative accuracy test set. The current plan is about **20.433 GB**, and the command below imposes a **30 GB cap**. It downloads files one at a time, checks source MD5 values, resumes `.part` files with HTTP byte ranges, and retains partial data when stopped.

```bash
DATA=/net/dsp/yyan7_vlm3d/vlm3d-challenge2026/camelyon16_subset_ppaul11
# Copy the recorded file list to reproduce this exact 20-slide selection.
mkdir -p "$DATA"
cp examples/camelyon16_subset_manifest.json "$DATA/manifest.json"
python3 download_camelyon16_subset.py --dest "$DATA" --plan --max-gb 30
python3 download_camelyon16_subset.py --dest "$DATA" --download --max-gb 30

# In another terminal:
python3 download_camelyon16_subset.py --dest "$DATA" --status --max-gb 30
python3 download_camelyon16_subset.py --dest "$DATA" --stop --max-gb 30

# Repeating --download removes the stop marker and resumes partial files.
python3 download_camelyon16_subset.py --dest "$DATA" --download --max-gb 30
python3 download_camelyon16_subset.py --dest "$DATA" --verify --max-gb 30
```

The `manifest.json` records every selected file, size, and expected MD5. If no manifest is copied, `--plan` queries the current public bucket and selects the smallest eligible slides again. `--status` is a quick size check; `--verify` reads all completed files and checks hashes. The download location is outside this Git repository. The mirror's [README](https://camelyon-dataset.s3.us-west-2.amazonaws.com/CAMELYON16/README.md) says masks use value **2** for tumor and **1** for normal tissue; its [license file](https://camelyon-dataset.s3.us-west-2.amazonaws.com/CAMELYON16/license.txt) states CC0.

### Visual sanity check notebook

Open `camelyon16_sanity_check.ipynb` in JupyterLab or VS Code and select a Python kernel with the packages in `requirements.txt`. If needed, register that environment with `python -m pip install ipykernel` and `python -m ipykernel install --user --name wsi_vlm_clean --display-name "Python (WSI VLM)"`. The notebook defaults to the shared `DATA` path above; set `CAMELYON16_DATA` before launching Jupyter to point elsewhere.

The notebook already contains outputs from `normal_108` and `tumor_091`. On rerun it picks the first completed slide of each class, opens matching TIFF masks, displays the lowest pyramid level, and shows a native-resolution patch centered on a real XML tumor contour. It only reads a small overview and patch, never the full gigapixel image. The red overlay is the source mask label 2. For quantitative evaluation, use native level-0 mask pixels; thumbnail resizing can create intermediate values.

`camelyon_conchz_pilot.py` performs a small training-free ranking check with [CONCH-Z](https://huggingface.co/MahmoodLab/CONCH-Z). The access gate must be accepted by each user. `prompts_camelyon16.json` supplies paired tumor/normal prompts. The current `wsi_demo.py` is the earlier CMU-1 pipeline and does not evaluate CAMELYON16 masks.

### CONCH-Z patch ranking pilot

After downloading the gated model outside Git, run from this directory:

```bash
hf download MahmoodLab/CONCH-Z \
  --revision 60211fced9c25a014494e248eedb6a6be80109f7 \
  --local-dir /net/dsp/yyan7_vlm3d/vlm3d-challenge2026/conch_z_ppaul11
python camelyon_conchz_pilot.py \
  --data /net/dsp/yyan7_vlm3d/vlm3d-challenge2026/camelyon16_subset_ppaul11 \
  --model /net/dsp/yyan7_vlm3d/vlm3d-challenge2026/conch_z_ppaul11 \
  --slides normal_108 tumor_091 --candidates 128 --top-k 8 --device cuda:0
```

The script makes a 1,024-pixel level-0 grid, filters positions using an HSV and morphology thumbnail mask, and takes a fixed spatially spread shortlist. CONCH-Z encodes the shortlisted RGB patches with its official 448-pixel transform and the paired text prompts. It ranks by tumor-class cosine similarity minus normal-class cosine similarity, then reads the provided **native level-0** masks to count tumor-overlapping candidates and selected patches. A fixed-seed random top-K sample and the random expectation provide simple checks. The JSON report records all candidate coordinates, scores, and mask overlap; JPEGs show the selected real patches. Output goes to the ignored `outputs/camelyon_conchz_pilot/` directory.

The shortlist can miss a small tumor, so the report distinguishes candidate recall from ranking quality. Scores are uncalibrated similarity margins; a normal slide has no positive tumor mask and the mask cannot establish whether any high-ranking patch would be a false clinical diagnosis. The recorded two-pair results and selected patch montages are in [`examples/conchz_pilot/`](examples/conchz_pilot/README.md). This tiny size-selected subset is for pipeline development, not an accuracy claim. GPT and Nano are outside this pilot.

For an executed, visual walkthrough of the full local stage, open [`camelyon_conchz_walkthrough.ipynb`](camelyon_conchz_walkthrough.ipynb) with the `wsi_vlm_clean` kernel. It shows real normal/tumor slide overviews, level-0 zooms and masks, HSV tissue filtering, the virtual grid and spatial shortlist, every prompt, CONCH-Z scoring, native-mask hit counts, selected patch galleries, and an overview map that separates ranking misses from areas outside the shortlist. It does not call Qwen or GPT. The notebook defaults to the shared dataset/model paths above; set `CAMELYON16_DATA` and `CONCHZ_MODEL_DIR` to use other locations. Run Jupyter from this repository directory so it can import `camelyon_conchz_pilot.py` and find the prompt JSON.

### Top-4 Qwen and INT8 follow-up

The original bounded download completed all **20 planned slides** (10 normal, 10 tumor; 20.433 GB). With the same fixed CONCH-Z ranking procedure, top 4 included a tumor-mask-overlapping patch on all 10 tumor slides in this exploratory subset; top 8 did likewise. Top 4 covered only a median **5.5%** of tumor-mask area in a low-resolution overview, so a slide hit does not imply full lesion coverage. Reducing the local candidate budget to 64 or 32 would have missed two or five tumor slides, respectively. Local Qwen3-VL-2B-Instruct answered the top-4 yes/no question correctly on 8/10 tumor sets and 5/10 normal sets. A training-free INT8 weight-storage reference for CONCH-Z's vision Linear layers kept the same top-four set on 19/20 slides and the same tumor-mask hit counts on 20/20; it is not an optimized deployment benchmark.

The reproducible scripts are `qwen_top4_camelyon.py`, `summarize_camelyon_topk.py`, `sweep_camelyon_budget.py`, `conchz_int8_fidelity.py`, and `plot_top4_summary.py`. Exact reports, selected input montages, commands, and limitations are in [`examples/top4_qwen_int8/`](examples/top4_qwen_int8/README.md). Qwen used the original FP32 CONCH-Z top-four selections. The INT8 ranking-fidelity test was separate; Qwen was not rerun on INT8-selected patches.

### Swap Qwen for GPT on the same four patches

`gpt_top4_camelyon.py` reads the same recorded FP32 CONCH-Z rankings used for
the 20-slide Qwen test. For each slide it reconstructs four 1,024 × 1,024
level-0 patches, resizes each to 512 × 512 with `cv2.INTER_AREA`, and sends
the four separate PNGs in one Responses API request. It asks the same
zero-shot classification question as Qwen, but now instructs GPT to return
**exactly YES or NO, without a reason**, and sets the API's minimum
16-token output cap. It sends neither
the mask, slide class, score, nor filename. The mask is read from the recorded
ranking report only to evaluate the answer afterward. The script defaults to
one normal and one tumor slide so a first run is just two API requests.

Use the existing `vlm_clean` environment on this machine; it already has
OpenSlide, OpenCV, Pillow, and the OpenAI Python SDK:

```bash
cd '/home/ppaul11/computer vision/wsi-patch-vlm'
conda activate vlm_clean

# Prepare the actual images and report without a key, network request, or cost.
python gpt_top4_camelyon.py --slides normal_004 tumor_081 --dry-run

# In your own interactive SSH terminal, make exactly two API requests.
# Python asks for the key with hidden input after preparing the images.
python gpt_top4_camelyon.py --slides normal_004 tumor_081

# Later, to compare all 20 recorded slide sets (18 more requests after this pilot):
python gpt_top4_camelyon.py --all
```

The default API model is `gpt-5.4-mini`; use `--model` to choose another
image-capable model available to your account. Input images, source report
hashes, the exact question, raw responses, parsed answers, usage tokens, and
mask-based agreement are written under ignored `outputs/gpt_top4_camelyon/`.
Matching completed slide results are reused on later runs, so `--all` after
the two-slide pilot requests only the remaining slides. Use a different
`--output` directory if you want to repeat requests or compare models.
The first two saved GPT answers used the older prompt that requested a short
reason; their individual `question_sent` fields record that. New requests use
the YES/NO-only prompt, also recorded per slide.
The script reads the key via a hidden terminal prompt, holds it in the Python
process only, and does not put it in command arguments, environment variables,
the report, or Git. Run the command yourself in an interactive terminal;
there is no need to show the key in chat. The 20 recorded GPT results are saved
locally under ignored `outputs/`; they remain an exploratory small-subset check.

For billing, the local `report.json` records response token usage, including
cached-input and reasoning-output token counts when the API returns them. A
local estimate uses the [published model rates](https://developers.openai.com/api/docs/models/gpt-5.4-mini),
but the [OpenAI Platform Usage dashboard](https://platform.openai.com/settings/organization/usage)
is where the API account's recorded costs appear. Select the correct
organization, project, and date range there. The 20-call run used 25,844
input and 176 output tokens, an estimated $0.020175 at the listed standard
rates. Credits or account-specific pricing can change what is charged.
Those calls spent most of their estimated cost on input tokens from the four
images, so shorter answers give a modest saving while preserving the images.

### Cached features and an exploratory no-call threshold

`cache_conchz_top4_features.py` caches the FP32 CONCH-Z embeddings of the 80
previously selected patches locally. The cache is about 234 KB compressed and
reproduces their archived score margins. The
[`distribution figure`](examples/top4_gate/margin_distribution.png) extends the
notebook's ranked-score plot to all 20 slides. A zero-margin rule would have
answered nine slide sets NO locally, leaving 11 GPT calls and no skipped tumor
slide in this retrospective sample. The complete method, threshold sweep,
near-boundary figure, and limitations are in
[`examples/top4_gate/`](examples/top4_gate/README.md). A new slide still needs
local CONCH-Z inference, and the gate needs independent-slide validation.

### Getting CONCH-Z access

1. Sign in to a personal [Hugging Face account](https://huggingface.co/login).
2. Open [MahmoodLab/CONCH-Z](https://huggingface.co/MahmoodLab/CONCH-Z) **in your browser**. Read its CC-BY-NC-ND 4.0 research terms, fill any required fields, and click the access-request/agree button. Hugging Face requires the gated-model request to be made in the browser. If approval is manual, wait until the model page says you have access.
3. Run `hf auth whoami` in the project environment. If it shows the same account that received access, no new login is needed. Otherwise, create a personal **read** token in [Hugging Face token settings](https://huggingface.co/settings/tokens), run `hf auth login`, and confirm with `hf auth whoami`. Do not put the token in the notebook or Git repository.
4. After access is granted, download the model outside Git: `hf download MahmoodLab/CONCH-Z --local-dir /path/to/conch_z`. The [official quickstart](https://github.com/mahmoodlab/LIMIT#loading-the-model) uses `AutoModel.from_pretrained(..., trust_remote_code=True)`, `model.eval_transform` for 448 × 448 patches, and `model.encode_image`/`model.encode_text` for comparable embeddings. This model is for the workstation experiment; its 418M parameters motivate the separate efficiency work.

### Source and model terms

The [Kaiko model card](https://huggingface.co/1aurent/vit_small_patch16_224.kaiko_ai_towards_large_pathology_fms) marks its weights `kaiko-non-commercial`; the [Qwen model card](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) marks its weights Apache 2.0. The downloaded slide and models remain with their original providers. This repository does not redistribute them. The original CMU-1 experiment had no clinical ground truth; the later CAMELYON16 ranking checks use provided masks for exploratory evaluation.
