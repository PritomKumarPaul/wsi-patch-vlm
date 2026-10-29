"""Load Qwen3-VL-2B-Instruct from local files for WSI visual questions."""

from pathlib import Path

import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration


class QwenVerifier:
    name = "Qwen3-VL-2B-Instruct"

    def __init__(self, model_path):
        model_path = Path(model_path)
        if not (model_path / "config.json").is_file():
            raise FileNotFoundError(
                f"Qwen model missing: {model_path}. Run download_assets.py --qwen"
            )
        self.processor = AutoProcessor.from_pretrained(
            model_path, local_files_only=True
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        # FP32 is faster than emulated BF16 on the CPU used for the reference run.
        dtype = "auto" if device == "cuda" else torch.float32
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path, local_files_only=True, dtype=dtype,
            device_map=device, low_cpu_mem_usage=True,
        ).eval()
