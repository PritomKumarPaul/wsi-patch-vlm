#!/usr/bin/env python3
"""Compare a fresh CMU-1 run with the recorded demonstration, excluding timings."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SELECTION_KEYS = (
    "slide_dimensions", "virtual_grid", "fragments",
    "decoded_and_encoded_candidates", "coverage_indices", "diversity_indices",
    "diversity_score", "focused_candidate_index",
    "focused_crop_xywh_in_candidate", "green_fractions_32",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    actual = json.loads(args.report.read_text())
    reference = json.loads((ROOT / "examples/reference_report.json").read_text())
    failed = [key for key in SELECTION_KEYS if actual.get(key) != reference.get(key)]
    if failed:
        raise SystemExit(f"Selection differs in: {', '.join(failed)}")
    print("WSI and Kaiko selection matches the reference run.")
    if actual.get("qwen_answers"):
        for key in ("coverage", "diversity", "candidate_full", "focused_crop"):
            got = actual["qwen_answers"][key]["answer"].strip().lower()
            expected = reference["qwen_answers"][key]["answer"].strip().lower()
            # Generation wording can vary; compare the recorded Yes/No decision.
            if got.split(maxsplit=1)[0].rstrip(",.;:") != expected.split(maxsplit=1)[0].rstrip(",.;:"):
                failed.append(f"Qwen {key}")
        if failed:
            raise SystemExit("Qwen decisions differ in: " + ", ".join(failed))
        print("Qwen Yes/No decisions match the reference run.")
    else:
        print("Qwen was skipped; no answer comparison was made.")


if __name__ == "__main__":
    main()
