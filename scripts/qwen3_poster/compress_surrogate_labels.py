#!/usr/bin/env python
"""Compress the 100 zero-shot explored-style self-descriptions into short labels.

Purpose (F-group residual attribution, 2026-07-10): the mixed-pool AdCreate
ExpEnhance run showed a small distinct_10 deficit (~-0.5) vs curated-only.
Curated labels average ~14 chars while zero-shot surrogates average ~313 chars
with heavy trope overlap ("tone"/"imagery"/"metaphor"). This script asks the
local Qwen3-8B to compress each surrogate description into a <=12-word label
(same language), producing a pool that is format-matched to the curated labels.
Rerunning the mixed pselect with the SHORT pool separates hypothesis (ii)
"length/format drives the deficit" from (iii) "trope homogeneity drives it".

Output: <pool_dir>/self_descriptions_short.json — same record format
({pool_index, soft_prompt, origin, self_description}) so it drops into
--softprompt_styles_json unchanged.

Usage:
    python scripts/qwen3_poster/compress_surrogate_labels.py \
        --pool_json <...>/pool/soft_prompts/self_descriptions.json --device 0
"""
import argparse
import json
import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

MODEL_NAME = "/home/kaihua/checkpoints/Qwen3-8B"

PROMPT = (
    "Compress the following advertising-copy style description into ONE concise "
    "style label of at most 12 words, in the same language as the description. "
    "Keep the label specific and evocative (like a named creative device), not "
    "a generic word such as 'poetic'. Output ONLY the label, nothing else.\n\n"
    "Style description: {desc}"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool_json", required=True)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--max_new_tokens", type=int, default=48)
    ap.add_argument("--out", default=None,
                    help="default: self_descriptions_short.json next to the input")
    args = ap.parse_args()

    records = json.load(open(args.pool_json))
    out_path = args.out or os.path.join(
        os.path.dirname(args.pool_json), "self_descriptions_short.json")

    from models.qwen3_engine import Qwen3Inference
    engine = Qwen3Inference(model_name=MODEL_NAME, device=f"cuda:{args.device}")

    out = []
    for i, r in enumerate(records):
        desc = (r.get("self_description") or "").strip()
        if not desc:
            continue
        res = engine.generate(prompt=PROMPT.format(desc=desc), thinking_mode=False,
                              do_sample=False, max_new_tokens=args.max_new_tokens)
        label = (res.get("content") or "").strip().strip('"').strip()
        # fall back to a hard truncation if the model rambles
        if not label or len(label.split()) > 24 or len(label) > 120:
            label = desc[:60]
        out.append({**r, "self_description": label, "self_description_long": desc})
        print(f"[{i+1}/{len(records)}] {label}")

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(out)} short labels to {out_path}")


if __name__ == "__main__":
    main()
