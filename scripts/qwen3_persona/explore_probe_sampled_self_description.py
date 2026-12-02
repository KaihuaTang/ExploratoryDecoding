"""
Ask each SAMPLED soft-prompt persona (from explore_sampling.py) to introduce itself.

Mirrors explore_training.py's self-introduction probe: we splice each sampled
cat([begin, style, end]) soft prompt into its saved persona system prompt and greedy-decode
the answer to SELF_DESCRIPTION_QUESTION. The sampled styles were never trained on the
self-introduction anchor (unlike explore_training's personas), so this reveals what identity,
if any, the high-temperature-sampled style actually decodes to.

Usage:
    conda activate vlm
    python probe_sampled_self_description.py --device 1 \
        --soft_prompts_dir _history_persona/_test/explore_sampling_persona_t1p095k100/soft_prompts
"""

import os
import sys
import glob
import json
import argparse

import torch

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from models.qwen3_engine import Qwen3Inference, SOFT_PROMPT_MARKER
from explore_training import SELF_DESCRIPTION_QUESTION, SYSTEM_PROMPT_TEMPLATE, MODEL_NAME, THINKING_MODE


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, default=1, help="CUDA device id (avoid GPU0 squatters)")
    p.add_argument("--soft_prompts_dir", type=str,
                   default="_history_persona/_test/explore_sampling_persona_t1p095k100/soft_prompts",
                   help="Directory of sample_XXX.pt files written by explore_sampling.py")
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--out", type=str, default=None,
                   help="Where to write the JSON results (default: <dir>/self_description_probe.json)")
    return p.parse_args()


def main():
    args = parse_args()
    sp_dir = os.path.join(_PROJECT_ROOT, args.soft_prompts_dir) \
        if not os.path.isabs(args.soft_prompts_dir) else args.soft_prompts_dir
    files = sorted(glob.glob(os.path.join(sp_dir, "sample_*.pt")))
    if not files:
        raise SystemExit(f"No sample_*.pt found in {sp_dir}")
    out_path = args.out or os.path.join(sp_dir, "self_description_probe.json")

    print("=" * 78)
    print("Self-introduction probe of SAMPLED soft-prompt personas")
    print("=" * 78)
    print(f"  Soft prompts dir : {sp_dir}")
    print(f"  Samples          : {len(files)}")
    print(f"  Question         : {SELF_DESCRIPTION_QUESTION}")
    print(f"  Decoding         : greedy (do_sample=False), thinking_mode={THINKING_MODE}")
    print("=" * 78)

    device = f"cuda:{args.device}"
    print(f"[Main] Loading frozen Qwen3-8B on {device} ...")
    engine = Qwen3Inference(model_name=MODEL_NAME, device=device)
    engine.model.requires_grad_(False)
    engine.model.eval()
    print("[Main] Model loaded.\n")

    results = []
    for f in files:
        ckpt = torch.load(f, map_location="cpu")
        soft = ckpt["soft_prompt"]
        system_prompt = ckpt.get("system_prompt_template") or SYSTEM_PROMPT_TEMPLATE
        if SOFT_PROMPT_MARKER not in system_prompt:
            raise ValueError(f"{f}: system_prompt_template missing {SOFT_PROMPT_MARKER!r}")
        origin = ckpt.get("origin", "?")
        nearest = ckpt.get("nearest_original", {})

        gen = engine.generate(
            prompt=SELF_DESCRIPTION_QUESTION, system_prompt=system_prompt,
            thinking_mode=THINKING_MODE, do_sample=False,
            max_new_tokens=args.max_new_tokens, soft_prompt_embeds=soft,
        )
        answer = gen["content"].strip()

        nm = ""
        if isinstance(nearest, dict) and nearest:
            nm = f"  [nearest orig: {nearest.get('style', '?')} @ d={nearest.get('dist', '?')}]"
        print("-" * 78)
        print(f"{os.path.basename(f)}  <=  {origin}{nm}")
        print(f"  -> {answer}")

        results.append({
            "file": os.path.basename(f),
            "origin": origin,
            "nearest_original": nearest,
            "provenance": ckpt.get("provenance", {}),
            "self_introduction": answer,
        })

    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({
            "question": SELF_DESCRIPTION_QUESTION,
            "soft_prompts_dir": sp_dir,
            "thinking_mode": THINKING_MODE,
            "do_sample": False,
            "results": results,
        }, fh, ensure_ascii=False, indent=2)
    print("-" * 78)
    print(f"[Main] Wrote {len(results)} introductions -> {out_path}")


if __name__ == "__main__":
    main()
