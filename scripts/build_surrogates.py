"""Build the reusable Qwen3-8B text bank consumed by every ExpEnhance target."""

import argparse
import importlib
import json
from pathlib import Path

from scripts.exploration import (
    NEIGHBORS, PCA_DIM, POOL_MULTIPLIER, QUALITY_KEEP, surrogate_path,
)


def build(args):
    from models.paper_config import QWEN_MODEL
    from models.qwen3_engine import Qwen3Inference

    task_module = f"scripts.qwen3_{args.task}"
    sampling = importlib.import_module(f"{task_module}.explore_sampling")
    training = importlib.import_module(f"{task_module}.explore_training")
    root = Path(__file__).resolve().parents[1]
    history = root / f"_history_qwen3_{args.task}"
    source = history / (args.source_folder or sampling.SOURCE_FOLDER)
    output = Path(args.output_dir) if args.output_dir else Path(surrogate_path(root, args.task)).parents[1]

    records, anchors, prefix, suffix, tokens, width, template = sampling.load_source_styles(source)
    labels = [r["label"] for r in records]
    size = args.pool_size
    candidates, origins, info = sampling.sample_candidates(
        anchors, labels, "mixed_smote", size * POOL_MULTIPLIER, 1.0, args.seed, k=NEIGHBORS)
    survivors = sampling.quality_topk_indices(candidates, anchors, round(len(candidates) * QUALITY_KEEP),
                                     pca_dim=PCA_DIM, seed=args.seed)
    selected = sampling.farthest_point_select(candidates[survivors], anchors, size, seed=args.seed)
    ids = [survivors[i] for i in selected]
    vectors = candidates[ids]
    provenance = [origins[i] for i in ids]
    nearest = sampling.nearest_original_styles(vectors, anchors, labels)
    info.update(pool_multiplier=POOL_MULTIPLIER, quality_keep=QUALITY_KEEP, pca_dim=PCA_DIM)
    paths = sampling.save_sampled_prompts(output, vectors, prefix, suffix, provenance, nearest,
                                          tokens, width, info, str(source), records, template)

    engine = Qwen3Inference(model_name=QWEN_MODEL, device=f"cuda:{args.device}")
    engine.model.eval()
    if args.task == "persona":
        probe = dict(prompt=training.SELF_DESCRIPTION_QUESTION, system_prompt=template)
    else:
        probe = dict(prompt=template.replace("{user_prompt}", training.STYLE_PROBE_QUESTION))
    descriptions = []
    for i, path in enumerate(paths):
        soft = Qwen3Inference.load_soft_prompt(path)["soft_prompt"]
        response = engine.generate(**probe, soft_prompt_embeds=soft, thinking_mode=False,
                                   do_sample=False, max_new_tokens=128)
        text = " ".join(response["content"].split())
        if not text:
            raise ValueError(f"Empty surrogate for {path}")
        descriptions.append({"pool_index": i, "soft_prompt": Path(path).name,
                             "origin": provenance[i], "self_description": text})
    dest = output / "soft_prompts" / "self_descriptions.json"
    temporary = dest.with_suffix(".tmp")
    temporary.write_text(json.dumps(descriptions, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(dest)
    print(f"Wrote {len(descriptions)} surrogates to {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["persona", "design", "poster"], required=True)
    parser.add_argument("--device", type=int, default=0, help="CUDA device of the Qwen3 explorer")
    parser.add_argument("--pool_size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--source_folder", help="Qwen3 training directory (absolute or relative to task history)")
    parser.add_argument("--output_dir", help="Directory to receive soft_prompts/ and self_descriptions.json")
    args = parser.parse_args()
    if args.pool_size < 1:
        parser.error("--pool_size must be at least one")
    build(args)
