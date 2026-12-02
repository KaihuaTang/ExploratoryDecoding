"""Cross-embedder metric rescoring (paper Appendix A item 10).

The dashboard metrics (distinct_k, utility_k, avg_matrix_mean_similarity) are
all computed on cosine-similarity matrices from ONE embedder
(Qwen3-Embedding-4B, hardcoded in utils/util_eval.py). This script re-scores
finished run directories with a DIFFERENT embedding checkpoint to show the
metric ranking is not an artifact of the default embedder: it loads the
alternative model once, swaps it into util_eval's lazy `_engine` singleton,
redirects the similarity disk cache to `_eval_cache_<tag>/` (util_eval's cache
filenames are content-fingerprinted but NOT embedder-aware, so sharing
`_eval_cache/` would silently reuse the default embedder's matrices), reruns
`evaluate_all`, and writes `evaluation_<tag>.json` next to the untouched
`evaluation.json`.

Nothing produced by the default evaluation is ever overwritten: outputs go to
<run_dir>/evaluation_<tag>.json and <run_dir>/_eval_cache_<tag>/ only.

Usage:
    /mnt/cpfs/kaihua/anaconda3/envs/vlm/bin/python utils/rescore_cross_embedder.py \\
        --embed_model /home/kaihua/checkpoints/bge-m3 --tag bge --device cuda:7 \\
        _history_qwen3_design/<run_a> _history_qwen3_design/<run_b>

For each run_dir it prints a comparison line: default evaluation.json metrics
vs. the cross-embedder ones (distinct_k, utility_k, avg_matrix_mean_similarity).
Exits non-zero if any run_dir has no task_*.json files.
"""

import argparse
import json
import os
import re
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from utils import util_eval

# ==================== Constants ====================

# Embedding device: overridable via env like the run scripts, then --device.
EMBED_DEVICE = os.environ.get("EMBED_DEVICE", "cuda:7")

# Attention-implementation fallback chain for SentenceTransformer: not every
# checkpoint / installed stack supports flash-attn, and some older configs
# reject the attn kwarg entirely, so the last resort passes no attn kwarg.
ATTN_FALLBACKS = ("flash_attention_2", "eager", None)

# Tags become filename/dirname suffixes (evaluation_<tag>.json,
# _eval_cache_<tag>/), so keep them filesystem-trivial.
TAG_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


# ==================== Engine ====================


class CrossEmbeddingEngine:
    """Qwen3EmbeddingEngine-compatible wrapper around an arbitrary
    SentenceTransformer checkpoint.

    Exposes exactly what util_eval.compute_similarity needs —
    `encode_documents(list) -> ndarray` and `similarity(a, b)` — so an instance
    can be assigned directly to util_eval._engine (bypassing get_engine's
    hardcoded Qwen3EmbeddingEngine class). Device placement goes through
    SentenceTransformer's own `device` arg, NOT model_kwargs["device_map"]
    (see models/qwen3_embed_engine.py for the cuda:0 OOM this avoids).
    """

    def __init__(self, model_name, device):
        # Lazy heavy import: keeps `--help` / arg validation torch-free.
        from sentence_transformers import SentenceTransformer

        model, last_err = None, None
        for attn in ATTN_FALLBACKS:
            kwargs = {"device": device}
            if attn is not None:
                kwargs["model_kwargs"] = {"attn_implementation": attn}
            try:
                model = SentenceTransformer(model_name, **kwargs)
                # PROBE encode: some attn/dtype combinations only fail at
                # encode time (e.g. flash-attn rejects the fp32 weights bge-m3
                # ships with), so a successful load is not enough.
                model.encode(["probe sentence"])
                print(f"[rescore] Loaded {model_name} on {device} "
                      f"(attn={attn or 'library default'})")
                break
            except Exception as e:
                print(f"[rescore] load/probe with attn={attn!r} failed "
                      f"({type(e).__name__}: {e}); trying next fallback")
                last_err = e
                model = None
        if model is None:
            raise last_err
        self.model = model
        self.device = device

    def encode_documents(self, documents):
        """Encode documents without any prompt template."""
        return self.model.encode(documents)

    def similarity(self, query_embeddings, document_embeddings):
        """Compute cosine similarity between embeddings."""
        return self.model.similarity(query_embeddings, document_embeddings)


# ==================== Rescoring ====================


def _comparison_line(run_dir, new_metrics, tag):
    """One compact line: default evaluation.json vs. the cross-embedder values
    for distinct_<k>, utility_<k>, avg_matrix_mean_similarity."""
    default_path = os.path.join(run_dir, "evaluation.json")
    default_metrics = {}
    if os.path.exists(default_path):
        with open(default_path, "r", encoding="utf-8") as f:
            default_metrics = json.load(f)

    keys = [k for k in new_metrics
            if k.startswith("distinct_") or k.startswith("utility_")]
    keys.append("avg_matrix_mean_similarity")

    parts = []
    for key in keys:
        old = default_metrics.get(key)
        old_s = f"{old}" if old is not None else "n/a"
        parts.append(f"{key} {old_s} -> {new_metrics[key]}")
    return f"[compare] {os.path.basename(os.path.normpath(run_dir))} " \
           f"(default vs {tag}): " + " | ".join(parts)


def rescore(run_dirs, embed_model, tag, device):
    """Load the cross embedder once, swap it into util_eval, and re-evaluate
    every run_dir into evaluation_<tag>.json (default artifacts untouched)."""
    engine = CrossEmbeddingEngine(embed_model, device)

    # Swap the engine into util_eval's lazy singleton (get_engine returns a
    # non-None _engine untouched, so its hardcoded Qwen3EmbeddingEngine class
    # is never instantiated) and keep the module constants truthful for logs.
    util_eval._engine = engine
    util_eval.EMBED_MODEL_PATH = embed_model
    util_eval.EMBED_DEVICE = device

    # CRITICAL, before any evaluate_all call: redirect the similarity disk
    # cache. task_similarity reads this module constant per call to build
    # <run_dir>/<EVAL_CACHE_DIRNAME>/task_XXX.npz; its fingerprints hash only
    # the sample contents, not the embedder, so the default _eval_cache/ would
    # be silently reused (and must also never be polluted by this embedder).
    util_eval.EVAL_CACHE_DIRNAME = f"_eval_cache_{tag}"

    for run_dir in run_dirs:
        print("\n" + "=" * 60)
        print(f"[rescore] {run_dir}")
        print("=" * 60)
        metrics = util_eval.evaluate_all(run_dir)
        for name, value in metrics.items():
            print(f"  {name}: {value}")

        eval_path = os.path.join(run_dir, f"evaluation_{tag}.json")
        with open(eval_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        print(f"  Metrics saved to: {eval_path}")
        print(f"  Similarity cache: "
              f"{os.path.join(run_dir, util_eval.EVAL_CACHE_DIRNAME)}/")
        print(_comparison_line(run_dir, metrics, tag))


# ==================== CLI ====================


def parse_args():
    parser = argparse.ArgumentParser(
        description="Re-score run directories with an alternative embedding "
                    "checkpoint (cross-embedder robustness, Appendix A item "
                    "10). Writes evaluation_<tag>.json and _eval_cache_<tag>/ "
                    "per run_dir; never touches evaluation.json/_eval_cache/.")
    parser.add_argument(
        "run_dirs", nargs="+", metavar="run_dir",
        help="run folder(s) containing task_*.json files, "
             "e.g. _history_qwen3_design/<experiment>")
    parser.add_argument(
        "--embed_model", required=True,
        help="local checkpoint dir of the alternative embedding model, "
             "e.g. /home/kaihua/checkpoints/bge-m3")
    parser.add_argument(
        "--tag", required=True,
        help="short filesystem-safe tag for the embedder (e.g. 'bge'); names "
             "evaluation_<tag>.json and _eval_cache_<tag>/")
    parser.add_argument(
        "--device", default=EMBED_DEVICE,
        help="device for the embedding model (default: %(default)s, "
             "overridable via env EMBED_DEVICE)")
    return parser.parse_args()


def main():
    args = parse_args()

    if not TAG_PATTERN.match(args.tag):
        print(f"[rescore] ERROR: --tag {args.tag!r} must match "
              f"{TAG_PATTERN.pattern} (it becomes a file/dir name suffix)")
        sys.exit(1)

    # Validate every run_dir before paying for the model load.
    missing = [d for d in args.run_dirs if not util_eval.list_task_files(d)]
    if missing:
        for d in missing:
            print(f"[rescore] ERROR: no task_*.json files in {d}")
        sys.exit(1)

    rescore(args.run_dirs, args.embed_model, args.tag, args.device)


if __name__ == "__main__":
    main()
