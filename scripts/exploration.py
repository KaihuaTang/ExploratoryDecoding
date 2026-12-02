"""Continuous prototype exploration and conditioning-side concept selection."""

import json
import os
from pathlib import Path

import numpy as np


NEIGHBORS = 3
POOL_MULTIPLIER = 5
PCA_DIM = 32  # The appendix corrects the main text's value of 16.
QUALITY_KEEP = 0.9


def surrogate_path(root, task):
    return os.path.join(root, f"_history_qwen3_{task}", "_test", "surrogate_pool",
                        "soft_prompts", "self_descriptions.json")


def record_run_settings(output_dir, settings):
    """Ensure resumed task IDs belong to the same generation and split."""
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    manifest = path / "run_settings.json"
    # Worker placement, evaluation and destination do not affect conditioning.
    excluded = {"device_ids", "num_workers", "embed_device", "skip_eval", "output_folder"}
    settings = {key: value for key, value in settings.items() if key not in excluded}
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != settings:
            raise ValueError(f"Different settings already recorded in {path}. Use --output_folder.")
    else:
        if any(path.glob("task_*.json")) or any((path / "_partial").glob("*.jsonl")):
            raise ValueError(f"Unversioned results already exist in {path}. Use a new --output_folder.")
        manifest.write_text(json.dumps(settings, indent=2), encoding="utf-8")


def draw_concepts(rng, source, n_seed, n_surrogate, num_each, num_samples):
    """Return indices into [seed concepts, explored surrogates] before decoding."""
    if num_each is None:
        num_each = num_samples
    if num_samples < 1 or num_each < 1 or 2 * num_each < num_samples:
        raise ValueError("Require positive sample counts and at least k candidates.")
    seed_count = {"mixed": num_each, "gemini": 2 * num_each, "softprompt": 0}[source]
    surrogate_count = 2 * num_each - seed_count
    if n_seed < seed_count or n_surrogate < surrogate_count:
        raise ValueError(f"{source} selection requires {seed_count} seed concepts and "
                         f"{surrogate_count} surrogates, found {n_seed} and {n_surrogate}. "
                         "Build the task's surrogate pool with python -m scripts.build_surrogates.")
    return (rng.sample(range(n_seed), seed_count)
            + rng.sample(range(n_seed, n_seed + n_surrogate), surrogate_count))


def farthest_vectors(candidates, num_select):
    """Greedy Euclidean traversal, initialized farthest from the surviving pool's centroid."""
    first = int(np.argmax(np.linalg.norm(candidates - candidates.mean(axis=0), axis=1)))
    selected = [first]
    nearest = np.linalg.norm(candidates - candidates[first], axis=1)
    nearest[first] = -np.inf
    while len(selected) < min(num_select, len(candidates)):
        index = int(np.argmax(nearest))
        selected.append(index)
        nearest = np.minimum(nearest, np.linalg.norm(candidates - candidates[index], axis=1))
        nearest[index] = -np.inf
    return selected
