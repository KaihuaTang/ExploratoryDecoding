"""Model locations, benchmark seed dictionaries, and self-distillation inputs."""

import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RAW_DATA = ROOT / "data" / "raw"
QWEN_MODEL = os.environ.get("QWEN3_MODEL", "Qwen/Qwen3-8B")
LLAMA_MODEL = os.environ.get("LLAMA3_MODEL", "meta-llama/Meta-Llama-3-8B-Instruct")
EMBEDDING_MODEL = os.environ.get("EMBED_MODEL_PATH", "Qwen/Qwen3-Embedding-4B")
EMBED_DEVICE = os.environ.get("EMBED_DEVICE", "cuda:0")
SOFT_PROMPT_MARKER = "{soft_prompt}"
DIALOGUES_PER_CONCEPT = 99  # Figure 9 counts the identity probe as the 100th pair.

_SEED_FILES = {
    "persona": ("persona-descriptions.json", "pregenerated_personas"),
    "design": ("design_creative_prompts_styles.json", "pregenerated_styles"),
    "poster": ("poster_creative_prompts_styles.json", "pregenerated_styles"),
}
_RELEASED_PAIRS = {
    ("qwen3", "persona"): "persona-qa-pairs.json",
    ("llama3", "persona"): "persona-qa-pairs-llama3.json",
    ("qwen3", "design"): "design_creative_style_pairs_ext100.json",
    ("llama3", "design"): "design_creative_style_pairs_llama3.json",
    ("qwen3", "poster"): "poster_creative_style_pairs.json",
    ("llama3", "poster"): "poster_creative_style_pairs_en_llama3.json",
}


def load_seed_pool(task):
    """Return the fixed ordered list shared by training and conditioning-side selection."""
    filename, field = _SEED_FILES[task]
    labels = json.loads((RAW_DATA / filename).read_text(encoding="utf-8"))[field]
    if task == "poster":
        # The release contains 100 Chinese labels followed by 100 English labels.
        # Figure 10 specifies a bilingual pool of 100 but does not list every member.
        labels = labels[:50] + labels[100:150]
    if len(labels) != 100 or len(set(labels)) != 100:
        raise ValueError(f"Expected 100 distinct {task} concepts in {filename}")
    return labels


def processed_pairs(backbone, task):
    return ROOT / "data" / "processed" / f"{backbone}_{task}_pairs.json"


def training_pairs(backbone, task):
    regenerated = processed_pairs(backbone, task)
    if regenerated.is_file():
        return regenerated
    return RAW_DATA / _RELEASED_PAIRS[backbone, task]


def load_concept_records(path, backbone, task, limit=None):
    """Align bundled data by label. Explicit custom data retain their own ordering."""
    path = Path(path)
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or not records:
        raise ValueError(f"Expected a nonempty list of concepts in {path}")
    if limit is not None and limit < 1:
        raise ValueError("The concept limit must be positive")
    if limit is not None and limit > 100:
        return records[:limit]  # Opt-in expanded-pool experiments use the input file order.
    if path.resolve() == training_pairs(backbone, task).resolve():
        label = "description" if task == "persona" else "style"
        by_label = {record[label]: record for record in records}
        seeds = load_seed_pool(task)[:limit]
        missing = [seed for seed in seeds if seed not in by_label]
        if missing:
            raise ValueError(
                f"{path.name} is missing {len(missing)} paper seed concepts. "
                f"Run python scripts/{backbone}_{task}/explore_preprocess.py to generate "
                "the complete corpus for this backbone."
            )
        return [by_label[seed] for seed in seeds]
    return records[:limit]
