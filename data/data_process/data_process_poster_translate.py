"""Translate the Chinese poster-design prompts into English and build a bilingual file.

Source : data/raw/poster_creative_prompts.csv     (one column: user_prompt, Chinese)
Outputs:
  data/raw/poster_creative_prompts_en.csv          (one column: user_prompt, English)
  data/raw/poster_creative_prompts_bi.csv          (one column: user_prompt; zh+en interleaved, 200 rows)

Each source row is a Chinese marketing brief asking a designer to create a
promotional poster for a specific branded product around a quoted campaign theme
(e.g. 星巴克樱花拿铁 / "樱花浪漫季"). GPT-5.4 translates each brief
into natural English, keeping the internationally recognised brand name and
rendering the quoted theme as an English campaign slogan (still in quotes).
A translation is a faithful extraction, not a creative act, so we decode greedily
(do_sample=False). 

The _en.csv is a drop-in English mirror of the source (same column name, same row
order). The _bi.csv stacks both languages into that same single `user_prompt`
column, interleaved so each Chinese brief is immediately followed by its English
translation -- 200 rows for 100 source prompts. In the _en.csv a failed row is kept
in place with an empty cell (row-aligned with the source); in the _bi.csv it keeps
its Chinese line and drops the empty English one, so no blank prompt is emitted.

Usage:
    python data/data_process/data_process_poster_translate.py             # full run
    python data/data_process/data_process_poster_translate.py --limit 3   # validation subset
"""

import argparse
import csv
import os
import re
import sys

# Allow running this file directly (e.g. `python data/data_process/data_process_poster_translate.py`)
# from any cwd: put the project root (three levels up) on sys.path so `import models`
# resolves without needing PYTHONPATH=. or `python -m`.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from models.chatgpt_engine import ChatGPTFallbackInference  # noqa: E402  (after sys.path bootstrap)

# Anchor data paths to the project root so the defaults resolve from any cwd.
SRC = os.path.join(_PROJECT_ROOT, "data/raw/poster_creative_prompts.csv")
DST_EN = os.path.join(_PROJECT_ROOT, "data/raw/poster_creative_prompts_en.csv")
DST_BI = os.path.join(_PROJECT_ROOT, "data/raw/poster_creative_prompts_bi.csv")
MODEL_NAME = "gpt-5.4"
COLUMN = "user_prompt"

SYSTEM_PROMPT = (
    "You are an expert Chinese-to-English marketing translator. You render Chinese "
    "advertising and creative briefs into natural, idiomatic English while keeping "
    "brand names and campaign themes intact."
)

# The Chinese brief is interpolated into {prompt}. We ask for ONE plain-text English
# sentence (no JSON, no markdown) per brief.
USER_PROMPT_TEMPLATE = """Translate the following Chinese poster-design brief into natural, idiomatic English.

The brief asks a designer to create a promotional poster for a specific branded product around a campaign theme (the theme is the phrase wrapped in Chinese quotation marks 「」 or “”).

Requirements:
1. FAITHFUL MEANING: translate the whole brief; do not add, drop, or embellish information.
2. BRAND NAMES: use the internationally recognised English name of the brand / product when it has one (e.g. 星巴克 → Starbucks, 可口可乐 → Coca-Cola, 雅诗兰黛 → Estée Lauder, 香奈儿 → Chanel, 修丽可 → SkinCeuticals). If a brand has no established English name, use its standard pinyin.
3. CAMPAIGN THEME: translate the quoted theme into a punchy English slogan and KEEP it wrapped in double quotes.
4. NATURAL ENGLISH: read like a brief a native English speaker would write, not a literal word-for-word gloss. Keep it to a single sentence that mirrors the source.
5. Output ONLY the English translation — no preamble, no notes, no markdown, and no quotation marks wrapping the whole sentence.

=== CHINESE BRIEF ===
{prompt}"""


def clean_translation(text):
    """Tidy the model's raw output: drop any stray code fence and a pair of
    wrapping quotes, so we store just the translated sentence."""
    if not text:
        return ""
    s = text.strip()
    s = re.sub(r"^```(?:\w+)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s).strip()
    if len(s) >= 2 and s[0] in '"“' and s[-1] in '"”':
        s = s[1:-1].strip()
    return s


def load_prompts(path):
    """Read the single-column source CSV, returning the Chinese prompts in order.

    Falls back to the first column if the expected `user_prompt` header is absent.
    Blank rows are skipped."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        col = COLUMN if COLUMN in fields else (fields[0] if fields else None)
        if col is None:
            raise ValueError(f"No columns found in {path}")
        prompts = []
        for row in reader:
            value = (row.get(col) or "").strip()
            if value:
                prompts.append(value)
    return prompts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                    help="Only translate the first N prompts (for validation).")
    ap.add_argument("--src", default=SRC, help="Source CSV path.")
    ap.add_argument("--out-en", default=DST_EN, help="English-only output CSV path.")
    ap.add_argument("--out-bi", default=DST_BI, help="Bilingual output CSV path.")
    args = ap.parse_args()

    prompts = load_prompts(args.src)
    if args.limit is not None:
        prompts = prompts[: args.limit]

    engine = ChatGPTFallbackInference(model_name=MODEL_NAME)

    translations = []  # aligned 1:1 with `prompts` ("" marks a failed row)
    translated = 0
    for i, zh in enumerate(prompts):
        prompt = USER_PROMPT_TEMPLATE.format(prompt=zh)
        # Greedy decode (do_sample=False): a translation should be faithful and
        # stable, not creatively varied. No thinking budget -- translation is a
        # direct rendering, not a reasoning task.
        result = engine.generate(
            prompt=prompt,
            do_sample=False,
            system_prompt=SYSTEM_PROMPT,
            thinking_budget=0,
        )
        if result["error"]:
            print(f"[{i}] ERROR: {result['error']}  ({zh[:30]}...)")
            translations.append("")
            continue
        en = clean_translation(result["content"])
        if not en:
            print(f"[{i}] WARNING: empty translation. "
                  f"Raw head: {result['content'][:120]!r}")
            translations.append("")
            continue
        translations.append(en)
        translated += 1
        print(f"[{i}] {zh[:24]}...  ->  {en[:52]}...")

    # English-only mirror of the source: same column name, same row order.
    with open(args.out_en, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([COLUMN])
        for en in translations:
            writer.writerow([en])

    # Bilingual file: zh and en stacked into ONE `user_prompt` column, interleaved
    # so each Chinese brief is immediately followed by its English translation
    # (200 rows for 100 source prompts). Same schema as the source, so it is a
    # drop-in. A failed row keeps its Chinese line and drops the empty English one.
    with open(args.out_bi, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([COLUMN])
        for zh, en in zip(prompts, translations):
            writer.writerow([zh])
            if en:
                writer.writerow([en])

    print(f"\nsource prompts     : {len(prompts)}")
    print(f"translated         : {translated}/{len(prompts)}")
    print(f"english written to : {args.out_en}")
    print(f"bilingual written  : {args.out_bi}")


if __name__ == "__main__":
    main()
