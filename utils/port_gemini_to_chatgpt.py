#!/usr/bin/env python
"""Deterministic, byte-faithful port of scripts/gemini_{poster,persona,design}/{baseline,
baseprompt,promptplus,explore_sampling_pselect}.py -> scripts/chatgpt_*/ .

ONLY the engine is swapped (per the request "main change: gemini -> models/chatgpt_engine's
chatgpt, prefer gpt-5.4 else gpt-5.3-chat"). Every other line -- prompts, task logic, the
model-agnostic pregenerated-pool label `style_source/persona_source == "gemini"`, load_gemini_pool,
docstrings -- is copied verbatim. The replacements below are all UNAMBIGUOUS exact substrings.
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = ["baseline.py", "baseprompt.py", "promptplus.py", "explore_sampling_pselect.py"]
DOMAINS = ["poster", "persona", "design"]

# (old, new, required_min_count) -- required replacements assert-checked per file.
COMMON = [
    ("from models.gemini_engine import GeminiInference",
     "from models.chatgpt_engine import ChatGPTFallbackInference", 1),
    ("GeminiInference(", "ChatGPTFallbackInference(", 1),   # instantiation(s)
    ('"gemini-3.5-flash"', '"gpt-5.4"', 1),                 # the only model-id string
]


def port_file(dom, fname):
    src = os.path.join(REPO, "scripts", f"gemini_{dom}", fname)
    dst_dir = os.path.join(REPO, "scripts", f"chatgpt_{dom}")
    dst = os.path.join(dst_dir, fname)
    os.makedirs(dst_dir, exist_ok=True)
    with open(src, "r", encoding="utf-8") as f:
        text = f.read()

    subs = list(COMMON)
    # history dir: only the HISTORY_DIR path strings contain "_history_gemini_".
    subs.append((f"_history_gemini_{dom}", f"_history_chatgpt_{dom}", 1))
    # output-folder templates that encode the backbone as "gemini" (poster/design only;
    # persona templates say "_persona_" and stay put -> distinct _history dir avoids collision).
    for stem in ("baseline", "baseprompt", "promptplus"):
        subs.append((f'"{stem}_gemini_{{tag}}"', f'"{stem}_chatgpt_{{tag}}"', 0))

    applied = []
    for old, new, need in subs:
        n = text.count(old)
        if n < need:
            raise SystemExit(f"[PORT-FAIL] {src}: expected >= {need} of {old!r}, found {n}")
        if n:
            text = text.replace(old, new)
            applied.append((old, new, n))

    # No gemini engine token may survive.
    for banned in ("GeminiInference", "gemini_engine", "gemini-3.5-flash",
                   f"_history_gemini_{dom}"):
        if banned in text:
            raise SystemExit(f"[PORT-FAIL] {dst}: leftover {banned!r}")

    with open(dst, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"[OK] {dst}")
    for old, new, n in applied:
        print(f"       {n}x  {old!r} -> {new!r}")


if __name__ == "__main__":
    for dom in DOMAINS:
        for fname in FILES:
            port_file(dom, fname)
    print("\nAll 12 files ported.")
