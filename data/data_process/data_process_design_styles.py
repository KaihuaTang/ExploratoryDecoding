"""Build the pregenerated design-style pool for the design pipeline.

File : data/raw/design_creative_prompts_styles.json
  {
    "pregenerated_styles_count": <int>,
    "pregenerated_styles": [<style label>, ...]
  }

This is the design analogue of data_process_poster_styles.py. Unlike the poster pool
(which started from 100 hand-made Chinese labels), the design pool starts EMPTY: this
script asks Gemini (gemini-3.5-flash) to brainstorm N English CONCEPTUAL design styles
from scratch -- short evocative labels for how a product-design proposal is conceived
and articulated (a design philosophy, innovation methodology, user-empathy angle,
business positioning, technology/material angle, emotional register, narrative framing,
or structural format) -- and appends them to the pool, updating
`pregenerated_styles_count`. Default N=200 (the same pool size the poster pipeline uses;
promptplus / explore_preprocess / explore_sampling_pselect all draw from this pool).

Generation is SAMPLED (do_sample=True, high temperature) for variety. We generate in
batches, each batch nudged toward a different focus area and shown the styles already
chosen, so the result is diverse and de-duplicated (case-insensitively, and also
against any existing pool). We follow the same Gemini-calling convention as
data_process_poster_styles.py.

NOTE: this APPENDS -- running it twice adds another batch. Run once to reach 200.

Usage:
    python data/data_process/data_process_design_styles.py              # +200 -> 200
    python data/data_process/data_process_design_styles.py --num 20 \
        --output /tmp/styles_preview.json                               # small dry run
"""

import argparse
import json
import os
import re
import sys

# Allow running this file directly from any cwd: put the project root (three levels
# up) on sys.path so `import models` resolves without PYTHONPATH=. or `python -m`.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from models.gemini_engine import GeminiInference  # noqa: E402  (after sys.path bootstrap)

STYLES_PATH = os.path.join(_PROJECT_ROOT, "data/raw/design_creative_prompts_styles.json")
MODEL_NAME = "gemini-3.5-flash"

SYSTEM_PROMPT = (
    "You are a veteran product designer and innovation strategist. You coin diverse, "
    "distinctive labels for the CONCEPTUAL style of a product-design proposal -- the "
    "design philosophy, innovation methodology, user-empathy angle, business "
    "positioning, technology or material angle, emotional register, narrative framing, "
    "or structural format that shapes how the design is conceived and articulated."
)

# Each batch leans toward one focus area so the union spans the whole space of creative
# design directions and successive batches don't collapse onto the same handful.
FOCUS_AREAS = [
    "design philosophies and aesthetics (radical minimalism, biomimicry, wabi-sabi imperfection, brutalist honesty, retro-futurism, modular functionalism)",
    "innovation methodologies (first-principles teardown, TRIZ contradiction-solving, jobs-to-be-done, lean experimentation, analogous-industry transplant, constraint-driven frugality)",
    "user and empathy angles (extreme-user immersion, accessibility-first, day-in-the-life shadowing, persona roleplay, unmet-pain-point archaeology, ritual observation)",
    "business and market positioning (blue-ocean repositioning, premium heritage, ultra-low-cost disruption, subscription ecosystem, community co-creation, scarcity-driven exclusivity)",
    "technology and material angles (sensor-driven intelligence, sustainable circularity, low-tech analog revival, platform modularity, AI-native reinvention, material-first exploration)",
    "emotional registers and brand feeling (nostalgic comfort, playful whimsy, luxurious ritual, radical transparency, quiet confidence, adventurous provocation)",
    "speculative and narrative framings (speculative-fiction scenario, time-capsule retrospective, what-if thought experiment, future field report, founder confession, user diary)",
    "structural formats of the proposal (problem-solution dossier, five-whys root-cause walk, before-and-after transformation, design manifesto, teardown critique, storyboard walkthrough)",
]

USER_PROMPT_TEMPLATE = """Brainstorm {n} DISTINCT product-design proposal styles, written in English.

Each style is a short, evocative English label (1-4 words, Title Case) naming a CONCEPTUAL creative direction for a product-design proposal -- a design philosophy, an innovation methodology, a user-empathy angle, a business positioning, a technology/material angle, an emotional register, a narrative framing, or a structural format.

For THIS batch, lean toward: {focus}

Requirements:
1. CONCEPTUAL, NOT COSMETIC: these describe HOW A DESIGN IS CONCEIVED, REASONED ABOUT, or ARTICULATED in the proposal -- not a mere color scheme, font, or decoration. Labels like "Biomimicry", "First-Principles Teardown", or "Extreme-User Immersion" are good; bare palette names like "Pastel Pink" are banned.
2. DISTINCT: every style must be clearly different from the others -- no duplicates, no near-synonyms, no trivial rewordings.
3. CONCRETE & EVOCATIVE: prefer vivid, specific labels (e.g. "Jobs-To-Be-Done", "Frugal Engineering", "Speculative Field Report", "Ritual-Centered Design", "Blue-Ocean Repositioning", "Wabi-Sabi Imperfection", "Five-Whys Walkthrough") over bland generic words.
4. GENERAL-PURPOSE: each style must be applicable to any kind of design request (physical products, software, services, business models alike).
5. ENGLISH, Title Case, 1-4 words each.
6. DO NOT reuse any of the styles already chosen (listed below); produce fresh ones.

Already chosen (DO NOT repeat any of these):
{avoid}

Output ONLY a JSON array of strings -- just the {n} style labels, no numbering, no commentary, no markdown."""


def parse_json_array(text):
    """Extract a list of strings from the model's raw output, tolerating markdown
    code fences and stray prose around the JSON array."""
    if not text:
        return []
    s = text.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s).strip()
    for candidate in (s, _slice_array(s)):
        if candidate is None:
            continue
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(data, list):
            return [str(x).strip() for x in data if str(x).strip()]
    return []


def _slice_array(s):
    """Return the substring from the first '[' to the last ']', or None."""
    start, end = s.find("["), s.rfind("]")
    if start != -1 and end != -1 and end > start:
        return s[start : end + 1]
    return None


def generate_styles(engine, target, blocklist, batch=14, max_attempts=40):
    """Sample distinct English design-style labels until we have `target` of them.

    `blocklist` are labels that must not be produced (the existing pool). Dedup is
    case-insensitive and also rejects anything already collected this run."""
    seen = {x.strip().lower() for x in blocklist}
    collected = []
    for attempt in range(max_attempts):
        if len(collected) >= target:
            break
        focus = FOCUS_AREAS[attempt % len(FOCUS_AREAS)]
        # Show recently chosen labels so the model steers away from them (cap the
        # list so the prompt stays small; code-level dedup is the real guarantee).
        recent = collected[-60:]
        avoid = json.dumps(recent, ensure_ascii=False) if recent else "(none yet)"
        prompt = USER_PROMPT_TEMPLATE.format(n=batch, focus=focus, avoid=avoid)
        # Sample hot for variety; no thinking budget -- this is open brainstorming.
        result = engine.generate(
            prompt=prompt,
            do_sample=True,
            temperature=1.2,
            top_p=0.98,
            top_k=100,
            system_prompt=SYSTEM_PROMPT,
            thinking_budget=0,
        )
        if result["error"]:
            print(f"[attempt {attempt}] ERROR: {result['error']}")
            continue
        added = 0
        for label in parse_json_array(result["content"]):
            key = label.lower()
            if key in seen:
                continue
            seen.add(key)
            collected.append(label)
            added += 1
        print(f"[attempt {attempt}] focus={focus[:32]}... -> +{added} new "
              f"(total {len(collected)}/{target})")
    return collected[:target]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num", type=int, default=200,
                    help="How many new English design styles to add (default 200).")
    ap.add_argument("--input", default=STYLES_PATH,
                    help="Styles JSON to read (missing file -> start from an empty pool).")
    ap.add_argument("--output", default=None,
                    help="Where to write (default: overwrite --input in place).")
    args = ap.parse_args()
    out_path = args.output or args.input

    if os.path.isfile(args.input):
        with open(args.input, encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = {"pregenerated_styles_count": 0, "pregenerated_styles": []}
    existing = data.get("pregenerated_styles", [])
    print(f"existing styles    : {len(existing)}")

    engine = GeminiInference(model_name=MODEL_NAME)
    new_styles = generate_styles(engine, args.num, blocklist=existing)
    if len(new_styles) < args.num:
        print(f"WARNING: only generated {len(new_styles)}/{args.num} distinct styles.")

    combined = existing + new_styles
    data["pregenerated_styles"] = combined
    data["pregenerated_styles_count"] = len(combined)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"new styles added   : {len(new_styles)}")
    print(f"total styles now   : {len(combined)}")
    print(f"written to         : {out_path}")


if __name__ == "__main__":
    main()
