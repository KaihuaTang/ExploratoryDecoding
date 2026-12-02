"""Augment the pregenerated poster-style pool with English TEXTUAL advertising styles.

File : data/raw/poster_creative_prompts_styles.json
  {
    "pregenerated_styles_count": <int>,
    "pregenerated_styles": [<style label>, ...]
  }

The pool already holds 100 Chinese creative-style labels -- and these are TEXTUAL /
conceptual creative angles (e.g. 逆向叙事 "reverse narrative", 社会实验 "social
experiment", 虚拟日记 "virtual diary", 数字诗歌 "digital poetry"), i.e. how the ad's
words and story are conceived, NOT how the poster looks.

This script asks Gemini (gemini-3.5-flash) to brainstorm N *English* TEXTUAL styles
in that same spirit -- short evocative labels for the voice, tone, narrative
structure, rhetorical device, conceptual angle, emotional register, persuasion
strategy, or literary form of the ad COPY (its words and story), never its visual
look -- and appends them to the pool, leaving the existing entries untouched and
updating `pregenerated_styles_count`. Default N=100, taking the pool from 100 to 200.

Generation is SAMPLED (do_sample=True, high temperature) for variety. We generate in
batches, each batch nudged toward a different focus area and shown the styles already
chosen, so the result is diverse and de-duplicated (case-insensitively, and also
against the existing pool). We follow the same Gemini-calling convention as
data_process_discussion.py.

NOTE: this APPENDS -- running it twice adds another batch. Run once to reach 200.

Usage:
    python data/data_process/data_process_poster_styles.py              # +100 -> 200
    python data/data_process/data_process_poster_styles.py --num 20 \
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

STYLES_PATH = os.path.join(_PROJECT_ROOT, "data/raw/poster_creative_prompts_styles.json")
MODEL_NAME = "gemini-3.5-flash"

SYSTEM_PROMPT = (
    "You are a veteran advertising copywriter and campaign strategist. You coin "
    "diverse, distinctive labels for the TEXTUAL style of an ad -- the voice, tone, "
    "narrative structure, rhetorical device, or conceptual angle of its words and "
    "story -- never its visual or graphic look."
)

# Each batch leans toward one focus area so the union spans the whole space of textual
# creative directions and successive batches don't collapse onto the same handful.
FOCUS_AREAS = [
    "voice and tone (witty banter, deadpan irony, heartfelt confession, hard-sell urgency, tender whisper, bold manifesto)",
    "narrative structure (reverse narrative, in medias res, frame story, unreliable narrator, epistolary letters, day-in-the-life)",
    "rhetorical devices (rhetorical questions, hyperbole, anaphora/repetition, antithesis, understatement/litotes, direct second-person address)",
    "genre and format pastiche (noir voiceover, fairy-tale narration, breaking-news bulletin, recipe steps, FAQ, instruction manual, classified ad)",
    "conceptual angles (social experiment, time capsule, thought experiment, what-if scenario, mock testimonial, overheard dialogue)",
    "emotional register (nostalgic reverie, comedic absurdism, melancholic poetry, inspirational uplift, dramatic suspense, playful pun)",
    "persuasion strategy (storytelling arc, problem-solution, before-and-after, fear of missing out, social proof, scarcity countdown)",
    "literary and poetic form (haiku minimalism, free-verse poem, stream of consciousness, aphoristic slogan, diary entry, limerick humor)",
]

USER_PROMPT_TEMPLATE = """Brainstorm {n} DISTINCT advertising COPY styles, written in English.

Each style is a short, evocative English label (1-4 words, Title Case) naming a TEXTUAL creative direction for an ad's words and story -- a voice or tone, a narrative structure, a rhetorical device, a genre/format pastiche, a conceptual angle, an emotional register, a persuasion strategy, or a literary form.

For THIS batch, lean toward: {focus}

Requirements:
1. TEXTUAL, NOT VISUAL: these describe HOW THE AD IS WRITTEN, NARRATED, or CONCEIVED -- its words, voice, and story. Do NOT produce visual, graphic, photographic, colour, typographic, or layout styles. Banned kinds of answer: "Bauhaus", "Vaporwave", "Watercolor", "Neon Noir", "Tilt-Shift", "Risograph", "Art Deco".
2. DISTINCT: every style must be clearly different from the others -- no duplicates, no near-synonyms, no trivial rewordings.
3. CONCRETE & EVOCATIVE: prefer vivid, specific labels (e.g. "Deadpan Irony", "Reverse Narrative", "Breaking-News Bulletin", "Overheard Dialogue", "Mock Testimonial", "Stream Of Consciousness", "Second-Person Confession") over bland generic words.
4. ENGLISH, Title Case, 1-4 words each.
5. DO NOT reuse any of the styles already chosen (listed below); produce fresh ones.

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


def generate_styles(engine, target, blocklist, batch=14, max_attempts=20):
    """Sample distinct English textual-style labels until we have `target` of them.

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
    ap.add_argument("--num", type=int, default=100,
                    help="How many new English textual styles to add (default 100).")
    ap.add_argument("--input", default=STYLES_PATH, help="Styles JSON to read.")
    ap.add_argument("--output", default=None,
                    help="Where to write (default: overwrite --input in place).")
    args = ap.parse_args()
    out_path = args.output or args.input

    with open(args.input, encoding="utf-8") as f:
        data = json.load(f)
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
