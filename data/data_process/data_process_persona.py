"""Process raw persona-interview data into the persona-grouped format.

Source : data/raw/persona-interview/interviews.jsonl  (one interview record per line)
Output : data/raw/persona-interview.json                (one entry per persona)

Each source line is an interview record whose `interview` field carries the
`personaId` / `personaName`, plus a `messages` array of user/assistant turns.
A single persona can be interviewed more than once, so records are grouped by
`personaId`. Exact-duplicate interview records (identical message sequence) are
collapsed to a single copy; distinct interviews for the same persona have their
messages concatenated in original file order.

For every persona we additionally synthesise a free-text `description`: a tight
profile of who the interviewee is, distilled by Gemini (gemini-3.5-flash) from
the interview transcript. The `user` turns are the moderator's questions and the
`assistant` turns are the persona speaking in their own words (self-introduction,
background, opinions), so the transcript is where occupation / age / gender /
region / cultural background / social class / life experience / values surface.
The model is told to start with the persona's name and to stay strictly grounded
in the transcript (no invented facts), in the SAME language as the interview.
We follow the same Gemini-calling convention as data_process_discussion.py.

Output schema (list of dicts):
    {
        "name":        <personaName>,
        "id":          <personaId>,
        "description": <Gemini-synthesised profile, starts with the name>,
        "messages":    [{"role": "user"|"assistant", "content": <content>}, ...]
    }

All message values are copied verbatim from the source; only `description` is
generated, and it is grounded in those messages.

Usage:
    python data_process_persona.py                    # full run -> default output
    python data_process_persona.py --limit 2 \
        --output /tmp/preview_persona.json            # validation run on a subset
"""

import argparse
import json
import re
from collections import OrderedDict

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.gemini_engine import GeminiInference

SRC = "data/raw/persona-interview/interviews.jsonl"
DST = "data/raw/persona-interview.json"
MODEL_NAME = "gemini-3.5-flash"

SYSTEM_PROMPT = (
    "You are an expert qualitative-research analyst. From an interview transcript "
    "you distil a concise, faithful profile of the interviewee, grounded strictly "
    "in what they reveal about themselves."
)

# The interviewee's name and the interview transcript are interpolated below.
# We ask for ONE plain-text description string (no JSON, no markdown) per persona.
USER_PROMPT_TEMPLATE = """You are given the NAME of an interviewee and the TRANSCRIPT of their interview (the questions a moderator asked and — most importantly — the interviewee's own answers, in their own words).

Write ONE concise descriptive profile of this interviewee. It MUST begin with their name, and should weave in whatever identifying and background information the transcript actually reveals, such as:
- occupation / profession
- age
- gender
- region / location
- cultural background
- social class / socioeconomic status
- notable life experiences
- values, attitudes, and worldview

Requirements:
1. GROUNDED ONLY IN THE TRANSCRIPT — this is the most important rule. Include a detail only if the transcript supports it (stated outright or clearly implied by what the interviewee says). NEVER invent, guess, or pad with generic filler. If something (e.g. exact age, region) is simply not knowable from the transcript, OMIT it — do not write "unknown" or speculate.
2. START WITH THE PERSON'S NAME, then describe them.
3. Write it as a flowing, self-contained profile (one tight paragraph, a few sentences) — not a bulleted form, not a list of "field: value" pairs.
4. SAME LANGUAGE as the transcript. If the interview is in Chinese, write the description in Chinese; if English, in English; if another language, use that same language. Match it exactly.
5. Be concise: capture who this person is, not a retelling of the whole interview.

Output ONLY the description text. No markdown, no labels, no preamble, no surrounding quotation marks.

=== NAME ===
{name}

=== TRANSCRIPT START ===
{transcript}
=== TRANSCRIPT END ==="""


def message_signature(record):
    """A hashable fingerprint of an interview's message sequence, used to detect
    exact-duplicate records of the same persona."""
    return tuple((m["role"], m["content"]) for m in record["messages"])


def build_transcript(messages):
    """Render a persona's message list into a readable two-speaker transcript.

    `user` turns are the moderator's questions; `assistant` turns are the persona
    answering. Empty turns are dropped."""
    lines = []
    for m in messages:
        content = (m.get("content") or "").strip()
        if not content:
            continue
        speaker = "Moderator" if m.get("role") == "user" else "Interviewee"
        lines.append(f"{speaker}: {content}")
    return "\n\n".join(lines)


def clean_description(text):
    """Tidy the model's raw output: drop any stray code fence and a pair of
    wrapping quotes, so we store just the description prose."""
    if not text:
        return ""
    s = text.strip()
    s = re.sub(r"^```(?:\w+)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s).strip()
    if len(s) >= 2 and s[0] in '"“' and s[-1] in '"”':
        s = s[1:-1].strip()
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                    help="Only process the first N personas (for validation).")
    ap.add_argument("--output", default=DST, help="Output JSON path.")
    args = ap.parse_args()

    # Group records by personaId, preserving first-appearance order of personas
    # and original file order of records within each persona.
    grouped = OrderedDict()  # personaId -> {"name", "records": [record, ...]}
    with open(SRC, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            interview = obj["interview"]
            pid = interview["personaId"]
            if pid not in grouped:
                grouped[pid] = {"name": interview["personaName"], "records": []}
            grouped[pid]["records"].append(obj)

    personas = []
    for pid, info in grouped.items():
        messages = []
        seen_signatures = set()
        for record in info["records"]:
            sig = message_signature(record)
            if sig in seen_signatures:
                # Exact-duplicate interview for this persona -> skip.
                continue
            seen_signatures.add(sig)
            for m in record["messages"]:
                messages.append({"role": m["role"], "content": m["content"]})
        # `description` is a placeholder here; it is filled in the Gemini pass
        # below. Inserting the key now keeps it ahead of `messages` in the output.
        personas.append({"name": info["name"], "id": pid,
                         "description": "", "messages": messages})

    if args.limit is not None:
        personas = personas[: args.limit]

    # Second pass: synthesise a description per persona from its transcript.
    engine = GeminiInference(model_name=MODEL_NAME)
    described = 0
    for i, persona in enumerate(personas):
        transcript = build_transcript(persona["messages"])
        prompt = USER_PROMPT_TEMPLATE.format(name=persona["name"], transcript=transcript)
        # Greedy decode (do_sample=False): the description should be a faithful,
        # stable extraction, not creatively varied. Give the model a thinking
        # budget so it can infer social class / values before writing.
        result = engine.generate(
            prompt=prompt,
            do_sample=False,
            system_prompt=SYSTEM_PROMPT,
            thinking_budget=4000,
        )
        if result["error"]:
            print(f"[{i}] id={persona['id']} ERROR: {result['error']}")
            continue
        description = clean_description(result["content"])
        if not description:
            print(f"[{i}] id={persona['id']} WARNING: parsed empty description. "
                  f"Raw head: {result['content'][:200]!r}")
            continue
        persona["description"] = description
        described += 1
        print(f"[{i}] id={persona['id']} name={persona['name']!r} -> "
              f"description ({len(description)} chars)")

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(personas, f, ensure_ascii=False, indent=2)

    total_records = sum(len(info["records"]) for info in grouped.values())
    total_messages = sum(len(p["messages"]) for p in personas)
    print(f"source records       : {total_records}")
    print(f"unique personas      : {len(personas)}")
    print(f"messages written     : {total_messages}")
    print(f"descriptions written : {described}/{len(personas)}")
    print(f"output written to    : {args.output}")


if __name__ == "__main__":
    main()
