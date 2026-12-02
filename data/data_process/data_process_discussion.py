"""Decompose discussion briefs into standalone, open-ended moderator questions.

Source : data/raw/persona-interview/discussions.jsonl  (one discussion per line)
Output : data/raw/persona-questions.json               (flat list of question strings)

Each source discussion carries an `instruction` field (a focus-group / panel
brief: topic, background, objectives) and a `minutes` field (the record of how
the discussion actually unfolded — the concrete themes and points raised). We
hand BOTH to Gemini (gemini-3.5-flash): the brief frames the topic, and the
minutes surface the substantive sub-topics worth asking about. The model breaks
them into several open-ended questions a moderator would pose. Each question must:
  - be self-contained: embed enough background to stand on its own,
  - read like a host speaking to the panel (spoken, conversational),
  - be open-ended (invite elaboration, not yes/no),
  - be written in the SAME language as the source instruction (the spec calls
    out zh/en explicitly; matching the instruction's language also covers the
    French briefs present in the data).

All questions across all discussions are appended into one flat JSON list.

Usage:
    python data_process_discussion.py                 # full run -> default output
    python data_process_discussion.py --limit 2 \
        --output /tmp/preview_questions.json          # validation run on a subset
"""

import argparse
import json
import re

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.gemini_engine import GeminiInference

SRC = "data/raw/persona-interview/discussions.jsonl"
DST = "data/raw/persona-questions.json"
MODEL_NAME = "gemini-3.5-flash"

SYSTEM_PROMPT = (
    "You are an expert qualitative-research moderator. You turn a focus-group / "
    "panel discussion brief into a set of standalone questions that a host would "
    "ask a panel of guests."
)

# The brief is interpolated into {instruction}. We ask for a strict JSON array of
# strings so the output parses deterministically.
USER_PROMPT_TEMPLATE = """You are given two inputs about ONE panel / focus-group discussion:
- The BRIEF (its topic, background, and objectives).
- The MINUTES (a record of how the discussion actually unfolded: the concrete themes, tensions, and sub-topics that came up, and the points participants raised).

Using BOTH inputs, break the discussion down into several open-ended questions that the moderator would ask the panel guests. Use the BRIEF for the framing and background, and use the MINUTES to discover the substantive themes and sharp sub-topics worth asking about — so the questions cover the real ground the discussion explored, not just the surface of the brief.

Requirements for every question:
1. FULLY INDEPENDENT — this is the most important rule. Each question must be answerable entirely on its own, as if it were the FIRST and ONLY question of the session. A question must NEVER refer to, build on, or assume any other question, nor any answer the guests might have already given, nor anything said in the MINUTES. Do NOT name or quote any specific participant from the minutes, and do NOT phrase a question as a reaction to what someone said. Do NOT use any linking / transition wording that points back to a prior exchange. Banned examples (and their equivalents in ANY language): "刚才…", "接着上面…", "紧接着这个话题…", "回到我们今天的话题…", "听了大家刚才聊的…", "正如前面提到的…", "我们前面聊到…", "刚刚X校长提到…", "as we just discussed", "building on that", "following up on the previous point", "earlier you mentioned", "as X said", "now that we've covered". The minutes are background for YOU to mine topics from; treat each question as freshly posed to a brand-new panel that has said nothing yet. The questions will be asked separately and in no particular order.
2. SELF-CONTAINED: weave in enough background that the question makes full sense on its own, without the reader having seen the brief or minutes and without having heard any other question. Do not assume shared context.
3. SPOKEN MODERATOR STYLE: phrase it the way a host naturally speaks aloud to a panel of guests, conversational and inviting — not a written survey item. But open each one as a FRESH start (you may set up the topic from scratch); never as a continuation of something already said.
4. OPEN-ENDED: it must invite elaboration, opinions, and stories; never a yes/no or one-word answer.
5. SAME LANGUAGE as the brief and minutes below. If they are in Chinese, write the questions in Chinese; if English, in English; if another language, use that same language. Match it exactly.
6. Cover the distinct themes that surface across the brief and minutes; produce as many questions as the material's richness warrants (typically 3-8). Avoid redundant questions.

Output ONLY a JSON array of strings (each string is one question). No markdown, no numbering, no commentary, no keys — just the array.

=== BRIEF START ===
{instruction}
=== BRIEF END ===

=== MINUTES START ===
{minutes}
=== MINUTES END ==="""


def parse_questions(text):
    """Extract a list of question strings from the model's raw output, tolerating
    markdown code fences and stray prose around the JSON array."""
    if not text:
        return []
    s = text.strip()
    # Strip a leading ```json / ``` fence and trailing ``` if present.
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s).strip()

    # Try a direct parse first.
    for candidate in (s, _slice_array(s)):
        if candidate is None:
            continue
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(data, list):
            return [str(q).strip() for q in data if str(q).strip()]
    return []


def _slice_array(s):
    """Return the substring from the first '[' to the last ']', or None."""
    start = s.find("[")
    end = s.rfind("]")
    if start != -1 and end != -1 and end > start:
        return s[start : end + 1]
    return None


def load_discussions(path):
    discussions = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            discussions.append(obj)
    return discussions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                    help="Only process the first N discussions (for validation).")
    ap.add_argument("--output", default=DST, help="Output JSON path.")
    args = ap.parse_args()

    discussions = load_discussions(SRC)
    if args.limit is not None:
        discussions = discussions[: args.limit]

    engine = GeminiInference(model_name=MODEL_NAME)

    all_questions = []
    for i, disc in enumerate(discussions):
        instruction = disc.get("instruction", "")
        minutes = disc.get("minutes", "") or ""
        prompt = USER_PROMPT_TEMPLATE.format(instruction=instruction, minutes=minutes)
        # Sample for varied phrasing; give the model a 5000-token thinking budget.
        result = engine.generate(
            prompt=prompt,
            do_sample=True,
            system_prompt=SYSTEM_PROMPT,
            thinking_budget=5000,
        )
        if result["error"]:
            print(f"[{i}] id={disc.get('id')} ERROR: {result['error']}")
            continue
        questions = parse_questions(result["content"])
        if not questions:
            print(f"[{i}] id={disc.get('id')} WARNING: parsed 0 questions. "
                  f"Raw head: {result['content'][:200]!r}")
            continue
        all_questions.extend(questions)
        print(f"[{i}] id={disc.get('id')} -> {len(questions)} questions "
              f"(running total {len(all_questions)})")

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(all_questions, f, ensure_ascii=False, indent=2)

    print(f"\nDiscussions processed : {len(discussions)}")
    print(f"Total questions       : {len(all_questions)}")
    print(f"Output written to     : {args.output}")


if __name__ == "__main__":
    main()
