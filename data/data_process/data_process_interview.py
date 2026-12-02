"""Decompose interview briefs into standalone, open-ended interviewer questions.

Source : data/raw/persona-interview/interviews.jsonl       (one interview per line)
Output : data/raw/persona-interview-questions.json          (flat list of question strings)

Each source line is a one-on-one interview record. Its `interview` field carries
an `instruction` (the interviewer's brief: the topic / experience to explore and
its background) and a `conclusion` (a distilled summary of what the interview
actually surfaced -- the concrete themes, tensions, and sub-topics raised). We
hand BOTH to Gemini (gemini-3.5-flash): the brief frames the topic, and the
conclusion surfaces the substantive sub-topics worth asking about. The model
breaks them into several open-ended questions an interviewer would pose. Each
question must:
  - be FULLY INDEPENDENT: answerable on its own, with no reference to any other
    question, to any answer already given, or to anything in the conclusion,
  - be self-contained: embed enough background to stand on its own,
  - read like an interviewer speaking to a single interviewee (spoken),
  - be open-ended (invite elaboration, not yes/no),
  - be written in the SAME language as the source (zh/en/fr all occur in the data).

This mirrors data_process_discussion.py (brief + minutes -> standalone questions);
the interview analog of "minutes" is the `conclusion`. About 20 records have an
empty conclusion -- those fall back to the brief alone, which is itself rich.
The questions are derived solely from the interview material; persona-styles.json
plays no part here (it is a downstream persona pool, not a question source).

All questions across all interviews are appended into one flat JSON list, so the
output is a drop-in companion to persona-questions.json (the prompt list consumed
by baseline.py / baseprompt.py / promptplus.py).

Usage:
    python data_process_interview.py                  # full run -> default output
    python data_process_interview.py --limit 2 \
        --output /tmp/preview_interview_questions.json # validation run on a subset
"""

import argparse
import json
import os
import re
import sys

# Allow running this file directly (e.g. `python data/data_process/data_process_interview.py`)
# from any cwd: put the project root (three levels up) on sys.path so `import models`
# resolves without needing PYTHONPATH=. or `python -m`.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from models.gemini_engine import GeminiInference  # noqa: E402  (after sys.path bootstrap)

SRC = "data/raw/persona-interview/interviews.jsonl"
DST = "data/raw/persona-interview-questions.json"
MODEL_NAME = "gemini-3.5-flash"

SYSTEM_PROMPT = (
    "You are an expert qualitative-research interviewer. You turn a one-on-one "
    "interview brief and its summary into a set of standalone questions that an "
    "interviewer would pose to a single interviewee."
)

# The brief and conclusion are interpolated below. We ask for a strict JSON array
# of strings so the output parses deterministically.
USER_PROMPT_TEMPLATE = """You are given two inputs about ONE one-on-one interview:
- The BRIEF (its topic, background, and the experience the interviewer wants to explore).
- The CONCLUSION (a distilled summary of what the interview actually surfaced: the concrete themes, tensions, and sub-topics that came up, and the points the interviewee made).

Using BOTH inputs, break the interview down into several open-ended questions that the interviewer would ask the interviewee. Use the BRIEF for the framing and background, and use the CONCLUSION to discover the substantive themes and sharp sub-topics worth asking about — so the questions cover the real ground the interview explored, not just the surface of the brief.

Requirements for every question:
1. FULLY INDEPENDENT — this is the most important rule. Each question must be answerable entirely on its own, as if it were the FIRST and ONLY question of the interview. A question must NEVER refer to, build on, or assume any other question, nor any answer the interviewee might have already given, nor anything stated in the CONCLUSION. Do NOT name or quote the specific interviewee, and do NOT phrase a question as a reaction to what they said. Do NOT use any linking / transition wording that points back to a prior exchange. Banned examples (and their equivalents in ANY language): "刚才…", "接着上面…", "紧接着这个话题…", "回到我们今天的话题…", "您刚提到…", "正如前面提到的…", "我们前面聊到…", "as we just discussed", "building on that", "following up on the previous point", "earlier you mentioned", "now that we've covered". The conclusion is background for YOU to mine topics from; treat each question as freshly posed at the very start of the interview, before the interviewee has said anything. The questions will be asked separately and in no particular order.
2. SELF-CONTAINED: weave in enough background that the question makes full sense on its own, without the reader having seen the brief or conclusion and without having heard any other question. Do not assume shared context.
3. SPOKEN INTERVIEWER STYLE: phrase it the way an interviewer naturally speaks aloud to a single interviewee, conversational and inviting — not a written survey item. But open each one as a FRESH start (you may set up the topic from scratch); never as a continuation of something already said.
4. OPEN-ENDED: it must invite elaboration, opinions, and stories; never a yes/no or one-word answer.
5. SAME LANGUAGE as the brief and conclusion below. If they are in Chinese, write the questions in Chinese; if English, in English; if another language, use that same language. Match it exactly.
6. Cover the distinct themes that surface across the brief and conclusion; produce as many questions as the material's richness warrants (typically 3-8). Avoid redundant questions.

Output ONLY a JSON array of strings (each string is one question). No markdown, no numbering, no commentary, no keys — just the array.

=== BRIEF START ===
{instruction}
=== BRIEF END ===

=== CONCLUSION START ===
{conclusion}
=== CONCLUSION END ==="""


def parse_questions(text):
    """Extract a list of question strings from the model's raw output, tolerating
    markdown code fences and stray prose around the JSON array."""
    if not text:
        return []
    s = text.strip()
    # Strip a leading ```json / ``` fence and trailing ``` if present.
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s).strip()

    # Try a direct parse first, then a bracket-sliced fallback.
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


def load_interviews(path):
    interviews = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            interviews.append(json.loads(line))
    return interviews


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None,
                    help="Only process the first N interviews (for validation).")
    ap.add_argument("--output", default=DST, help="Output JSON path.")
    args = ap.parse_args()

    interviews = load_interviews(SRC)
    if args.limit is not None:
        interviews = interviews[: args.limit]

    engine = GeminiInference(model_name=MODEL_NAME)

    all_questions = []
    skipped = 0
    for i, obj in enumerate(interviews):
        iv = obj.get("interview") or {}
        instruction = (iv.get("instruction") or "").strip()
        # `conclusion` is the interview analog of the discussion "minutes"; ~20
        # records have none, in which case the model works from the brief alone.
        conclusion = (iv.get("conclusion") or "").strip()
        if not instruction:
            # No brief means nothing reliable to mine a self-contained question from.
            print(f"[{i}] id={obj.get('id')} SKIP: empty instruction.")
            skipped += 1
            continue

        prompt = USER_PROMPT_TEMPLATE.format(instruction=instruction, conclusion=conclusion)
        # Sample for varied phrasing; give the model a 5000-token thinking budget.
        result = engine.generate(
            prompt=prompt,
            do_sample=True,
            system_prompt=SYSTEM_PROMPT,
            thinking_budget=5000,
        )
        if result["error"]:
            print(f"[{i}] id={obj.get('id')} ERROR: {result['error']}")
            continue
        questions = parse_questions(result["content"])
        if not questions:
            print(f"[{i}] id={obj.get('id')} WARNING: parsed 0 questions. "
                  f"Raw head: {result['content'][:200]!r}")
            continue
        all_questions.extend(questions)
        print(f"[{i}] id={obj.get('id')} -> {len(questions)} questions "
              f"(running total {len(all_questions)})")

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(all_questions, f, ensure_ascii=False, indent=2)

    print(f"\nInterviews processed : {len(interviews)}")
    print(f"Skipped (no brief)   : {skipped}")
    print(f"Total questions      : {len(all_questions)}")
    print(f"Output written to    : {args.output}")


if __name__ == "__main__":
    main()
