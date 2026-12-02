"""
Two-stage soft-prompt training that distils each PERSONA's behaviour into a
[begin][style][end] virtual-token structure.

Background
----------
scripts/poster/type2_trainptuning.py distils one independent soft prompt per *style*: a
[num_virtual_tokens, hidden] matrix that, spliced into the same content-generation template
the literal style text was used in, makes the frozen Llama-3-8B reproduce the copy the style
text produced. This script is the *persona* analogue of that idea (the persona pipeline lives
in the root: promptplus.py / explore_preprocess.py inject the persona as a SYSTEM PROMPT), with
one core architectural change requested for the exploration experiments.

Core change: a shared [begin] / [end] wrap around the per-persona [style]
-------------------------------------------------------------------------
Instead of a single per-persona soft prompt, every persona is conditioned on

        [ soft_prompt_begin ][ soft_prompt_style_p ][ soft_prompt_end ]

where

  * begin  -- K virtual tokens, GLOBAL (shared by every persona),
  * style_p -- num_style_tokens virtual tokens, UNIQUE to persona p,
  * end    -- K virtual tokens, GLOBAL (shared by every persona).

These three are contiguous and replace the single {persona} slot in the persona system
prompt, so at inference time the assembled cat([begin, style_p, end]) is spliced at the
SOFT_PROMPT_MARKER exactly like any other soft prompt (no engine change needed).

Two-stage training
------------------
  Stage 1 (joint): pool EVERY persona's training examples, shuffle, and train begin, end and
    all style_p TOGETHER with the LM cross-entropy objective. begin/end absorb what is common
    to persona-conditioning across all personas; each style_p absorbs the residual identity.
    Runs a fixed number of FULL epochs over the pooled data (no early stopping, final weights
    kept); the held-out loss is logged per epoch for visibility only.

  Stage 2 (per-persona refine): FREEZE begin and end at their stage-1 values, then fine-tune
    each style_p individually on its own persona's data, warm-started from stage 1. This
    sharpens the per-persona identity without disturbing the shared frame. Step-based with
    held-out early stopping + best-checkpoint restore (guards the small per-persona data).

Everything is saved at the end (per-persona checkpoints, the shared begin/end, an index).

Training data
-------------
data/raw/persona-qa-pairs.json -- a list of personas, each
    {"persona_index", "description", "qa_pairs": [{"question", "answer"}, ...]}.
The answers were generated (explore_preprocess.py) with the persona injected as the SYSTEM
prompt; we reuse that EXACT system prompt with {persona} replaced by the soft-prompt marker,
so the soft prompt is distilled in the harness that produced the targets.

In addition to the dataset's qa_pairs, every persona gets ONE extra "self-introduction"
training example whose question asks the model to introduce itself and whose target answer is
the persona's own `description` -- a strong identity anchor that ties the soft prompt to who
the persona is. It is always kept in the training split (never held out).

Saved artifacts (under _history_llama3_persona/<output_folder>/)
---------------------------------------------------------
  soft_prompt_<pos>.pt   per persona; key "soft_prompt" = cat([begin, style_p, end])
                         ([num_virtual_tokens, hidden]) ready for
                         Llama3Inference.generate(soft_prompt_embeds=..., system_prompt=...),
                         plus the separate begin/style/end components and metrics.
  global_soft_prompt.pt  the shared begin/end tensors.
  stage1_checkpoint.pt   intermediate snapshot (begin/end + all styles after stage 1).
  index.json             config + per-persona summary.

Usage:
    conda activate vlm

    # Train on the default GPU with default capacity (K=4 begin/end, 8 style tokens)
    python explore_training.py --device 0

    # Tune capacity / optimisation
    python explore_training.py --device 1 --num_begin_tokens 8 --num_style_tokens 16 --lr 5e-3

    # Quick smoke test: 2 personas, few epochs/steps
    python explore_training.py --device 1 --max_personas 2 --stage1_epochs 3 --stage2_max_steps 20
"""

import os
import sys
import json
import math
import argparse

import torch

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from models.paper_config import (
    LLAMA_MODEL, DIALOGUES_PER_CONCEPT, SOFT_PROMPT_MARKER, load_concept_records, training_pairs,
)
from models.paper_prompts import CONDITIONED_PROMPTS


# ==================== Configuration ====================
MODEL_NAME = LLAMA_MODEL
THINKING_MODE = False  # Matches explore_preprocess.py answer generation (concise, no thinking)
HISTORY_DIR = os.path.join(_PROJECT_ROOT, "_history_llama3_persona")
DATA_JSON = str(training_pairs("llama3", "persona"))
OUTPUT_FOLDER_TEMPLATE = "explore_training_K{num_begin_tokens}_nvt{num_style_tokens}"

SYSTEM_PROMPT_TEMPLATE = CONDITIONED_PROMPTS["persona"].replace("{persona}", SOFT_PROMPT_MARKER)

# The extra per-persona "introduce yourself" example: question below, target = the persona's
# own description. A polished version of the requested prompt; anchors the soft prompt to the
# persona identity. Always kept in the training split.
SELF_DESCRIPTION_QUESTION = (
    "Please briefly introduce yourself: first state your name, then give a short description "
    "covering the relevant combination of your occupation, age, gender, region, cultural "
    "background, social class, life experience, and values."
)

# ==================== Soft prompt / optimisation hyperparameters ====================
NUM_BEGIN_TOKENS = 2      # K shared [begin] virtual tokens (also reused as the [end] count)
NUM_STYLE_TOKENS = 8      # per-persona [style] virtual tokens
LEARNING_RATE = 5e-3
STAGE1_EPOCHS = 5         # Full passes over the pooled data for the joint stage (no early stop)
STAGE2_MAX_STEPS = 200    # Max optimiser steps per persona for the refine stage
BATCH_SIZE = 8            # (question, answer) examples per optimiser step
WARMUP_FRAC = 0.1         # Linear LR warmup over this fraction of max_steps
LR_MIN_RATIO = 0.2        # Cosine-decay floor as a fraction of peak LR
WEIGHT_DECAY = 0.0        # No L2 pull on embedding-scale soft prompts
EVAL_EVERY = 25           # Evaluate held-out loss / token accuracy every N steps
EARLY_STOP_PATIENCE = 5   # Stop if held-out loss hasn't improved for this many evals
EARLY_STOP_MIN_DELTA = 2e-3
GRAD_CLIP_NORM = 1.0
MAX_TARGET_TOKENS = 768   # Memory safety cap: drop answers longer than this many tokens
VAL_FRACTION = 0.1        # Held-out fraction per persona for eval / early stopping
MIN_PAIRS_FOR_SPLIT = 10  # Below this many qa pairs, skip the split (eval in-sample)
NUM_VERIFY_SAMPLES = 2    # Held-out questions to greedy-decode per persona for inspection
VERIFY_MAX_NEW_TOKENS = 256
SEED = 42


# ==================== Data Loading ====================


def load_personas(path, max_personas=None, dialogues_per_concept=DIALOGUES_PER_CONCEPT):
    """
    Load persona-qa-pairs.json -- a list of {persona_index, description, qa_pairs}. Each
    persona is tagged with a contiguous `pos` (its position in the returned list), used to
    index its style soft prompt; persona_index (the dataset's own id) is preserved separately.
    """
    data = load_concept_records(path, "llama3", "persona", max_personas)
    personas = []
    for pos, item in enumerate(data):
        personas.append({
            "pos": pos,
            "persona_index": item.get("persona_index", pos),
            "description": item["description"].strip(),
            "qa_pairs": item.get("qa_pairs", [])[:dialogues_per_concept],
        })
    return personas


def build_examples(tokenizer, persona, max_target_tokens, thinking_mode):
    """
    Turn one persona's qa_pairs (plus the extra self-introduction example) into tokenized
    training examples. Each example's user message is the question; the system message is
    SYSTEM_PROMPT_TEMPLATE (the persona slot is the soft-prompt marker). The chat-templated
    text is split at the marker into ("before", "after"); the target is the answer followed
    by <|im_end|>, mirroring what the model emitted after the same template at generation time.

    Validity is not re-checked here (the dataset answers are already model outputs); an answer
    is dropped (never truncated -- truncating then appending EOS would teach the model to stop
    mid-sentence) only if it exceeds `max_target_tokens` tokens (a memory safety cap). The
    mandatory self-introduction anchor is EXEMPT from that cap -- it must always be emitted so
    it can land in the training split for both stages.

    Returns (examples, num_dropped). Each example carries "pos"/"persona_index" so a mixed
    minibatch knows which style soft prompt to splice, and "is_self_desc" so the
    self-introduction anchor is always routed into the training split.
    """
    # The self-introduction anchor first (target = the persona description), then the dataset
    # qa_pairs. (question, answer, is_self_desc).
    triples = [(SELF_DESCRIPTION_QUESTION, persona["description"], True)]
    triples += [(qa["question"], qa["answer"], False) for qa in persona["qa_pairs"]]

    examples = []
    num_dropped = 0
    for question, answer, is_self in triples:
        answer = (answer or "").strip()
        question = (question or "").strip()
        if not answer or not question:
            # The self-introduction anchor is mandatory; a missing description is a data error.
            if is_self:
                raise ValueError(
                    f"persona {persona['persona_index']} has an empty description/question; cannot "
                    "build its mandatory self-introduction anchor")
            continue
        target_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
        # The self-introduction anchor MUST reach the training split for both stages, so it is
        # never dropped for length -- only qa_pairs are length-capped by max_target_tokens.
        if not is_self and len(target_ids) > max_target_tokens:
            num_dropped += 1
            continue

        text = tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT_TEMPLATE},
             {"role": "user", "content": question}],
            tokenize=False, add_generation_prompt=True, enable_thinking=thinking_mode,
        )
        parts = text.split(SOFT_PROMPT_MARKER)
        if len(parts) != 2:
            raise ValueError("SYSTEM_PROMPT_TEMPLATE must contain the marker exactly once")

        examples.append({
            "before": tokenizer(parts[0], add_special_tokens=False)["input_ids"],
            "after": tokenizer(parts[1], add_special_tokens=False)["input_ids"],
            "target": target_ids + [tokenizer.convert_tokens_to_ids("<|eot_id|>")],
            "question": question,
            "answer": answer,
            "is_self_desc": is_self,
            "pos": persona["pos"],
            "persona_index": persona["persona_index"],
        })
    return examples, num_dropped


def split_examples(examples, val_fraction, min_pairs_for_split, seed):
    """Deterministically split examples into (train, val). Falls back to using all examples
    for both when there are too few to hold any out."""
    n = len(examples)
    if n < min_pairs_for_split:
        return list(examples), list(examples)  # in-sample fallback for data-poor personas
    g = torch.Generator()
    g.manual_seed(seed)
    perm = torch.randperm(n, generator=g).tolist()
    n_val = max(1, round(val_fraction * n))
    val = [examples[i] for i in perm[:n_val]]
    train = [examples[i] for i in perm[n_val:]]
    return train, val


# ==================== Soft Prompt Construction ====================


def init_soft_from_text(embed_layer, tokenizer, text, n_tokens, device):
    """Initialise an [n_tokens, hidden] fp32 leaf soft prompt from `text`'s own token
    embeddings (cycled to length), so it starts near the representation it should behave
    like. Used to warm-start each per-persona style from its description."""
    with torch.no_grad():
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if not ids:
            ids = [tokenizer.eos_token_id]
        reps = (n_tokens + len(ids) - 1) // len(ids)
        ids = (ids * reps)[:n_tokens]
        init = embed_layer(torch.tensor(ids, device=embed_layer.weight.device)).clone().float()
    return init.to(device).detach().requires_grad_(True)


def init_soft_random(embed_layer, n_tokens, device):
    """Initialise an [n_tokens, hidden] fp32 leaf soft prompt from random vocab-token
    embeddings (kept on the embedding manifold). Used for the shared begin/end frame, which
    has no natural text to warm-start from. Consumes the global torch RNG (seed it first)."""
    with torch.no_grad():
        ids = torch.randint(0, embed_layer.weight.shape[0], (n_tokens,), device=embed_layer.weight.device)
        init = embed_layer(ids).clone().float()
    return init.to(device).detach().requires_grad_(True)


def assemble_soft(begin, style, end):
    """The [begin][style][end] structure as one [K + nvt + K, hidden] tensor. When begin/style/
    end require grad this stays graph-connected, so a single autograd backward reaches all
    three; pass begin.detach()/end.detach() in stage 2 to freeze the shared frame."""
    return torch.cat([begin, style, end], dim=0)


def assemble_minibatch(embed_layer, batch, soft_prompts, device, dtype):
    """
    Build (inputs_embeds, attention_mask, labels) for a minibatch. Each example may use a
    DIFFERENT assembled soft prompt (a mixed stage-1 batch spans personas), so soft_prompts
    is a per-example list aligned with `batch`.

    Each sequence is embed(before) (+) soft (+) embed(after) (+) embed(target), right padded
    to the batch max. Labels are -100 everywhere except the target positions (LM loss over the
    answer only); the attention mask zeros out padding.
    """
    seqs, lengths, target_spans = [], [], []
    for ex, soft in zip(batch, soft_prompts):
        soft = soft.to(dtype)
        n_soft = soft.shape[0]
        before = embed_layer(torch.tensor(ex["before"], device=device))
        after = embed_layer(torch.tensor(ex["after"], device=device))
        target = embed_layer(torch.tensor(ex["target"], device=device))
        seq = torch.cat([before, soft, after, target], dim=0)
        seqs.append(seq)
        lengths.append(seq.shape[0])
        target_start = len(ex["before"]) + n_soft + len(ex["after"])
        target_spans.append((target_start, ex["target"]))

    max_len = max(lengths)
    hidden = seqs[0].shape[1]
    bsz = len(batch)

    inputs_embeds = torch.zeros((bsz, max_len, hidden), dtype=dtype, device=device)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long, device=device)
    for i, (seq, length, (tstart, target_ids)) in enumerate(zip(seqs, lengths, target_spans)):
        inputs_embeds[i, :length] = seq
        attention_mask[i, :length] = 1
        labels[i, tstart:tstart + len(target_ids)] = torch.tensor(target_ids, device=device)

    return inputs_embeds, attention_mask, labels


# ==================== Training / Evaluation ====================


def evaluate(model, embed_layer, examples, soft_for_example, device, dtype, batch_size):
    """
    Teacher-forced held-out metrics over `examples`: token-averaged cross-entropy loss (the
    early-stop signal) and next-token argmax accuracy. `soft_for_example(ex)` returns the
    assembled [begin][style][end] for that example's persona.
    """
    total_loss_tokens = 0.0
    total_tokens = 0
    total_correct = 0
    with torch.no_grad():
        for start in range(0, len(examples), batch_size):
            subset = examples[start:start + batch_size]
            softs = [soft_for_example(ex) for ex in subset]
            inputs_embeds, attention_mask, labels = assemble_minibatch(
                embed_layer, subset, softs, device, dtype
            )
            logits = model(inputs_embeds=inputs_embeds, attention_mask=attention_mask, use_cache=False).logits
            # Standard causal shift: logits at t predict token t+1.
            shift_logits = logits[:, :-1, :]
            shift_labels = labels[:, 1:]
            mask = shift_labels != -100
            n = int(mask.sum())
            if n == 0:
                continue
            flat_logits = shift_logits[mask]
            flat_labels = shift_labels[mask]
            loss = torch.nn.functional.cross_entropy(flat_logits.float(), flat_labels, reduction="sum")
            total_correct += int((flat_logits.argmax(dim=-1) == flat_labels).sum())
            total_loss_tokens += float(loss)
            total_tokens += n

    if total_tokens == 0:
        return float("inf"), 0.0
    return total_loss_tokens / total_tokens, total_correct / total_tokens


def train_phase(model, embed_layer, train_examples, val_examples, params, soft_for_example,
                hp, device, dtype, log_prefix=""):
    """
    One optimisation phase over `train_examples`, optimising the leaf tensors in `params`
    (begin/end/all-styles for stage 1, a single style for stage 2). `soft_for_example(ex)`
    assembles that example's [begin][style][end] from the live params, so a single backward
    updates every tensor that contributed to the batch. Held-out loss drives early stopping;
    the best checkpoint (a snapshot of every param) is restored at the end.

    Returns {best_loss, final_loss, final_token_accuracy, steps_trained}.
    """
    if not train_examples:
        return {"best_loss": None, "final_loss": None, "final_token_accuracy": None, "steps_trained": 0}
    if not val_examples:
        val_examples = train_examples  # in-sample fallback so early stopping has a signal

    optimizer = torch.optim.AdamW(params, lr=hp["learning_rate"], weight_decay=hp["weight_decay"])

    # Linear warmup then cosine decay to LR_MIN_RATIO * peak.
    warmup = max(1, int(hp["warmup_frac"] * hp["max_steps"]))
    floor = hp["lr_min_ratio"]

    def lr_lambda(step):  # step is 0-indexed by LambdaLR
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, hp["max_steps"] - warmup)
        return floor + 0.5 * (1 - floor) * (1 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    g = torch.Generator(device="cpu")
    g.manual_seed(hp["seed"])
    order = []

    def next_batch(bs):
        nonlocal order
        idxs = []
        while len(idxs) < bs:
            if not order:
                order = torch.randperm(len(train_examples), generator=g).tolist()
            idxs.append(order.pop())
        return [train_examples[i] for i in idxs]

    def snapshot():
        return [p.detach().cpu().clone() for p in params]

    def restore(state):
        with torch.no_grad():
            for p, s in zip(params, state):
                p.copy_(s.to(p.device))

    best_loss = float("inf")
    best_state = snapshot()
    evals_since_improve = 0
    steps_trained = 0
    bs = min(hp["batch_size"], len(train_examples))
    for step in range(1, hp["max_steps"] + 1):
        batch = next_batch(bs)
        softs = [soft_for_example(ex) for ex in batch]
        inputs_embeds, attention_mask, labels = assemble_minibatch(embed_layer, batch, softs, device, dtype)
        out = model(inputs_embeds=inputs_embeds, attention_mask=attention_mask, labels=labels, use_cache=False)
        loss = out.loss

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, hp["grad_clip_norm"])
        optimizer.step()
        scheduler.step()
        steps_trained = step

        if step % hp["eval_every"] == 0 or step == hp["max_steps"]:
            val_loss, val_acc = evaluate(model, embed_layer, val_examples, soft_for_example, device, dtype, hp["batch_size"])
            print(f"{log_prefix}  step {step:4d}  lr {scheduler.get_last_lr()[0]:.2e}  "
                  f"train_loss {loss.item():.4f}  val_loss {val_loss:.4f}  val_acc {val_acc:.3f}")
            if val_loss < best_loss - hp["early_stop_min_delta"]:
                best_loss = val_loss
                best_state = snapshot()
                evals_since_improve = 0
            else:
                evals_since_improve += 1
                if evals_since_improve >= hp["early_stop_patience"]:
                    print(f"{log_prefix}  early stop at step {step} (no improvement)")
                    break

    restore(best_state)
    final_loss, final_acc = evaluate(model, embed_layer, val_examples, soft_for_example, device, dtype, hp["batch_size"])
    return {
        "best_loss": best_loss if best_loss != float("inf") else final_loss,
        "final_loss": final_loss,
        "final_token_accuracy": final_acc,
        "steps_trained": steps_trained,
    }


def train_phase_epochs(model, embed_layer, train_examples, val_examples, params, soft_for_example,
                       hp, device, dtype, num_epochs, log_prefix=""):
    """
    Epoch-based optimisation phase (used for stage 1): run `num_epochs` FULL passes over
    train_examples -- reshuffled each epoch -- with NO early stopping and NO best-checkpoint
    selection. The weights after the final epoch are kept as-is. The LR schedule (warmup +
    cosine) spans the whole run (num_epochs x steps_per_epoch optimiser steps). A held-out
    loss is still evaluated once per epoch, but only for logging -- it never stops or rewinds
    training, and the val examples are never trained on.

    Returns {final_loss, final_token_accuracy, steps_trained, epochs_trained, steps_per_epoch}.
    """
    if not train_examples:
        return {"final_loss": None, "final_token_accuracy": None, "steps_trained": 0,
                "epochs_trained": 0, "steps_per_epoch": 0}
    eval_examples = val_examples if val_examples else train_examples

    bs = min(hp["batch_size"], len(train_examples))
    steps_per_epoch = max(1, math.ceil(len(train_examples) / bs))  # keep the partial last batch
    total_steps = max(1, num_epochs * steps_per_epoch)

    optimizer = torch.optim.AdamW(params, lr=hp["learning_rate"], weight_decay=hp["weight_decay"])

    # Linear warmup then cosine decay to LR_MIN_RATIO * peak, spanning the whole epoch run.
    warmup = max(1, int(hp["warmup_frac"] * total_steps))
    floor = hp["lr_min_ratio"]

    def lr_lambda(step):  # step is 0-indexed by LambdaLR
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return floor + 0.5 * (1 - floor) * (1 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    g = torch.Generator(device="cpu")
    g.manual_seed(hp["seed"])

    steps_trained = 0
    last_train_loss = float("nan")
    for epoch in range(1, num_epochs + 1):
        perm = torch.randperm(len(train_examples), generator=g).tolist()
        for b in range(steps_per_epoch):
            batch = [train_examples[i] for i in perm[b * bs:(b + 1) * bs]]
            softs = [soft_for_example(ex) for ex in batch]
            inputs_embeds, attention_mask, labels = assemble_minibatch(embed_layer, batch, softs, device, dtype)
            out = model(inputs_embeds=inputs_embeds, attention_mask=attention_mask, labels=labels, use_cache=False)
            loss = out.loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, hp["grad_clip_norm"])
            optimizer.step()
            scheduler.step()
            steps_trained += 1
            last_train_loss = loss.item()

        # One held-out eval per epoch, for visibility only (does not stop or select).
        val_loss, val_acc = evaluate(model, embed_layer, eval_examples, soft_for_example, device, dtype, hp["batch_size"])
        print(f"{log_prefix}  epoch {epoch:3d}/{num_epochs}  lr {scheduler.get_last_lr()[0]:.2e}  "
              f"train_loss {last_train_loss:.4f}  val_loss {val_loss:.4f}  val_acc {val_acc:.3f}")

    final_loss, final_acc = evaluate(model, embed_layer, eval_examples, soft_for_example, device, dtype, hp["batch_size"])
    return {
        "final_loss": final_loss,
        "final_token_accuracy": final_acc,
        "steps_trained": steps_trained,
        "epochs_trained": num_epochs,
        "steps_per_epoch": steps_per_epoch,
    }


def verify_persona(engine, probes, soft_assembled, thinking_mode, max_new_tokens):
    """
    Greedy-decode a few probe questions through the REAL inference path
    (Llama3Inference.generate(system_prompt=SYSTEM_PROMPT_TEMPLATE, soft_prompt_embeds=...)),
    which both gives a human-readable sample and proves the saved soft prompt round-trips:
    the marker in the system prompt is where the assembled [begin][style][end] is spliced.
    `probes` is a list of (question, reference_answer).
    """
    soft_eval = soft_assembled.detach()
    out = []
    for question, reference in probes:
        gen = engine.generate(
            prompt=question, system_prompt=SYSTEM_PROMPT_TEMPLATE, thinking_mode=thinking_mode,
            do_sample=False, max_new_tokens=max_new_tokens, soft_prompt_embeds=soft_eval,
        )
        out.append({"question": question, "decoded": gen["content"], "reference": reference})
    return out


# ==================== Saving ====================


def _persona_checkpoint(begin, style, end, persona, hp, metrics, verification):
    """Assemble the per-persona checkpoint dict. Key "soft_prompt" is the full
    cat([begin, style, end]) so it round-trips through Llama3Inference.generate(); the separate
    begin/style/end components are kept for analysis / recombination."""
    soft = assemble_soft(begin, style, end).detach().cpu().float()
    ckpt = {
        "soft_prompt": soft,  # [K + nvt + K, hidden] -- ready for engine.generate(soft_prompt_embeds=...)
        "begin": begin.detach().cpu().float(),
        "style": style.detach().cpu().float(),
        "end": end.detach().cpu().float(),
        "num_begin_tokens": begin.shape[0],
        "num_style_tokens": style.shape[0],
        "num_end_tokens": end.shape[0],
        "num_virtual_tokens": soft.shape[0],
        "hidden_size": soft.shape[1],
        "pos": persona["pos"],
        "persona_index": persona["persona_index"],
        "description": persona["description"],
        "model": MODEL_NAME,
        "marker": SOFT_PROMPT_MARKER,
        "system_prompt_template": SYSTEM_PROMPT_TEMPLATE,
        "self_description_question": SELF_DESCRIPTION_QUESTION,
        "thinking_mode": hp["thinking_mode"],
    }
    ckpt.update(metrics)
    ckpt["verification"] = verification
    return ckpt


def save_global(path, begin, end):
    """Persist the shared begin/end frame on its own (also embedded in every persona ckpt)."""
    torch.save({
        "begin": begin.detach().cpu().float(),
        "end": end.detach().cpu().float(),
        "num_begin_tokens": begin.shape[0],
        "num_end_tokens": end.shape[0],
        "hidden_size": begin.shape[1],
        "model": MODEL_NAME,
        "marker": SOFT_PROMPT_MARKER,
        "system_prompt_template": SYSTEM_PROMPT_TEMPLATE,
    }, path)


def write_index(output_dir, config, stage1_metrics, summaries):
    index = {
        "config": config,
        "stage1_joint": stage1_metrics,
        "personas": summaries,
        "usage": (
            "Load soft_prompt_<pos>.pt, then "
            "Llama3Inference.generate(prompt=question, system_prompt=ckpt['system_prompt_template'], "
            "soft_prompt_embeds=ckpt['soft_prompt'], thinking_mode=False, do_sample=...)."
        ),
    }
    path = os.path.join(output_dir, "index.json")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)
    return index


# ==================== Orchestration ====================


def run_training(device_id, hp, output_folder, max_personas=None, data_json=DATA_JSON,
                 dialogues_per_concept=DIALOGUES_PER_CONCEPT):
    from models.llama3_engine import Llama3Inference

    output_dir = os.path.join(HISTORY_DIR, output_folder)
    os.makedirs(output_dir, exist_ok=True)
    device = "cpu" if device_id == "cpu" else f"cuda:{int(device_id)}"

    if dialogues_per_concept < 1:
        raise ValueError("dialogues_per_concept must be positive")
    personas = load_personas(data_json, max_personas=max_personas,
                       dialogues_per_concept=dialogues_per_concept)

    print("=" * 70)
    print("Explore Training: two-stage [begin][style][end] persona soft prompts")
    print("=" * 70)
    print(f"  Model            : {MODEL_NAME}")
    print(f"  Device           : {device}")
    print(f"  Data             : {data_json}")
    print(f"  Personas         : {len(personas)}")
    print(f"  Structure        : begin={hp['num_begin_tokens']}  style={hp['num_style_tokens']}  "
          f"end={hp['num_begin_tokens']}  (total {2 * hp['num_begin_tokens'] + hp['num_style_tokens']} virtual tokens)")
    print(f"  LR               : {hp['learning_rate']} (warmup {hp['warmup_frac']}, cosine->{hp['lr_min_ratio']}x, wd {hp['weight_decay']})")
    print(f"  Stage1 epochs    : {hp['stage1_epochs']} (full passes, no early stop)   Stage2 max steps : {hp['stage2_max_steps']}")
    print(f"  Batch size       : {hp['batch_size']}   Val fraction : {hp['val_fraction']}")
    print(f"  Output dir       : {output_dir}")
    print("=" * 70)

    # ---- Load the frozen model ----
    print(f"[Main] Loading frozen Llama-3-8B on {device}...")
    engine = Llama3Inference(model_name=MODEL_NAME, device=device)
    engine.model.requires_grad_(False)
    engine.model.eval()
    model, tokenizer = engine.model, engine.tokenizer
    embed_layer = model.get_input_embeddings()
    dtype = embed_layer.weight.dtype
    torch.manual_seed(hp["seed"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(hp["seed"])
    print(f"[Main] Model loaded (frozen, dtype={dtype}).")

    # ---- Build per-persona examples + train/val split ----
    all_train, all_val = [], []
    for p in personas:
        examples, num_dropped = build_examples(tokenizer, p, hp["max_target_tokens"], hp["thinking_mode"])
        qa_examples = [e for e in examples if not e["is_self_desc"]]
        self_examples = [e for e in examples if e["is_self_desc"]]
        # The self-introduction anchor is mandatory: only qa_pairs are held out, and the anchor
        # is prepended to TRAIN. This guarantees it appears in BOTH stage 1's pooled train set
        # (all_train) and stage 2's per-persona train set (p["train"]); it never enters val.
        if not self_examples:
            raise RuntimeError(f"persona {p['pos']} (idx {p['persona_index']}): self-introduction "
                               "anchor missing -- build_examples must always emit it")
        train, val = split_examples(qa_examples, hp["val_fraction"], hp["min_pairs_for_split"], hp["seed"] + p["pos"])
        train = self_examples + train  # anchor first; always in train for both stages
        # Enforce the invariant: every anchor is in train, none leaked into val.
        assert sum(e["is_self_desc"] for e in train) == len(self_examples)
        assert not any(e["is_self_desc"] for e in val)
        p["train"], p["val"], p["num_dropped"] = train, val, num_dropped
        all_train.extend(train)
        all_val.extend(val)
        print(f"[Main] persona {p['pos']} (idx {p['persona_index']}) '{p['description'][:48]}': "
              f"{len(train)} train (incl. {len(self_examples)} self-desc anchor) / {len(val)} val, "
              f"dropped {num_dropped} long")
    # Both stages train on the anchors: stage 1 over all_train, stage 2 over each p["train"].
    n_anchors = sum(e["is_self_desc"] for e in all_train)
    print(f"[Main] self-introduction anchors in stage-1 pooled train: {n_anchors}/{len(personas)} "
          f"(one per persona); stage-2 trains each persona on its own anchor too.")

    # ---- Initialise soft prompts ----
    # begin/end: random vocab embeddings (no natural text). style_p: warm-start from the
    # persona description's own token embeddings.
    begin = init_soft_random(embed_layer, hp["num_begin_tokens"], device)
    end = init_soft_random(embed_layer, hp["num_begin_tokens"], device)
    styles = [init_soft_from_text(embed_layer, tokenizer, p["description"], hp["num_style_tokens"], device)
              for p in personas]

    # ==================== Stage 1: joint training ====================
    print("\n" + "=" * 70)
    print(f"[Stage 1] Joint training begin + end + {len(styles)} styles on {len(all_train)} "
          f"pooled examples ({len(all_val)} val)")
    print("=" * 70)
    params1 = [begin, end] + styles
    soft_for_example_1 = lambda ex: assemble_soft(begin, styles[ex["pos"]], end)
    stage1_metrics = train_phase_epochs(model, embed_layer, all_train, all_val, params1,
                                        soft_for_example_1, hp, device, dtype,
                                        num_epochs=hp["stage1_epochs"], log_prefix="[Stage1]")
    print(f"[Stage 1] done: {stage1_metrics['epochs_trained']} epochs x "
          f"{stage1_metrics['steps_per_epoch']} steps = {stage1_metrics['steps_trained']} steps  "
          f"final_val_loss={stage1_metrics['final_loss']:.4f}  "
          f"final_val_acc={stage1_metrics['final_token_accuracy']:.3f}")

    # Intermediate snapshot (crash safety + analysis): begin/end + all styles after stage 1.
    torch.save({
        "begin": begin.detach().cpu().float(),
        "end": end.detach().cpu().float(),
        "styles": [s.detach().cpu().float() for s in styles],
        "persona_index": [p["persona_index"] for p in personas],
        "descriptions": [p["description"] for p in personas],
        "stage1_metrics": stage1_metrics,
    }, os.path.join(output_dir, "stage1_checkpoint.pt"))

    # ==================== Stage 2: per-persona refine (begin/end frozen) ====================
    print("\n" + "=" * 70)
    print("[Stage 2] Freezing begin/end; refining each style individually")
    print("=" * 70)
    begin_frozen = begin.detach()  # constant: no grad flows into the shared frame in stage 2
    end_frozen = end.detach()
    hp2 = {**hp, "max_steps": hp["stage2_max_steps"]}
    for p in personas:
        style = styles[p["pos"]]
        # default-arg binding pins this persona's style into the closure (avoids late binding)
        soft_for_example_2 = lambda ex, style=style: assemble_soft(begin_frozen, style, end_frozen)
        print(f"[Stage 2] persona {p['pos']} '{p['description'][:40]}' "
              f"({len(p['train'])} train / {len(p['val'])} val)")
        p["stage2_metrics"] = train_phase(model, embed_layer, p["train"], p["val"], [style],
                                          soft_for_example_2, hp2, device, dtype, f"[Stage2 p{p['pos']}]")

    # ==================== Verify + Save ====================
    print("\n" + "=" * 70)
    print("[Save] Verifying (greedy decode through the real inference path) and saving")
    print("=" * 70)
    summaries = []
    for p in personas:
        style = styles[p["pos"]]
        soft = assemble_soft(begin_frozen, style, end_frozen)

        # Probe with held-out questions + the self-introduction question (target = description).
        probes = [(ex["question"], ex["answer"]) for ex in p["val"][:hp["num_verify_samples"]]]
        probes.append((SELF_DESCRIPTION_QUESTION, p["description"]))
        verification = verify_persona(engine, probes, soft, hp["thinking_mode"], hp["verify_max_new_tokens"])

        metrics = {
            "num_train_examples": len(p["train"]),
            "num_val_examples": len(p["val"]),
            "num_dropped_long": p["num_dropped"],
            "stage1_joint_final_loss": stage1_metrics["final_loss"],
            "stage2_best_loss": p["stage2_metrics"]["best_loss"],
            "stage2_final_loss": p["stage2_metrics"]["final_loss"],
            "stage2_final_token_accuracy": p["stage2_metrics"]["final_token_accuracy"],
            "stage2_steps_trained": p["stage2_metrics"]["steps_trained"],
        }
        ckpt = _persona_checkpoint(begin, style, end, p, hp, metrics, verification)
        out_path = os.path.join(output_dir, f"soft_prompt_{p['pos']:03d}.pt")
        torch.save(ckpt, out_path)

        loss_str = "n/a" if metrics["stage2_final_loss"] is None else f"{metrics['stage2_final_loss']:.4f}"
        print(f"[Save] persona {p['pos']} '{p['description'][:36]}' -> {os.path.basename(out_path)} "
              f"(stage2_val_loss={loss_str})")
        for v in verification:
            print(f"         probe gen: {v['decoded'][:60]!r}")

        summaries.append({
            "pos": p["pos"],
            "persona_index": p["persona_index"],
            "description": p["description"],
            "path": os.path.relpath(out_path, output_dir),
            **metrics,
        })

    save_global(os.path.join(output_dir, "global_soft_prompt.pt"), begin, end)

    config = {
        "model": MODEL_NAME,
        "device": device,
        "data": str(data_json),
        "dialogues_per_concept": dialogues_per_concept,
        "num_personas": len(personas),
        "num_begin_tokens": hp["num_begin_tokens"],
        "num_style_tokens": hp["num_style_tokens"],
        "num_end_tokens": hp["num_begin_tokens"],
        "num_virtual_tokens": 2 * hp["num_begin_tokens"] + hp["num_style_tokens"],
        "marker": SOFT_PROMPT_MARKER,
        "system_prompt_template": SYSTEM_PROMPT_TEMPLATE,
        "self_description_question": SELF_DESCRIPTION_QUESTION,
        "thinking_mode": hp["thinking_mode"],
        "learning_rate": hp["learning_rate"],
        "weight_decay": hp["weight_decay"],
        "warmup_frac": hp["warmup_frac"],
        "lr_min_ratio": hp["lr_min_ratio"],
        "stage1_epochs": hp["stage1_epochs"],
        "stage2_max_steps": hp["stage2_max_steps"],
        "batch_size": hp["batch_size"],
        "val_fraction": hp["val_fraction"],
        "max_target_tokens": hp["max_target_tokens"],
        "eval_every": hp["eval_every"],
        "early_stop_patience": hp["early_stop_patience"],
        "grad_clip_norm": hp["grad_clip_norm"],
        "seed": hp["seed"],
    }
    write_index(output_dir, config, stage1_metrics, summaries)

    print("\n" + "=" * 70)
    print("Explore Training complete!")
    print("=" * 70)
    print(f"  Personas trained : {len(personas)}")
    print(f"  Stage1 joint final val loss : {stage1_metrics['final_loss']:.4f} "
          f"({stage1_metrics['epochs_trained']} epochs)")
    s2 = [p["stage2_metrics"]["best_loss"] for p in personas if p["stage2_metrics"]["best_loss"] is not None]
    if s2:
        print(f"  Stage2 mean best val loss  : {sum(s2) / len(s2):.4f}")
    print(f"  Saved to        : {output_dir}")
    print(f"    soft_prompt_<pos>.pt (per persona), global_soft_prompt.pt, "
          f"stage1_checkpoint.pt, index.json")
    print("=" * 70)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Two-stage [begin][style][end] persona soft-prompt training (single GPU).")
    parser.add_argument("--data_json", default=DATA_JSON, help="Path to concept-conditioned training pairs.")
    parser.add_argument("--dialogues_per_concept", type=int, default=DIALOGUES_PER_CONCEPT,
                        help="Maximum ordinary dialogues per seed, before adding its probe.")
    parser.add_argument("--device", default=0,
                        help="GPU index (default: 0), or cpu for a small smoke run")
    parser.add_argument("--num_begin_tokens", type=int, default=NUM_BEGIN_TOKENS,
                        help=f"K shared begin/end virtual tokens, each (default: {NUM_BEGIN_TOKENS})")
    parser.add_argument("--num_style_tokens", type=int, default=NUM_STYLE_TOKENS,
                        help=f"Per-persona style virtual tokens (default: {NUM_STYLE_TOKENS})")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE,
                        help=f"AdamW peak learning rate (default: {LEARNING_RATE})")
    parser.add_argument("--stage1_epochs", type=int, default=STAGE1_EPOCHS,
                        help=f"Full passes over the pooled data for the joint stage, no early "
                             f"stop (default: {STAGE1_EPOCHS})")
    parser.add_argument("--stage2_max_steps", type=int, default=STAGE2_MAX_STEPS,
                        help=f"Max optimiser steps per persona for the refine stage (default: {STAGE2_MAX_STEPS})")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE,
                        help=f"Examples per optimiser step (default: {BATCH_SIZE})")
    parser.add_argument("--val_fraction", type=float, default=VAL_FRACTION,
                        help=f"Held-out fraction per persona for eval / early stop (default: {VAL_FRACTION})")
    parser.add_argument("--eval_every", type=int, default=EVAL_EVERY,
                        help=f"Evaluate held-out loss every N steps (default: {EVAL_EVERY})")
    parser.add_argument("--early_stop_patience", type=int, default=EARLY_STOP_PATIENCE,
                        help=f"Stop after this many non-improving evals (default: {EARLY_STOP_PATIENCE})")
    parser.add_argument("--max_target_tokens", type=int, default=MAX_TARGET_TOKENS,
                        help=f"Drop answers longer than this many tokens (default: {MAX_TARGET_TOKENS})")
    parser.add_argument("--seed", type=int, default=SEED, help=f"Random seed (default: {SEED})")
    parser.add_argument("--output_folder", type=str, default=None,
                        help=f"Output folder under {HISTORY_DIR} (default: {OUTPUT_FOLDER_TEMPLATE})")
    parser.add_argument("--max_personas", type=int, default=None,
                        help="Only train the first N personas (debugging)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    hp = {
        "num_begin_tokens": args.num_begin_tokens,
        "num_style_tokens": args.num_style_tokens,
        "learning_rate": args.lr,
        "stage1_epochs": args.stage1_epochs,
        "stage2_max_steps": args.stage2_max_steps,
        "batch_size": args.batch_size,
        "warmup_frac": WARMUP_FRAC,
        "lr_min_ratio": LR_MIN_RATIO,
        "weight_decay": WEIGHT_DECAY,
        "val_fraction": args.val_fraction,
        "min_pairs_for_split": MIN_PAIRS_FOR_SPLIT,
        "eval_every": args.eval_every,
        "early_stop_patience": args.early_stop_patience,
        "early_stop_min_delta": EARLY_STOP_MIN_DELTA,
        "grad_clip_norm": GRAD_CLIP_NORM,
        "max_target_tokens": args.max_target_tokens,
        "num_verify_samples": NUM_VERIFY_SAMPLES,
        "verify_max_new_tokens": VERIFY_MAX_NEW_TOKENS,
        "thinking_mode": THINKING_MODE,
        "seed": args.seed,
    }
    output_folder = args.output_folder or OUTPUT_FOLDER_TEMPLATE.format(
        num_begin_tokens=args.num_begin_tokens, num_style_tokens=args.num_style_tokens)
    run_training(device_id=args.device, hp=hp, output_folder=output_folder, max_personas=args.max_personas,
                 data_json=args.data_json, dialogues_per_concept=args.dialogues_per_concept)
