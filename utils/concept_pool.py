"""Concept elicitation for the Mixture of Concepts baseline."""


def generate_task_pools(task_ids, count, engine, generate, batch_prompt, supplement_prompt,
                        temperature, top_p, top_k):
    """Elicit a fresh set for each task from the model being evaluated."""
    pools = {}
    for task_id in task_ids:
        concepts = generate(engine, count, batch_prompt, supplement_prompt, temperature,
                            top_p, top_k, log_prefix=f"[task {task_id}]")
        if len(concepts) != count:
            raise RuntimeError(f"Task {task_id}: elicited {len(concepts)} distinct concepts, expected {count}.")
        pools[task_id] = concepts
    return pools
