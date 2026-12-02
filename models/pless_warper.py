"""p-less sampling logits warper (Tan, Wu & Howard, "p-less Sampling: A Robust
Hyperparameter-Free Approach for LLM Decoding", ICLR 2026; repo-root p-less.pdf).

At each decoding step, AFTER temperature scaling, the truncation threshold is

    L[P] = sum_v P(v | x_{<t})^2

i.e. the collision probability of the post-temperature distribution (equivalently
exp(-H_2), the exponential of the negative Renyi entropy of order 2 -- paper Eq. 2/8).
Only tokens with P(v) >= L[P] survive (paper Eq. 3); generate()'s softmax then
renormalizes over the survivors (paper Eq. 4). There is NO hyperparameter. This is
the base p-less method, not the relaxed p-less_norm variant (paper Sec. 3.2).

Since L[P] = sum_v p_v^2 <= p_max * sum_v p_v = p_max, the top-1 token always
survives in exact arithmetic; the explicit top-1 guard below only papers over
float rounding when the distribution is near one-hot (p_max ~ 1.0).

Callers that want pure p-less must disable the other truncations (top_p=1.0,
top_k=0) so the merged HF processor list is exactly [temperature, p-less]:
transformers appends custom processors after the built-in ones, and top-p/top-k
warpers are skipped entirely at those neutral values.
"""

import torch
from transformers import LogitsProcessor


class PLessLogitsWarper(LogitsProcessor):
    def __call__(self, input_ids, scores):
        # fp32 for the sum of squares: bf16 resolution (~2^-8 relative) is too coarse
        # for a threshold that lives near p_max^2 on peaked distributions.
        probs = torch.softmax(scores.float(), dim=-1)
        threshold = probs.pow(2).sum(dim=-1, keepdim=True)
        # The paper's rule is P(v) >= L[P]. The fp32 pairwise sum over a ~150k vocab
        # carries ~1e-6 relative error, so an exact `probs < threshold` comparison can
        # drop tokens that tie with the threshold mathematically (e.g. a uniform
        # distribution, where every p_v == L[P]). A 1e-4 relative slack is far below
        # any algorithmically meaningful margin but safely absorbs the rounding.
        tokens_to_remove = probs < threshold * (1.0 - 1e-4)
        # second float guard: never truncate the argmax token (see module docstring)
        tokens_to_remove.scatter_(-1, probs.argmax(dim=-1, keepdim=True), False)
        return scores.masked_fill(tokens_to_remove, float("-inf"))
