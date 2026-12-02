import torch
from transformers import AutoTokenizer, LogitsProcessorList
from models.qwen3 import Qwen3Config, Qwen3ForCausalLM
from models.pless_warper import PLessLogitsWarper
from models.paper_config import QWEN_MODEL, SOFT_PROMPT_MARKER

# Placeholder inside a prompt where trained P-Tuning soft prompt embeddings are spliced
# in (see baseptuning.py). The marker text never reaches the model: the prompt is split
# at the marker after chat templating and the virtual-token embeddings are inserted.


def _flash_attn_available() -> bool:
    try:
        import flash_attn  # noqa: F401
        return True
    except Exception:
        return False


class Qwen3Inference():
    def __init__(self, model_name=QWEN_MODEL, device="cuda:0"):
        # load the tokenizer and the local Qwen3 model implementation
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.config = Qwen3Config.from_pretrained(model_name)
        # Use FlashAttention-2 if installed (A100/H100 supported); else eager.
        # FA2 requires fp16/bf16; dtype="auto" picks bf16 from Qwen3 config.
        attn_impl = "flash_attention_2" if str(device).startswith("cuda") and _flash_attn_available() else "eager"
        self.model = Qwen3ForCausalLM.from_pretrained(
            model_name,
            config=self.config,
            dtype="auto",
            device_map=device,
            attn_implementation=attn_impl,
        )
        self.device = device

    @staticmethod
    def load_soft_prompt(path):
        """
        Load a soft prompt checkpoint trained by baseptuning.py.
        Returns the full checkpoint dict; the embedding matrix is in key "soft_prompt"
        with shape [num_virtual_tokens, hidden_size].
        """
        return torch.load(path, map_location="cpu")

    def _build_soft_prompt_inputs(self, text, soft_prompt_embeds):
        """
        Split the chat-templated text at every SOFT_PROMPT_MARKER occurrence and
        interleave the soft prompt embeddings with the embeddings of the text tokens.
        Returns (inputs_embeds, attention_mask) ready for model.generate().
        """
        embed_layer = self.model.get_input_embeddings()
        device = embed_layer.weight.device
        soft = soft_prompt_embeds.to(device=device, dtype=embed_layer.weight.dtype)
        if soft.dim() != 2:
            raise ValueError(f"soft_prompt_embeds must be [num_virtual_tokens, hidden], got {tuple(soft.shape)}")

        segments = []
        for i, part in enumerate(text.split(SOFT_PROMPT_MARKER)):
            if i > 0:
                segments.append(soft)
            if part:
                ids = self.tokenizer(part, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)
                segments.append(embed_layer(ids)[0])
        inputs_embeds = torch.cat(segments, dim=0).unsqueeze(0)
        attention_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=device)
        return inputs_embeds, attention_mask

    def generate(self, prompt, thinking_mode, do_sample=False, temperature=1.0, top_p=0.95, top_k=100, max_new_tokens=32768, soft_prompt_embeds=None, verbose=False, system_prompt=None, min_p=None, pless=False):
        # min_p (optional): HF min-p sampling (Nguyen et al. 2024). None keeps the
        # sampler exactly as before; callers that want pure min-p should pass
        # top_p=1.0 and top_k=0 alongside it so the other truncations are disabled.
        # pless (optional): p-less sampling (Tan et al. 2026), a hyperparameter-free
        # truncation applied after temperature via a custom logits processor (HF merges
        # custom processors after the built-in warpers). Same caveat: pass top_p=1.0
        # and top_k=0 for pure p-less. See models/pless_warper.py.
        extra_sampling = {} if min_p is None else {"min_p": min_p}
        if pless:
            extra_sampling["logits_processor"] = LogitsProcessorList([PLessLogitsWarper()])
        # prepare the model input
        # prompt = "Give me a short introduction to large language model."
        if system_prompt:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ]
        else:
            messages = [
                {"role": "user", "content": prompt}
            ]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=thinking_mode # Switches between thinking and non-thinking modes. Default is True.
        )

        if soft_prompt_embeds is not None:
            # P-Tuning path: splice the trained virtual-token embeddings in at the
            # SOFT_PROMPT_MARKER position(s) and generate from inputs_embeds.
            if SOFT_PROMPT_MARKER not in text:
                raise ValueError(f"soft_prompt_embeds given but prompt contains no {SOFT_PROMPT_MARKER!r} marker")
            inputs_embeds, attention_mask = self._build_soft_prompt_inputs(text, soft_prompt_embeds)
            generated_ids = self.model.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                **extra_sampling,
            )
            # With inputs_embeds (and no input_ids) generate returns only the new tokens
            output_ids = generated_ids[0].tolist()
        else:
            model_inputs = self.tokenizer([text], add_special_tokens=False, return_tensors="pt").to(self.device)

            # conduct text completion
            generated_ids = self.model.generate(
                **model_inputs,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                **extra_sampling,
            )
            output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()

        # parsing thinking content
        try:
            # rindex finding 151668 (</think>)
            index = len(output_ids) - output_ids[::-1].index(151668)
        except ValueError:
            index = 0

        thinking_content = self.tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
        content = self.tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")

        if verbose:
            print("thinking content:", thinking_content)
            print("content:", content)
            
        results = {
            "thinking_content": thinking_content,
            "content": content
        }
        return results





if __name__ == "__main__":
    # debug
    model_name = QWEN_MODEL
    device = "cuda:0"
    THINKING_MODE = True

    # Initialize the model with default settings
    engine = Qwen3Inference(
        model_name=model_name,
        device=device
    )

    # Test prompt
    test_prompt = "Give me a short introduction to large language models."

    print("=" * 60)
    print(f"Prompt: {test_prompt}")
    print(f"Model: {model_name}")
    print(f"Device: {device}")
    print(f"Thinking Mode: {THINKING_MODE}")
    print("=" * 60)

    # Run generation
    results = engine.generate(prompt=test_prompt, thinking_mode=THINKING_MODE)

    print("\n" + "=" * 60)
    print("Generation Complete!")
    print("=" * 60)
    print(f"Thinking Content:\n{results['thinking_content']}")
    print("-" * 60)
    print(f"Content:\n{results['content']}")
