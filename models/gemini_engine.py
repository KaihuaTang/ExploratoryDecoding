import os
import random
import time

from google import genai
from google.genai.types import GenerateContentConfig, HttpOptions, ThinkingConfig

# API keys live next to the project root, same convention as API_GPT.txt.
# The file holds ONE key per line; multiple keys let us spread requests across
# accounts/quotas so no single key takes all the load.
_API_KEY_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "API_Gemini.txt"
)


def _load_api_keys() -> list:
    key = os.environ.get("GEMINI_API_KEY")
    if key:
        return [key]
    if not os.path.isfile(_API_KEY_PATH):
        raise ValueError("Set GEMINI_API_KEY or provide API_Gemini.txt in the repository root")
    # The file may contain one key per line.
    with open(_API_KEY_PATH, "r", encoding="utf-8") as f:
        keys = [line.strip() for line in f if line.strip()]
    if not keys:
        raise ValueError(f"No API keys found in {_API_KEY_PATH}")
    return keys


class GeminiInference():
    def __init__(self, model_name, api_version="v1beta", max_retries=5, retry_interval=60):
        # `model_name` is the Gemini model id (e.g. "gemini-2.5-flash").
        # No weights are loaded; we just hold an API client.
        self.model_name = model_name
        # Failed calls are retried `max_retries` times, waiting `retry_interval`
        # seconds between attempts (failures are usually timeouts / rate limits).
        self.max_retries = max_retries
        self.retry_interval = retry_interval
        # Use the Gemini Developer API (generativelanguage.googleapis.com) with an
        # API key. Do NOT enable Vertex/enterprise routing here: that sends requests
        # to aiplatform.googleapis.com, which rejects this key (API_KEY_SERVICE_BLOCKED).
        # Build one client per key and rotate between them per call to spread load.
        self.api_keys = _load_api_keys()
        # timeout (ms): without it a dead SSL connection blocks forever (observed
        # 2026-07-02: scoring threads hung >30 min after a transient API outage,
        # deadlocking the whole experiment); with it the call raises and the normal
        # retry path takes over.
        self._clients = [
            genai.Client(api_key=key,
                         http_options=HttpOptions(api_version=api_version, timeout=120_000))
            for key in self.api_keys
        ]
        # Round-robin from a random start: callers run in separate processes
        # (ProcessPoolExecutor), so a random offset stops every worker from
        # hammering the first key before moving on.
        self._next_idx = random.randrange(len(self._clients))

    def _next_client(self):
        # Hand out the next key in round-robin order, advancing the cursor.
        client = self._clients[self._next_idx % len(self._clients)]
        self._next_idx += 1
        return client

    def generate(self, prompt, do_sample=False, temperature=1.0, top_p=0.95, top_k=100, max_new_tokens=32768, verbose=False, system_prompt=None, thinking_budget=0):
        # Mirror the Qwen3 engine: when do_sample is False decode greedily
        # (temperature 0); otherwise honour the supplied sampling params.
        if do_sample:
            sampling = {"temperature": temperature, "top_p": top_p, "top_k": top_k}
        else:
            sampling = {"temperature": 0.0}

        # Control the 2.5-flash "thinking" budget. Default 0 disables it: our use
        # is scoring (valid/compliance), where reasoning only adds latency/cost --
        # and with thinking on, a small max_output_tokens gets eaten by reasoning
        # before any answer is produced. Pass an int budget to cap it, or None to
        # leave the model default (dynamic). Ignored if the model has no thinking.
        extra = {}
        if thinking_budget == 0 and self.model_name.startswith("gemini-3"):
            extra["thinking_config"] = ThinkingConfig(thinking_level="minimal")
        elif thinking_budget is not None:
            extra["thinking_config"] = ThinkingConfig(thinking_budget=thinking_budget)

        config = GenerateContentConfig(
            system_instruction=system_prompt,
            max_output_tokens=max_new_tokens,
            **sampling,
            **extra,
        )

        # On API failure retry up to max_retries times; if all attempts fail,
        # return the error in the result instead of raising so that one bad
        # call cannot kill the caller's whole batch.
        last_error = None
        for attempt in range(1 + self.max_retries):
            if attempt > 0:
                print(f"[GeminiInference] Retrying in {self.retry_interval}s "
                      f"(retry {attempt}/{self.max_retries})...")
                time.sleep(self.retry_interval)
            # Pick the next key per attempt: spreads load, and a retry lands on a
            # different key (failures are usually that key's rate limit / timeout).
            client = self._next_client()
            try:
                response = client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=config,
                )
                content = (response.text or "").strip("\n")

                if verbose:
                    print("content:", content)

                return {"content": content, "error": None}
            except Exception as e:
                last_error = f"{type(e).__name__}: {e}"
                print(f"[GeminiInference] API call failed "
                      f"(attempt {attempt + 1}/{1 + self.max_retries}): {last_error}")

        return {"content": "", "error": last_error}


if __name__ == "__main__":
    # debug
    model_name = "gemini-3.1-flash-lite"

    # Initialize the API client with default settings
    engine = GeminiInference(model_name=model_name)

    # Test prompt
    test_prompt = "Give me a short introduction to large language models."

    print("=" * 60)
    print(f"Prompt: {test_prompt}")
    print(f"Model: {model_name}")
    print("=" * 60)

    # Run generation
    results = engine.generate(prompt=test_prompt)

    print("\n" + "=" * 60)
    print("Generation Complete!")
    print("=" * 60)
    print(f"Content:\n{results['content']}")
