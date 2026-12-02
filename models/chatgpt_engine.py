import os
import time

from openai import AzureOpenAI

# The deployment name can be mapped to a resource-specific name in Azure.
ENDPOINT = os.environ.get("AZURE_OPENAI_ENDPOINT")
API_VERSION = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
_API_KEY_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "API_GPT.txt"
)


def _load_api_key() -> str:
    key = os.environ.get("AZURE_OPENAI_API_KEY")
    if not key and os.path.isfile(_API_KEY_PATH):
        with open(_API_KEY_PATH, encoding="utf-8") as file:
            key = file.read().strip()
    if not key:
        raise ValueError("Set AZURE_OPENAI_API_KEY or provide API_GPT.txt in the repository root")
    return key


class ChatGPTInference():
    def __init__(self, model_name, endpoint=ENDPOINT, api_version=API_VERSION, max_retries=5, retry_interval=60):
        # `model_name` is the Azure deployment name (e.g. "gpt-5.3-chat").
        # No weights are loaded; we just hold an API client.
        self.model_name = model_name
        self.deployment = os.environ.get("AZURE_OPENAI_DEPLOYMENT", model_name) if model_name == "gpt-5.4" else model_name
        # Failed calls are retried `max_retries` times, waiting `retry_interval`
        # seconds between attempts (failures are usually timeouts / rate limits).
        self.max_retries = max_retries
        self.retry_interval = retry_interval
        if not endpoint:
            raise ValueError("Set AZURE_OPENAI_ENDPOINT to your Azure OpenAI resource URL")
        self.client = AzureOpenAI(
            api_version=api_version,
            azure_endpoint=endpoint,
            api_key=_load_api_key(),
        )

    def generate(self, prompt, max_new_tokens=32768, verbose=False, system_prompt=None,
                 temperature=None, top_p=None):
        messages = [{"role": "user", "content": prompt}]
        if system_prompt:
            messages.insert(0, {"role": "system", "content": system_prompt})

        kwargs = {
            "model": self.deployment,
            "messages": messages,
            "max_completion_tokens": max_new_tokens,
        }

        if temperature is not None:
            kwargs["temperature"] = temperature
        if top_p is not None:
            kwargs["top_p"] = top_p
        if (temperature is not None or top_p is not None) and self.model_name == "gpt-5.4":
            kwargs["reasoning_effort"] = "none"

        # On API failure retry up to max_retries times; if all attempts fail,
        # return the error in the result instead of raising so that one bad
        # call cannot kill the caller's whole batch.
        last_error = None
        for attempt in range(1 + self.max_retries):
            if attempt > 0:
                print(f"[ChatGPTInference] Retrying in {self.retry_interval}s "
                      f"(retry {attempt}/{self.max_retries})...")
                time.sleep(self.retry_interval)
            try:
                response = self.client.chat.completions.create(**kwargs)
                message = response.choices[0].message

                content = (message.content or "").strip("\n")

                if verbose:
                    print("content:", content)

                return {"content": content, "error": None}
            except Exception as e:
                last_error = f"{type(e).__name__}: {e}"
                print(f"[ChatGPTInference] API call failed "
                      f"(attempt {attempt + 1}/{1 + self.max_retries}): {last_error}")

        return {"content": "", "error": last_error}


class ChatGPTFallbackInference():
    """Chat completions adapter with an optional, explicitly selected fallback deployment."""

    def __init__(self, model_name="gpt-5.4", fallback_model=None,
                 endpoint=ENDPOINT, api_version=API_VERSION,
                 max_retries=5, retry_interval=60,
                 primary_max_retries=0, primary_retry_interval=10):
        self.model_name = model_name
        self.fallback_model = fallback_model if fallback_model != model_name else None
        self.primary = ChatGPTInference(
            model_name, endpoint=endpoint, api_version=api_version,
            max_retries=primary_max_retries if self.fallback_model else max_retries,
            retry_interval=primary_retry_interval if self.fallback_model else retry_interval)
        self.fallback = None
        if self.fallback_model:
            self.fallback = ChatGPTInference(
                self.fallback_model, endpoint=endpoint, api_version=api_version,
                max_retries=max_retries, retry_interval=retry_interval)

    def generate(self, prompt, do_sample=False, temperature=1.0, top_p=0.95, top_k=100,
                 max_new_tokens=32768, verbose=False,
                 system_prompt=None,
                 thinking_budget=0, thinking_mode=None, **kwargs):
        # Azure chat completions exposes temperature and top_p. It has no top_k argument.
        settings = {"temperature": temperature if do_sample else 0.0, "top_p": top_p}
        result = self.primary.generate(
            prompt, max_new_tokens=max_new_tokens, verbose=verbose, system_prompt=system_prompt,
            **settings)
        if not result.get("error"):
            return result
        if self.fallback is None:
            return result
        print(f"[ChatGPTFallbackInference] primary '{self.model_name}' failed "
              f"({result.get('error')}); retrying on fallback '{self.fallback_model}'.")
        return self.fallback.generate(
            prompt, max_new_tokens=max_new_tokens, verbose=verbose, system_prompt=system_prompt)


if __name__ == "__main__":
    # debug
    model_name = "gpt-5.4"

    # Initialize the API client with default settings
    engine = ChatGPTInference(model_name=model_name)

    # Test prompt
    test_prompt = "Give me a short introduction to large language models."

    print("=" * 60)
    print(f"Prompt: {test_prompt}")
    print(f"Model: {model_name}")
    print(f"Endpoint: {ENDPOINT}")
    print("=" * 60)

    # Run generation
    results = engine.generate(prompt=test_prompt)

    print("\n" + "=" * 60)
    print("Generation Complete!")
    print("=" * 60)
    print(f"Content:\n{results['content']}")
