"""JSON generation for session notes and self-study questions."""

import json
from statecompiler.data.choices import LocalGenerator


class LocalJSON:
    def __init__(self, server="http://127.0.0.1:8080"):
        self.client = LocalGenerator(server)
        self.identity = {"model": self.client.model, "server": self.client.model_info()}

    def complete(self, prompts, *, seed=42, max_tokens=4096, workers=4, temperature=0.0):
        """One reply per prompt, in order. Requests run in parallel on the
        server's slots; each keeps its own position-dependent seed. A failed
        request returns its exception instead of a payload."""
        from concurrent.futures import ThreadPoolExecutor

        def one(item):
            index, prompt = item
            try:
                return self.client.complete(prompt, seed + index, max_tokens, temperature=temperature)
            except (ValueError, KeyError, TypeError, OSError) as error:
                return error

        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(one, enumerate(prompts)))


class TransformersJSON:
    def __init__(self):
        import torch
        from huggingface_hub import HfApi
        from transformers import pipeline
        model_id = "LiquidAI/LFM3-1.7B"
        commit = HfApi().model_info(model_id).sha
        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
        self.pipe = pipeline("text-generation", model=model_id, revision=commit,
                             trust_remote_code=True, dtype=dtype, device=0 if torch.cuda.is_available() else -1)
        self.identity = {"model": model_id, "revision": commit, "dtype": str(dtype), "enable_thinking": False}

    def complete(self, prompts, *, seed=42, max_tokens=4096, temperature=0.0):
        from transformers import set_seed
        set_seed(seed)
        conversations = [[{"role": "user", "content": prompt}] for prompt in prompts]
        sampling = {"do_sample": True, "temperature": temperature} if temperature > 0 else {"do_sample": False}
        # Same switch as the llama.cpp path: no reasoning block before the JSON.
        outputs = self.pipe(conversations, batch_size=2, max_new_tokens=max_tokens,
                            tokenizer_encode_kwargs={"enable_thinking": False}, **sampling)
        result = []
        for output in outputs:
            text = output[0]["generated_text"][-1]["content"]
            # Some checkpoints emit a reasoning block before the JSON object.
            text = text.split("</think>")[-1].strip()
            if text.startswith("```json") and text.endswith("```"):
                text = text[7:-3].strip()
            result.append(json.loads(text))
        return result
