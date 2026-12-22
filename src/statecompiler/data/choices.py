"""Generate evaluation distractors from question and gold answer alone."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata
from urllib.request import Request, urlopen

from .schema import EvalQuestion, write_json

PROMPT_VERSION = 2  # 2: thinking disabled in the chat template
RETRY_ATTEMPTS = 5
RETRY_TEMPERATURE = 0.7


def distractor_prompt(question: str, gold: str, retry: bool = False) -> str:
    # Retries add one reminder: when the gold lists several items, the model
    # tends to return one distractor per listed item instead of three.
    reminder = ("The array must hold exactly three strings. If the gold answer lists several items, "
                "each distractor should be a similar list in one string.\n") if retry else ""
    return (
        "Write exactly three plausible but incorrect answers for a four-option multiple-choice question. "
        "Match the gold answer's specificity and format. Avoid synonyms or paraphrases of the gold answer. "
        "Use only the question and gold answer below. Return only a JSON object with one key, "
        "distractors, containing an array of three different nonempty strings.\n" + reminder
        + json.dumps({"question": question, "gold_answer": gold}, ensure_ascii=False)
    )


def normalized(value: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", value).casefold()).strip().rstrip(".!?")


def validate_distractors(values, gold: str) -> list[str]:
    if not isinstance(values, list) or len(values) != 3:
        raise ValueError("Generator must return exactly three distractors")
    if any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError("Distractors must be nonempty strings")
    cleaned = [value.strip() for value in values]
    canonical = [normalized(value) for value in [gold, *cleaned]]
    if any(not value for value in canonical) or len(set(canonical)) != 4:
        raise ValueError("Distractors duplicate each other or the gold answer")
    return cleaned


class LocalGenerator:
    """The documented llama.cpp OpenAI-compatible chat endpoint."""

    def __init__(self, base_url: str = "http://127.0.0.1:8080", model: str = "LiquidAI/LFM3-1.7B"):
        self.base_url = base_url.rstrip("/")
        self.model = model

    def model_info(self) -> dict:
        with urlopen(f"{self.base_url}/v1/models", timeout=30) as response:
            payload = json.load(response)
        if self.model not in {entry["id"] for entry in payload["data"]}:
            raise ValueError(f"Local server does not advertise model {self.model}")
        return payload

    def complete(self, prompt: str, seed: int, max_tokens: int = 512, temperature: float = 0.0) -> dict:
        request = Request(f"{self.base_url}/v1/chat/completions", data=json.dumps({
            "model": self.model, "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature, "seed": seed, "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
            # LFM3-1.7B reasons by default. Its chat template takes this switch;
            # without it the JSON answer is cut off by the reasoning block.
            "chat_template_kwargs": {"enable_thinking": False},
        }).encode(), headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=600) as response:
            result = json.load(response)
        choice = result["choices"][0]
        if choice["finish_reason"] != "stop":
            raise ValueError(f"Generator response was incomplete: {choice['finish_reason']}")
        return json.loads(choice["message"]["content"])

    def __call__(self, question: str, gold: str, seed: int, temperature: float = 0.0) -> list[str]:
        prompt = distractor_prompt(question, gold, retry=temperature > 0)
        return validate_distractors(self.complete(prompt, seed, temperature=temperature)["distractors"], gold)


def make_choice(question: EvalQuestion, *, generate, cache_dir: Path, generator_id: str, seed: int = 42) -> dict:
    # The cache identity and generator request cannot contain session text or
    # evidence. The callable receives exactly question, gold, and its random seed.
    identity = {"question": question.question, "gold": question.gold, "seed": seed,
                "generator": generator_id, "prompt_version": PROMPT_VERSION}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    cache = cache_dir / f"{key}.json"
    if cache.exists():
        record = json.loads(cache.read_text())
        if record["identity"] != identity:
            raise ValueError("Distractor cache identity mismatch")
        distractors = validate_distractors(record["distractors"], question.gold)
    else:
        errors = []
        # The first reply is greedy. Greedy replies ignore the seed, so later
        # attempts sample at RETRY_TEMPERATURE to get a different answer.
        for attempt in range(RETRY_ATTEMPTS):
            try:
                args = (question.question, question.gold, seed + attempt)
                if attempt:
                    args += (RETRY_TEMPERATURE,)
                distractors = validate_distractors(generate(*args), question.gold)
                break
            except (ValueError, KeyError, TypeError) as error:
                errors.append(str(error))
        else:
            raise ValueError(f"Distractor generation failed for {question.id}: {errors}")
        write_json(cache, {"identity": identity, "distractors": distractors, "review_status": "unreviewed",
                           "attempt": attempt, "temperature": RETRY_TEMPERATURE if attempt else 0.0})
    # Per-question shuffling remains stable when processing order changes.
    options = [(question.gold, True), *[(value, False) for value in distractors]]
    shuffle_key = hashlib.sha256(f"{seed}:{question.id}".encode()).hexdigest()
    random.Random(shuffle_key).shuffle(options)
    labels = "ABCD"
    return {**asdict(question), "split": "evaluation", "format": "four_option_choice",
            "options": {label: value for label, (value, _) in zip(labels, options)},
            "correct_option": next(label for label, (_, correct) in zip(labels, options) if correct),
            "distractor_cache_key": key, "review_status": "unreviewed"}
