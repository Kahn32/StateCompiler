"""Choice decisions through Liquid's d1 runner, with both temperature readouts.

Private runner interfaces are checked at entry. Their source is inspected by
probes/probe_d1.py before the later attention injection work.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import threading
import time
from typing import Any
from unittest.mock import patch


@dataclass(frozen=True)
class ChoiceQuestion:
    question: str
    options: Mapping[str, str]

    def as_d1(self) -> dict:
        if not isinstance(self.question, str) or not self.question.strip():
            raise ValueError("A choice question needs nonempty text")
        if not isinstance(self.options, Mapping) or len(self.options) < 2:
            raise ValueError("A choice question needs at least two named options")
        if any(not isinstance(key, str) or not key.strip() for key in self.options):
            raise ValueError("Option names must be nonempty strings")
        if any(not isinstance(value, str) or not value.strip() for value in self.options.values()):
            raise ValueError("Option descriptions must be nonempty strings")
        return {"type": "choice", "instructions": self.question, "criteria": dict(self.options)}


@dataclass(frozen=True)
class ChoiceDistribution:
    pre_temperature: dict[str, float]
    post_temperature: dict[str, float]
    temperature: float

    @property
    def choice(self) -> str:
        return max(self.post_temperature, key=self.post_temperature.__getitem__)


def distribution(values: Sequence[float], names: Sequence[str]) -> dict[str, float]:
    probabilities = [float(value) for value in values]
    if len(probabilities) != len(names):
        raise RuntimeError("d1 returned a different number of option probabilities")
    if any(not math.isfinite(value) or not 0 <= value <= 1 for value in probabilities):
        raise RuntimeError("d1 returned invalid option probabilities")
    if not math.isclose(sum(probabilities), 1.0, abs_tol=1e-5):
        raise RuntimeError("d1 option probabilities do not sum to one")
    return dict(zip(names, probabilities))


class D1Reader:
    """Own a d1 model and serialize calls through its temporary readout hooks.

    Use this adapter for calls to an owned model. Direct calls to that same
    model from other threads bypass the lock and must be externally serialized.
    This inference interface returns Python floats. Training needs a separate
    differentiable path through the model's answer-slot logits.
    """

    def __init__(self, model: Any):
        self.model = model
        self.engine = model.engine
        for name in ("ask", "run", "_readouts", "_slot_logits"):
            if not callable(getattr(self.engine, name, None)):
                raise RuntimeError(f"Unsupported d1 runner: missing callable {name}. Run the interface probe.")
        if getattr(self.engine, "attention", None) != "set":
            raise RuntimeError("This adapter expects the published d1 set-attention mode")
        if not hasattr(self.engine, "_statecompiler_lock"):
            self.engine._statecompiler_lock = threading.Lock()
        self._lock = self.engine._statecompiler_lock
        self.last_trace: dict = {}

    @classmethod
    def load(cls, model_id: str = "LiquidAI/d1-2B", *, device: str = "auto", revision: str = "main"):
        import torch
        from huggingface_hub import HfApi
        from transformers import AutoModel

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        if device not in ("cpu", "mps", "cuda"):
            raise ValueError("device must be auto, cpu, mps, or cuda")
        dtype = torch.float32
        if device == "mps":
            if not torch.backends.mps.is_available():
                raise RuntimeError("MPS is unavailable on this machine")
            dtype = torch.bfloat16
        if device == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable on this machine")
            # P100 and T4 use fp32. Ampere and newer can use bf16.
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
        commit = HfApi().model_info(model_id, revision=revision).sha
        if not commit:
            raise RuntimeError("Hugging Face returned no model commit")
        model = AutoModel.from_pretrained(model_id, revision=commit, trust_remote_code=True, dtype=dtype)
        model.to(device).eval()
        model.requires_grad_(False)
        # transformers 5.19 stores a ResolvedRevision object here. Keep the plain
        # commit string so checkpoints reload with torch.load(weights_only=True).
        model.d1_revision = commit
        return cls(model)

    def answer_choice(self, state_text: str, questions: Sequence[ChoiceQuestion]) -> list[ChoiceDistribution]:
        """Score all questions in the runner's batches with a single read of each batch.

        Each question has exactly one Choice answer slot. d1's trained set size
        and token budget determine the number of forward passes.
        """
        if not isinstance(state_text, str):
            raise TypeError("state_text must be a string")
        payloads = [question.as_d1() for question in questions]
        with self._lock:
            self.last_trace = {"batches": [], "input_tokens": 0}
            if not payloads:
                return []
            typed = [self.engine.ask(payload) for payload in payloads]
            indices = {id(question): index for index, question in enumerate(typed)}
            captured = {}
            original_readouts = self.engine._readouts
            original_slots = self.engine._slot_logits

            def readouts(qs, logz, tempered):
                raw = original_readouts(qs, logz, [False] * len(qs))
                calibrated = original_readouts(qs, logz, tempered)
                if len(raw) != len(qs) or len(calibrated) != len(qs):
                    raise RuntimeError("d1 readout row count changed")
                for question, before, after in zip(qs, raw, calibrated):
                    index = indices.get(id(question))
                    if index is None or index in captured:
                        raise RuntimeError("d1 Choice answer-slot identity changed")
                    calibration = self.engine.calibration
                    temperature = 1.0 if calibration is None else float(calibration.temperature(question))
                    if not math.isfinite(temperature) or temperature <= 0:
                        raise RuntimeError("d1 returned an invalid calibration temperature")
                    names = list(questions[index].options)
                    captured[index] = ChoiceDistribution(
                        distribution(before, names), distribution(after, names), temperature
                    )
                return calibrated

            def slot_logits(seqs, batch, slots, pointer):
                self.last_trace["batches"].append({
                    "sequences": [
                        {"request": seqs[b][0], "first_question": seqs[b][1],
                         "token_ids": seqs[b][2], "state_prefix_end": seqs[b][3],
                         "question_groups": seqs[b][4], "answer_positions": seqs[b][5]}
                        for b in batch
                    ],
                    "slots": [{"row": slot[0], "question": list(slot[1]), "position": slot[3]} for slot in slots],
                })
                device = getattr(self.engine, "device", None)
                if device is not None:
                    from statecompiler.measure.runtime import synchronize
                    synchronize(str(device).split(":")[0])
                started = time.perf_counter()
                result = original_slots(seqs, batch, slots, pointer)
                if device is not None:
                    synchronize(str(device).split(":")[0])
                self.last_trace["batches"][-1]["forward_seconds"] = time.perf_counter() - started
                return result

            # patch.object restores inherited methods as well as instance overrides,
            # including when the forward or readout raises an exception.
            with patch.object(self.engine, "_readouts", readouts), patch.object(self.engine, "_slot_logits", slot_logits):
                done = self.engine.run([(state_text, typed, [])])
            if len(done) != 1 or len(captured) != len(typed):
                raise RuntimeError("d1 did not return every question through the inspected readout path")
            self.last_trace["input_tokens"] = int(done[0][1])
            results = [captured[index] for index in range(len(typed))]
            if len(done[0][0]) != len(results):
                raise RuntimeError("d1 final answer count changed")
            for result, values in zip(results, done[0][0]):
                if distribution(values, list(result.post_temperature)) != result.post_temperature:
                    raise RuntimeError("d1 final probabilities differ from the captured slot readouts")
            return results
