"""Shared local CLI and Gradio decision comparison."""

import inspect
import json
import time
from pathlib import Path

from statecompiler.baselines.retrieval import BM25Sessions
from statecompiler.baselines.run import render_sessions
from statecompiler.measure.runtime import measure_call
from statecompiler.models.d1_api import ChoiceQuestion


class ComparisonSession:
    def __init__(self, reader, history, artifact: Path, index=None):
        from statecompiler.compile.artifacts import load_memory

        self.reader, self.history = reader, history
        self.metadata = json.loads(artifact.with_suffix(".json").read_text())
        if (
            self.metadata["history_id"] != history.history_id
            or self.metadata["identity"]["reader_revision"] != reader.model._revision()
        ):
            raise ValueError("History, memory, and reader revision must match")
        parameter = next(reader.model.parameters())
        self.memory = load_memory(artifact, parameter.device, parameter.dtype)
        self.index = index or BM25Sessions(history.sessions)
        self.full_state = history.state_text()
        self.device = parameter.device.type
        config = reader.model.config.text_config
        self.state_memory_bytes = {}
        self.canonical_bytes_per_token = (
            config.layer_types.count("full_attention")
            * 2
            * config.num_key_value_heads
            * config.head_dim
            * 2
        )

    def answer(self, method, question, options):
        from contextlib import nullcontext

        from statecompiler.models.inject import global_kv

        request = ChoiceQuestion(question, options)
        request.as_d1()
        started = time.perf_counter()
        if method == "B1_full":
            state = self.full_state
        elif method == "B3":
            state = render_sessions(self.index.retrieve(question, 3))
        elif method == "Z":
            state = ""
        else:
            raise ValueError("Unknown comparison method")
        preparation = time.perf_counter() - started
        runner = inspect.getmodule(self.reader.engine._sequences)
        context = (
            global_kv(runner.language_model(self.reader.model), memory=self.memory)
            if method == "Z"
            else nullcontext()
        )
        with context:
            answers, measured = measure_call(
                lambda: self.reader.answer_choice(state, [request]), self.device
            )
        elapsed = time.perf_counter() - started
        answer = answers[0]
        if state not in self.state_memory_bytes and method != "Z":
            self.state_memory_bytes[state] = (
                len(
                    self.reader.engine.tokenizer.encode(state, add_special_tokens=False)
                )
                * self.canonical_bytes_per_token
            )
        memory_bytes = (
            self.metadata["artifact_tensor_bytes"]
            if method == "Z"
            else self.state_memory_bytes[state]
        )
        return {
            "method": f"Z_p{self.memory.slots}"
            if method == "Z"
            else f"B3_{self.index.name}"
            if method == "B3"
            else method,
            "choice": answer.choice,
            "answer": options[answer.choice],
            "confidence": answer.post_temperature[answer.choice],
            "probabilities": answer.post_temperature,
            "total_seconds": elapsed,
            "preparation_seconds": preparation,
            "reader_seconds": measured["decision_seconds"],
            "reader_memory_fp16_bytes": memory_bytes,
            **{k: v for k, v in measured.items() if k != "decision_seconds"},
        }


def load_session(histories_path, artifact, device="auto"):
    from statecompiler.data.schema import load_histories
    from statecompiler.models.d1_api import D1Reader

    metadata = json.loads(artifact.with_suffix(".json").read_text())
    histories = load_histories(histories_path)
    history = next(
        (h for h in histories if h.history_id == metadata["history_id"]), None
    )
    if history is None:
        raise ValueError("The artifact history is absent from the supplied cache")
    reader = D1Reader.load(
        device=device, revision=metadata["identity"]["reader_revision"]
    )
    return ComparisonSession(reader, history, artifact)
