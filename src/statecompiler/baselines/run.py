"""B1 full, B2 tail, B3 retrieved sessions, and B4 chronological notes."""

from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path
import time

from statecompiler.data.schema import History
from statecompiler.eval.storage import RunStore, fingerprint
from statecompiler.measure.runtime import measure_call
from statecompiler.models.d1_api import ChoiceQuestion
from .notes import running_notes
from .retrieval import BM25Sessions, ColBERTSessions

METHODS = ("B1_full", "B2_last32k", "B3_k3", "B3_k5", "B4_notes")


def tail_text(text, tokenizer, budget=32768):
    ids = tokenizer.encode(text, add_special_tokens=False)[-budget:]
    result = tokenizer.decode(ids[-budget:], skip_special_tokens=True)
    while len(tokenizer.encode(result, add_special_tokens=False)) > budget:
        ids = ids[1:]
        result = tokenizer.decode(ids[-budget:], skip_special_tokens=True)
    return result


def render_sessions(sessions):
    return History("", "", sessions, []).state_text()


def run_baselines(histories, choice_payload, reader, output_dir: Path, *, methods=METHODS,
                  retriever="bm25", colbert=None, generator=None, batch_size=16, measure=measure_call):
    if batch_size < 1 or any(method not in METHODS for method in methods):
        raise ValueError("Invalid baseline methods or batch size")
    if choice_payload["split"] != "evaluation" or choice_payload["status"] != "complete":
        raise ValueError("Evaluation requires the complete Choice cache")
    choices = {row["history_id"]: row["eval_questions"] for row in choice_payload["histories"]}
    excluded = {row["history_id"]: {item["id"] for item in row.get("excluded", [])} for row in choice_payload["histories"]}
    dtype_bytes = next(reader.model.parameters()).element_size()
    identity = {"histories": fingerprint([asdict(h) for h in histories]), "choices": fingerprint(choice_payload),
                "option_orders": [[list(q["options"]) for q in row["eval_questions"]] for row in choice_payload["histories"]],
                "reader_revision": reader.model._revision(), "methods": list(methods), "retriever": retriever,
                "generator": None if generator is None else generator.identity, "batch_size": batch_size,
                "device": str(reader.engine.device), "reader_element_bytes": dtype_bytes, "implementation_version": 2}
    store = RunStore(output_dir / "checkpoint.json", identity)
    done = {(row["method"], row["history_id"], row["question_id"]) for row in store.rows if row["status"] == "ok"}
    tokenizer = reader.engine.tokenizer
    config = reader.model.config.text_config
    bytes_per_token = config.layer_types.count("full_attention") * 2 * config.num_key_value_heads * config.head_dim * dtype_bytes
    device = str(reader.engine.device).split(":")[0]
    for history in histories:
        index, notes = None, None
        source_questions = {q.id: q for q in history.eval_questions}
        candidates = choices[history.history_id]
        if {q["id"] for q in candidates} | excluded[history.history_id] != set(source_questions) \
                or {q["id"] for q in candidates} & excluded[history.history_id]:
            raise ValueError("Choice cache and history question IDs differ")
        for method in methods:
            pending = [q for q in candidates if (method, history.history_id, q["id"]) not in done]
            if not pending:
                continue
            started = time.perf_counter()
            if method.startswith("B3") and index is None:
                if retriever == "colbert":
                    index = ColBERTSessions(history.sessions, colbert)
                else:
                    index = BM25Sessions(history.sessions)
            if method == "B4_notes" and notes is None:
                if generator is None:
                    raise ValueError("B4 needs a configured LFM3 generator")
                notes = running_notes(history.sessions, tokenizer, generator, output_dir / "notes")
            fixed = None
            if method == "B1_full":
                fixed = history.state_text()
            elif method == "B2_last32k":
                fixed = tail_text(history.state_text(), tokenizer)
            elif method == "B4_notes":
                fixed = notes
            # Group only identical states. Retrieval reads the question text,
            # including its date, without gold, options, or evidence labels.
            groups = defaultdict(list)
            for q in pending:
                source = source_questions[q["id"]]
                if q["question"] != source.question or q["gold"] != source.gold:
                    raise ValueError("Choice cache question or gold changed")
                if q["options"].get(q["correct_option"]) != source.gold or len(q["options"]) != 4:
                    raise ValueError("Choice cache has invalid gold or option count")
                instructions = source.question
                if source.question_date:
                    instructions += f"\nQuestion date: {source.question_date}"
                state = fixed
                if method.startswith("B3"):
                    state = render_sessions(index.retrieve(instructions, int(method[-1])))
                groups[state].append((q, instructions))
            preparation_seconds = time.perf_counter() - started
            for state, entries in groups.items():
                for start in range(0, len(entries), batch_size):
                    batch = entries[start:start + batch_size]
                    questions = [ChoiceQuestion(instructions, q["options"]) for q, instructions in batch]
                    answers, measured = measure(lambda: reader.answer_choice(state, questions), device)
                    if len(answers) != len(batch):
                        raise RuntimeError("d1 answer count differs from baseline batch")
                    state_tokens = len(tokenizer.encode(state, add_special_tokens=False))
                    prefill = sum(b["forward_seconds"] for b in reader.last_trace["batches"])
                    for (q, _), answer in zip(batch, answers):
                        labels = list(q["options"])
                        store.rows.append({"dataset": history.dataset, "method": method,
                            "history_id": history.history_id, "question_id": q["id"], "question_type": q["type"],
                            "status": "ok", "error": None, "labels": labels, "gold_index": labels.index(q["correct_option"]),
                            "probabilities": [answer.post_temperature[label] for label in labels],
                            "raw_probabilities": [answer.pre_temperature[label] for label in labels],
                            "temperature": answer.temperature, **measured, "prefill_forward_seconds": prefill,
                            "batch_question_count": len(batch), "state_tokens": state_tokens,
                            "estimated_global_kv_bytes": state_tokens * bytes_per_token,
                            "retrieval_index_bytes": index.index_bytes if method.startswith("B3") else 0,
                            "preparation_seconds": preparation_seconds,
                            "metadata_json": json.dumps({"retriever": index.name if method.startswith("B3") else None,
                                "index_memory_measurement": index.memory_measurement if method.startswith("B3") else None,
                                "batch_latency_shared": True, "batch_id": fingerprint([item[0]['id'] for item in batch]),
                                "choice_fingerprint": fingerprint(q), "reader_revision": reader.model._revision(), "reader_device": str(reader.engine.device), "reader_element_bytes": dtype_bytes,
                                "kv_estimate_excludes_prompt_and_local_layers": True})})
                        done.add((method, history.history_id, q["id"]))
                    store.save()
                    store.export_parquet(output_dir / "predictions.parquet")
            print(f"{history.history_id} {method} complete", flush=True)
    expected = sum(len(choices[history.history_id]) for history in histories) * len(set(methods))
    if len(done) != expected:
        raise RuntimeError("Baseline run is missing predictions")
    store.complete = True
    store.save()
    store.export_parquet(output_dir / "predictions.parquet")
    return store
