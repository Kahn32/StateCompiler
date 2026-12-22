"""Session-only self-study tasks and agreement-filtered teacher labels."""

from dataclasses import asdict
from itertools import combinations
import json
from pathlib import Path
import random

from statecompiler.baselines.run import render_sessions
from statecompiler.data.choices import normalized, validate_distractors
from statecompiler.data.schema import write_json
from statecompiler.eval.storage import fingerprint
from statecompiler.models.d1_api import ChoiceQuestion


def session_tasks(history_id, sessions, *, seed=42):
    tasks = []
    for session in sessions:
        tasks.append({"history_id": history_id, "sessions": [asdict(session)], "count": 8, "kind": "single_session"})
    pairs = list(combinations(range(len(sessions)), 2))
    rng = random.Random(f"{seed}:{history_id}")
    for first, second in sorted(rng.sample(pairs, min(len(sessions), len(pairs)))):
        tasks.append({"history_id": history_id, "sessions": [asdict(sessions[first]), asdict(sessions[second])],
                      "count": 4, "kind": "session_pair"})
    return tasks


def task_prompt(task):
    focus = "Every question must need both sessions. Include questions asking which dated value is the latest." if task["kind"] == "session_pair" else "Focus on facts, preferences, plans, and dates stated by a user or assistant."
    return (f"Write exactly {task['count']} four-option Choice questions grounded in the supplied session text. "
            + focus + " Avoid asking for information absent from these sessions. Return a JSON object with a questions array. "
            "Each item needs question (string), options (an object with A, B, C, D text values), "
            "and intended_answer (one of A, B, C, D).\n" + json.dumps({"sessions": task["sessions"]}, ensure_ascii=False))


def validate_generated(payload, task):
    questions = payload["questions"]
    if not isinstance(questions, list) or len(questions) != task["count"]:
        raise ValueError("Self-study generation returned the wrong question count")
    records = []
    for item in questions:
        choice = ChoiceQuestion(item["question"], item["options"])
        choice.as_d1()
        if set(choice.options) != set("ABCD") or item["intended_answer"] not in choice.options:
            raise ValueError("Self-study Choice needs A-D options and an intended answer")
        intended = item["intended_answer"]
        validate_distractors([choice.options[label] for label in "ABCD" if label != intended], choice.options[intended])
        identity = {"history_id": task["history_id"], "source_session_ids": [s["id"] for s in task["sessions"]],
                    "question": choice.question, "options": {label: choice.options[label] for label in "ABCD"}, "intended_answer": intended}
        records.append({"id": "study:" + fingerprint(identity), "split": "self_study", "kind": task["kind"], **identity})
    return records


def generate_self_study(tasks, generator, cache_dir: Path, *, forbidden_questions=(), seed=42, batch_size=8,
                        attempts=3):
    """Generate and validate questions per task. A reply that fails JSON or
    Choice validation is retried with a new seed, up to `attempts` times; a
    task that still fails is cached as failed and counted, not dropped silently."""
    if batch_size < 1:
        raise ValueError("Generation batch size must be positive")
    forbidden = {normalized(question) for question in forbidden_questions}
    records, seen = [], set()
    counts = {"tasks": len(tasks), "failed_tasks": 0, "retried_replies": 0, "generated": 0,
              "excluded_eval_overlap": 0, "excluded_duplicate": 0}
    for start in range(0, len(tasks), batch_size):
        batch = tasks[start:start + batch_size]
        entries = []
        for position, task in enumerate(batch):
            identity = {"task_hash": fingerprint(task), "generator": generator.identity, "seed": seed + position,
                        "prompt_version": 2}
            entries.append((task, identity, cache_dir / (fingerprint(identity) + ".json")))
        pending = [entry for entry in entries if not entry[2].exists()]
        for attempt in range(attempts):
            if not pending:
                break
            # Seeds stay tied to the task's position, offset per attempt.
            # Greedy replies ignore the seed, so retries sample instead.
            outputs = generator.complete([task_prompt(task) for task, _, _ in pending],
                                         seed=seed + 1000 * attempt, max_tokens=4096,
                                         temperature=0.7 if attempt else 0.0)
            if len(outputs) != len(pending):
                raise ValueError("Generator batch output count changed")
            still = []
            for (task, identity, path), payload in zip(pending, outputs):
                try:
                    if isinstance(payload, Exception):
                        raise payload
                    validated = validate_generated(payload, task)
                except (ValueError, KeyError, TypeError, AttributeError, OSError) as error:
                    still.append((task, identity, path, f"{type(error).__name__}: {error}"))
                    continue
                write_json(path, {"identity": identity, "records": validated, "attempt": attempt})
            counts["retried_replies"] += len(still) if attempt + 1 < attempts else 0
            if attempt + 1 == attempts:
                for task, identity, path, reason in still:
                    write_json(path, {"identity": identity, "records": [], "failed": reason, "attempt": attempt})
            pending = [entry[:3] for entry in still]
        for task, identity, path in entries:
            cached = json.loads(path.read_text())
            if cached["identity"] != identity:
                raise ValueError("Self-study task cache identity changed")
            if cached.get("failed"):
                counts["failed_tasks"] += 1
            for record in cached["records"]:
                counts["generated"] += 1
                text = normalized(record["question"])
                if text in forbidden:
                    counts["excluded_eval_overlap"] += 1
                elif (record["history_id"], text) in seen:
                    counts["excluded_duplicate"] += 1
                else:
                    seen.add((record["history_id"], text))
                    records.append(record)
        print(f"self-study tasks {min(start + batch_size, len(tasks))}/{len(tasks)} cached", flush=True)
    return records, counts


def label_self_study(records, sessions_by_history, reader, checkpoint: Path, *, batch_size=16):
    if batch_size < 1:
        raise ValueError("Teacher batch size must be positive")
    if any(record["split"] != "self_study" for record in records):
        raise ValueError("Teacher accepts self-study records only")
    identity = {"records": fingerprint(records), "reader_revision": reader.model._revision(),
                "session_hash": fingerprint({hid: [asdict(s) for s in sessions] for hid, sessions in sessions_by_history.items()}),
                "batch_size": batch_size, "label_version": 1}
    output = {"split": "self_study", "identity": identity, "status": "partial", "labels": {}}
    if checkpoint.exists():
        output = json.loads(checkpoint.read_text())
        if output["identity"] != identity:
            raise ValueError("Teacher inputs changed; use a new output directory")
    groups = {}
    for record in records:
        if record["id"] not in output["labels"]:
            groups.setdefault((record["history_id"], tuple(record["source_session_ids"])), []).append(record)
    for (history_id, source_ids), group in groups.items():
        sessions = sessions_by_history[history_id]
        selected = [session for session in sessions if session.id in source_ids]
        if {session.id for session in selected} != set(source_ids):
            raise ValueError("Self-study record names an unknown source session")
        state = render_sessions(selected)
        for start in range(0, len(group), batch_size):
            batch = group[start:start + batch_size]
            answers = reader.answer_choice(state, [ChoiceQuestion(r["question"], r["options"]) for r in batch])
            if len(answers) != len(batch):
                raise ValueError("Teacher batch answer count changed")
            for record, answer in zip(batch, answers):
                output["labels"][record["id"]] = {"kept": answer.choice == record["intended_answer"],
                    "teacher_raw": answer.pre_temperature, "teacher_probabilities": answer.post_temperature,
                    "calibration_temperature": answer.temperature, "teacher_choice": answer.choice}
            write_json(checkpoint, output)
    output["status"] = "complete"
    write_json(checkpoint, output)
    kept = [{**record, **output["labels"][record["id"]]} for record in records if output["labels"][record["id"]]["kept"]]
    counts = {"candidates": len(records), "kept": len(kept), "rejected": len(records) - len(kept)}
    return kept, counts
