"""Load the original LongMemEval-S and LoCoMo JSON releases."""

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import re

from .schema import EvalQuestion, History, Session

LONGMEMEVAL_URL = "https://huggingface.co/datasets/xiaowu0162/longmemeval/resolve/2ec2a557f339b6c0369619b1ed5793734cc87533/longmemeval_s"  # original release; the file has no .json suffix
LOCOMO_URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"


def gold_text(value) -> str:
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ValueError(f"Unsupported gold answer type {type(value).__name__}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Gold answers must be finite")
    text = str(value).strip()
    if not text:
        raise ValueError("Gold answer is empty")
    return text


def read_records(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Benchmark JSON must be an array")
    return data


def validate(histories: list[History]) -> list[History]:
    ids = [history.history_id for history in histories]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate history IDs")
    for history in histories:
        sessions = [session.id for session in history.sessions]
        if not sessions or len(sessions) != len(set(sessions)):
            raise ValueError(f"Missing or duplicate session IDs in {history.history_id}")
        for question in history.eval_questions:
            if not question.question.strip():
                raise ValueError(f"Empty question in {history.history_id}")
            if not set(question.evidence_session_ids) <= set(sessions):
                raise ValueError(f"Unknown evidence session in {question.id}")
    return histories


def load_longmemeval(path: Path) -> list[History]:
    histories = []
    for row in read_records(path):
        qid = str(row["question_id"])
        if qid.endswith("_abs") or row["question_type"] == "abstention":
            continue
        session_ids, dates, turns = row["haystack_session_ids"], row["haystack_dates"], row["haystack_sessions"]
        if not len(session_ids) == len(dates) == len(turns):
            raise ValueError(f"Misaligned LongMemEval session arrays in {qid}")
        # The original release repeats a few sessions (same ID and text, later
        # date) in 15 of 500 haystacks. Keep every copy, as a full read sees
        # them, and give repeats a "#n" suffix. Evidence keeps the first ID.
        seen, unique_ids = {}, []
        for sid in map(str, session_ids):
            seen[sid] = seen.get(sid, 0) + 1
            unique_ids.append(sid if seen[sid] == 1 else f"{sid}#{seen[sid]}")
        sessions = [Session(sid, date, "\n".join(f"{turn['role']}: {turn['content']}" for turn in session))
                    for sid, date, session in zip(unique_ids, dates, turns)]
        question = EvalQuestion(qid, row["question"], gold_text(row["answer"]), row["question_type"],
                                [str(sid) for sid in row.get("answer_session_ids", [])],
                                question_date=row.get("question_date"))
        histories.append(History(f"longmemeval:{qid}", "longmemeval_s", sessions, [question],
                                 {"source_question_id": qid, "split": "evaluation",
                                  "repeated_sessions": len(session_ids) - len(seen)}))
    return validate(histories)


def load_locomo(path: Path) -> list[History]:
    histories = []
    for row in read_records(path):
        conversation = row["conversation"]
        sample_id = str(row["sample_id"])
        keys = sorted((key for key in conversation if re.fullmatch(r"session_\d+", key)),
                      key=lambda key: int(key.split("_")[1]))
        sessions, turn_to_session = [], {}
        for key in keys:
            lines = []
            for turn in conversation[key]:
                turn_id = turn["dia_id"]
                if turn_id in turn_to_session:
                    raise ValueError(f"Duplicate dialogue ID in {sample_id}: {turn_id}")
                turn_to_session[turn_id] = key
                line = f"[{turn_id}] {turn['speaker']}: {turn['text']}"
                # Captions are part of the text-accessible conversation, while
                # event summaries and session summaries are annotations.
                if turn.get("blip_caption"):
                    line += f"\nImage caption: {turn['blip_caption']}"
                lines.append(line)
            sessions.append(Session(key, conversation[f"{key}_date_time"], "\n".join(lines)))
        questions = []
        skipped = 0
        for index, qa in enumerate(row["qa"]):
            if qa["category"] == 5:
                skipped += 1
                continue
            if "answer" not in qa:
                raise ValueError(f"Missing gold for non-adversarial LoCoMo question {sample_id}/{index}")
            evidence = list(dict.fromkeys(re.findall(r"D\d+:\d+", " ".join(qa.get("evidence", [])))))
            unresolved = [turn for turn in evidence if turn not in turn_to_session]
            # The published file contains mistyped dialogue IDs. Preserve them
            # and their session reference without claiming the turn resolved.
            evidence_sessions = list(dict.fromkeys(
                turn_to_session.get(turn, f"session_{int(turn.split(':')[0][1:])}") for turn in evidence
            ))
            questions.append(EvalQuestion(f"{sample_id}:q{index}", qa["question"], gold_text(qa["answer"]),
                                          f"locomo-category-{qa['category']}",
                                          evidence_sessions, evidence,
                                          unresolved_evidence_turn_ids=unresolved))
        histories.append(History(f"locomo:{sample_id}", "locomo10", sessions, questions,
                                 {"source_sample_id": sample_id, "skipped_adversarial": skipped,
                                  "split": "evaluation"}))
    return validate(histories)


def stratified_subset(histories: list[History], size: int = 60, seed: int = 42) -> list[History]:
    groups = defaultdict(list)
    for history in histories:
        if len(history.eval_questions) != 1:
            raise ValueError("Stratification requires one evaluation question per history")
        groups[history.eval_questions[0].type].append(history)
    if not len(groups) <= size <= len(histories):
        raise ValueError("Subset size must cover every question type and fit the dataset")
    # Reserve one per type, then distribute the remaining capacity proportionally.
    remaining = size - len(groups)
    capacity = len(histories) - len(groups)
    quotas = {kind: (remaining * (len(group) - 1) / capacity if capacity else 0) for kind, group in groups.items()}
    counts = {kind: 1 + int(quota) for kind, quota in quotas.items()}
    for kind in sorted(groups, key=lambda kind: (-(quotas[kind] % 1), kind))[:size - sum(counts.values())]:
        counts[kind] += 1
    selected = []
    for kind in sorted(groups):
        group = sorted(groups[kind], key=lambda history: history.history_id)
        rng = random.Random(hashlib.sha256(f"{seed}:{kind}".encode()).hexdigest())
        selected.extend(rng.sample(group, counts[kind]))
    return sorted(selected, key=lambda history: history.history_id)
