#!/usr/bin/env python3
"""Check our d1 paths against the official public API on one real LoCoMo session.

1. adapter post-temperature vs model.system_one (official public call)
2. differentiable option logits (training path) vs inference pre-temperature
3. each question alone vs all questions packed in one read
"""

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from statecompiler.models.d1_api import ChoiceQuestion, D1Reader
from statecompiler.models.differentiable import DecisionLogits

QUESTIONS = [
    ("What did Caroline attend recently?", {"A": "An LGBTQ support group", "B": "A cooking class", "C": "A football match", "D": "A job interview"}),
    ("What is Caroline's identity?", {"A": "Transgender woman", "B": "Retired teacher", "C": "Professional chef", "D": "Pilot"}),
    ("What does Melanie do to unwind?", {"A": "Painting and running", "B": "Watching TV", "C": "Playing chess", "D": "Sailing"}),
    ("Who is Melanie talking to?", {"A": "Caroline", "B": "Her boss", "C": "A stranger", "D": "Her doctor"}),
    ("What field is Caroline interested in?", {"A": "Counseling and mental health", "B": "Accounting", "C": "Aviation", "D": "Real estate"}),
    ("How does Melanie describe her week?", {"A": "Swamped", "B": "Relaxing", "C": "Boring", "D": "On holiday"}),
]


def l1(a, b):
    return max(abs(a[k] - b[k]) for k in a)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--revision", default="8d1a2371d74692795ed438fef5c425f2978c80f0")
    parser.add_argument("--histories", type=Path, default=Path("data/cache/histories.json"))
    parser.add_argument("--output", type=Path, default=Path("results/probe_parity.json"))
    args = parser.parse_args()

    histories = json.loads(args.histories.read_text())
    histories = histories["histories"] if isinstance(histories, dict) else histories
    history = next(h for h in histories if h["history_id"].startswith("locomo:conv-26"))
    state = history["sessions"][0]["text"]
    reader = D1Reader.load(device=args.device, revision=args.revision)
    questions = [ChoiceQuestion(q, o) for q, o in QUESTIONS]

    started = time.perf_counter()
    packed = reader.answer_choice(state, questions)
    packed_seconds = time.perf_counter() - started
    trace_tokens = reader.last_trace["input_tokens"]

    named = {f"q{i}": q.as_d1() for i, q in enumerate(questions)}
    official = reader.model.system_one(state, named)["answers"]
    official_vs_adapter = [l1(packed[i].post_temperature, official[f"q{i}"]["probabilities"]) for i in range(len(questions))]

    alone = [reader.answer_choice(state, [q])[0] for q in questions]
    alone_vs_packed_post = [l1(a.post_temperature, p.post_temperature) for a, p in zip(alone, packed)]
    argmax_agree = sum(a.choice == p.choice for a, p in zip(alone, packed))

    logits_fn = DecisionLogits(reader)
    records = [{"question": q, "options": o} for q, o in QUESTIONS]
    with torch.no_grad():
        logits = logits_fn(records, state=state).float().cpu()
    differentiable = torch.softmax(logits, dim=-1)
    diff_vs_pre = [
        max(abs(differentiable[i, j].item() - list(packed[i].pre_temperature.values())[j]) for j in range(4))
        for i in range(len(questions))
    ]

    report = {
        "history": history["history_id"], "session": history["sessions"][0]["id"],
        "state_tokens_with_questions": trace_tokens, "device": args.device, "revision": args.revision,
        "packed_seconds": packed_seconds,
        "max_abs_official_vs_adapter_post": max(official_vs_adapter),
        "max_abs_differentiable_vs_inference_pre": max(diff_vs_pre),
        "max_abs_alone_vs_packed_post": max(alone_vs_packed_post),
        "per_question_alone_vs_packed_post": alone_vs_packed_post,
        "argmax_agree_alone_vs_packed": f"{argmax_agree}/{len(questions)}",
        "packed_choices": [p.choice for p in packed],
        "packed_confidence": [max(p.post_temperature.values()) for p in packed],
    }
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
