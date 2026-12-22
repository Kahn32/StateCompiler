#!/usr/bin/env python3
"""Can d1-2B read a whole LongMemEval-S history on this machine?

Reads the full history (B1) for one history and its one evaluation Choice,
and records time, peak MPS memory, and the answer. Truncation is never used.
"""

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history-id", default=None, help="default: shortest LongMemEval history")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--output", type=Path, default=Path("results/probe_long_prefill.json"))
    args = parser.parse_args()

    import torch
    from statecompiler.data.schema import load_histories
    from statecompiler.measure.runtime import measure_call
    from statecompiler.models.d1_api import ChoiceQuestion, D1Reader

    histories = [h for h in load_histories(Path("data/cache/histories.json")) if h.dataset == "longmemeval_s"]
    choices = {r["history_id"]: r["eval_questions"] for r in json.loads(Path("data/cache/eval_choices.json").read_text())["histories"]}
    reader = D1Reader.load(device=args.device, revision="8d1a2371d74692795ed438fef5c425f2978c80f0")
    tok = reader.engine.tokenizer
    if args.history_id:
        history = next(h for h in histories if h.history_id == args.history_id)
    else:
        history = min((h for h in histories if h.history_id in choices), key=lambda h: len(h.state_text()))
    state = history.state_text()
    q = choices[history.history_id][0]
    source = history.eval_questions[0]
    instructions = source.question + (f"\nQuestion date: {source.question_date}" if source.question_date else "")
    report = {"history_id": history.history_id, "state_tokens": len(tok.encode(state, add_special_tokens=False)),
              "device": args.device, "status": "started"}
    try:
        answers, measured = measure_call(lambda: reader.answer_choice(state, [ChoiceQuestion(instructions, q["options"])]),
                                         args.device)
        report.update(measured)
        report.update({"status": "ok", "choice": answers[0].choice, "correct_option": q["correct_option"],
                       "probabilities": answers[0].post_temperature,
                       "forward_seconds": sum(b["forward_seconds"] for b in reader.last_trace["batches"])})
    except Exception as error:  # record OOM or backend failure as the finding
        report.update({"status": "failed", "error": f"{type(error).__name__}: {error}"[:2000]})
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
