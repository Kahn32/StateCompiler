#!/usr/bin/env python3
"""Inspect the installed d1 input path and answer three questions about a state."""

import argparse
from dataclasses import asdict
import hashlib
import importlib
import inspect
import json
from pathlib import Path
import platform
import sys
import traceback

# Allow running from the repository without an editable install.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from statecompiler.models.d1_api import ChoiceQuestion, D1Reader


STATE = "Kahn lives in Brampton. His favourite colour is blue. He plans to visit Montreal on July 12."
QUESTIONS = [
    ChoiceQuestion("Where does Kahn live?", {"A": "Brampton", "B": "Toronto", "C": "Ottawa", "D": "Vancouver"}),
    ChoiceQuestion("What is Kahn's favourite colour?", {"A": "Red", "B": "Green", "C": "Blue", "D": "Yellow"}),
    ChoiceQuestion("When does Kahn plan to visit Montreal?", {"A": "June 12", "B": "July 12", "C": "July 21", "D": "August 12"}),
]


def source_record(target) -> dict:
    source, line = inspect.getsourcelines(target)
    return {"file": inspect.getsourcefile(target), "first_line": line, "source": "".join(source)}


def source_audit(engine) -> dict:
    runner = inspect.getmodule(engine._sequences)
    attention = importlib.import_module(runner.pack_set.__module__)
    prompt = importlib.import_module(runner.readouts.__module__)
    targets = {
        "prefix_builder": engine._prefix,
        "sequence_builder": engine._sequences,
        "answer_slot_forward": engine._slot_logits,
        "question_packing": attention.pack_set,
        "question_isolation_mask": attention.Sees.rows,
        "mask_application": attention.Sees.attend,
        "option_readout": prompt.readouts,
        "option_codes": prompt.readout_ids,
    }
    if engine.calibration is not None:
        targets["temperature_lookup"] = engine.calibration.temperature
    return {name: source_record(target) for name, target in targets.items()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "mps", "cpu", "cuda"), default="auto")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--output", type=Path, default=Path("results/probe_d1.json"))
    args = parser.parse_args()
    report = {"status": "started", "python": platform.python_version(), "platform": platform.platform()}
    try:
        import torch
        import transformers

        reader = D1Reader.load(device=args.device, revision=args.revision)
        engine = reader.engine
        report.update({
            "model_id": reader.model.config._name_or_path,
            "revision": reader.model._revision(),
            "torch": torch.__version__, "transformers": transformers.__version__,
            "device": str(engine.device), "dtype": str(next(reader.model.parameters()).dtype),
            "attention": engine.attention, "set_size": engine.set_size,
            "calibration": None if engine.calibration is None else asdict(engine.calibration),
            "source_audit": source_audit(engine),
        })
        print("Loaded d1. Inspecting input layout and running three Choice questions.", flush=True)
        prefix, _ = engine._prefix(STATE, [])
        report["state"] = STATE
        report["rendered_prefix"] = prefix
        answers = reader.answer_choice(STATE, QUESTIONS)
        report["trace"] = reader.last_trace
        report["forward_batches"] = len(reader.last_trace["batches"])
        report["answers"] = [
            {"question": question.question, "distribution": asdict(answer), "choice": answer.choice,
             "expected_choice": expected}
            for question, answer, expected in zip(QUESTIONS, answers, ("A", "C", "B"))
        ]
        # Check the actual loaded mask with a small state and two question groups.
        # The result is an observed property, not an assumed isolation rule.
        runner = inspect.getmodule(engine._sequences)
        attention = importlib.import_module(runner.pack_set.__module__)
        mask = attention.Sees(
            torch.tensor([2]), torch.tensor([[-1, -1, 1, 1, 2, 2]]), torch.ones((1, 6), dtype=torch.bool)
        ).rows(0, 6, torch.device("cpu"))[0, 0]
        report["mask_check"] = {
            "allowed": mask.tolist(),
            "state_sees_questions": bool(mask[:2, 2:].any()),
            "question_one_directly_sees_question_two": bool(mask[2:4, 4:6].any()),
            "question_two_directly_sees_question_one": bool(mask[4:6, 2:4].any()),
        }
        report["state_prefix_span_convention"] = "Zero-based half-open [0, state_prefix_end), including prompt markup."
        report["status"] = "ok"
    except Exception as error:
        report.update({"status": "failed", "error": str(error), "traceback": traceback.format_exc()})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
    print(f"Probe status {report['status']}. Saved {args.output} (SHA256 {digest}).", flush=True)
    if report["status"] != "ok":
        print(report["traceback"], file=sys.stderr)
        return 1
    for answer in report["answers"]:
        print(json.dumps(answer))
    print(json.dumps(report["mask_check"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
