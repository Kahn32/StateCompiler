#!/usr/bin/env python3
"""Evaluate zero-shot and optional jointly trained memory through the sibling VL reader."""

import argparse
import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from statecompiler.compile.inputs import load_inputs, records_for
from statecompiler.data.schema import load_histories, write_json
from statecompiler.eval.storage import fingerprint


def answer_scores(answer, gold):
    def normalize(text):
        return re.sub(r"\W+", " ", text.casefold()).strip()

    actual, expected = normalize(answer), normalize(gold)
    return {
        "exact_match": actual == expected,
        "fuzzy_score": SequenceMatcher(None, actual, expected).ratio(),
        "fuzzy_match": SequenceMatcher(None, actual, expected).ratio() >= 0.8,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--histories", type=Path, default=Path("data/cache/histories.json")
    )
    parser.add_argument(
        "--choices", type=Path, default=Path("data/cache/eval_choices.json")
    )
    parser.add_argument(
        "--training", type=Path, default=Path("data/self_study/training_questions.json")
    )
    parser.add_argument("--memory", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/cross_reader"))
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--joint-steps", type=int, default=0)
    parser.add_argument("--beta", type=float, default=1.0)
    args = parser.parse_args()
    import torch

    from statecompiler.compile.artifacts import load_memory
    from statecompiler.compile.plan import TrainConfig
    from statecompiler.compile.train import train_memory
    from statecompiler.models.d1_api import D1Reader
    from statecompiler.models.vl_api import JointVLLoss, VLReader

    meta = json.loads(args.memory.with_suffix(".json").read_text())
    histories = load_histories(args.histories)
    history = next(h for h in histories if h.history_id == meta["history_id"])
    if history.dataset != "locomo10":
        raise ValueError("The cross-reader experiment uses a LoCoMo history")
    cache = json.loads(args.choices.read_text())
    if cache["status"] != "complete" or cache["split"] != "evaluation":
        raise ValueError("Complete evaluation Choice records are required")
    questions = next(
        row["eval_questions"]
        for row in cache["histories"]
        if row["history_id"] == history.history_id
    )
    dtype = (
        torch.bfloat16
        if args.device == "mps"
        or args.device == "cuda"
        and torch.cuda.is_bf16_supported()
        else torch.float32
    )
    vl = VLReader.load(device="cpu", dtype=dtype)
    artifacts = {"zero_shot": args.memory}
    if args.joint_steps:
        _, training = load_inputs(args.histories, args.training)
        if training["teacher_revision"] != meta["identity"]["reader_revision"]:
            raise ValueError(
                "Joint training teacher revision differs from the memory reader"
            )
        d1 = D1Reader.load(device=args.device, revision=training["teacher_revision"])
        initial = load_memory(args.memory, args.device, torch.float32)
        objective = JointVLLoss(d1, vl, history, args.beta)
        memory, _ = train_memory(
            d1,
            history,
            records_for(training, history.history_id),
            args.output_dir / "joint",
            TrainConfig(
                slots=meta["slots"],
                steps=args.joint_steps,
                layers=tuple(meta["layers"]),
            ),
            initial_memory=initial,
            auxiliary_loss=objective,
        )
        artifacts["joint"] = args.output_dir / "joint/memory.safetensors"
        del memory, initial, objective
        d1.model.to("cpu")
        del d1
    vl.model.to(args.device).eval()
    identity = {
        "history": history.history_id,
        "vl_revision": vl.revision,
        "choices": fingerprint(questions),
        "artifacts": {
            key: fingerprint(json.loads(path.with_suffix(".json").read_text()))
            for key, path in artifacts.items()
        },
        "device": args.device,
        "version": 1,
    }
    path = args.output_dir / "cross_reader.json"
    result = {"status": "partial", "identity": identity, "rows": []}
    if path.exists():
        result = json.loads(path.read_text())
        if result["identity"] != identity:
            raise ValueError("Cross-reader inputs changed. Use a new output directory.")
    done = {(row["mode"], row["question_id"]) for row in result["rows"]}
    for mode in ("full", *artifacts):
        memory = (
            load_memory(artifacts[mode], args.device, dtype) if mode != "full" else None
        )
        for question in questions:
            if (mode, question["id"]) in done:
                continue
            state = history.state_text() if mode == "full" else ""
            probabilities = vl.choice(
                state, question["question"], question["options"], memory
            )
            answer = vl.answer(state, question["question"], memory)
            result["rows"].append(
                {
                    "mode": mode,
                    "question_id": question["id"],
                    "probabilities": probabilities,
                    "choice_correct": max(probabilities, key=probabilities.__getitem__)
                    == question["correct_option"],
                    "answer": answer,
                    **answer_scores(answer, question["gold"]),
                }
            )
            write_json(path, result)
    result["status"] = "complete"
    result["summary"] = {
        mode: {
            "choice_accuracy": sum(
                r["choice_correct"] for r in result["rows"] if r["mode"] == mode
            )
            / len(questions),
            "exact_match": sum(
                r["exact_match"] for r in result["rows"] if r["mode"] == mode
            )
            / len(questions),
            "fuzzy_match": sum(
                r["fuzzy_match"] for r in result["rows"] if r["mode"] == mode
            )
            / len(questions),
            "mean_fuzzy_score": sum(
                r["fuzzy_score"] for r in result["rows"] if r["mode"] == mode
            )
            / len(questions),
        }
        for mode in ("full", *artifacts)
    }
    full = result["summary"]["full"]["choice_accuracy"]
    result["transfer_gap"] = {
        mode: full - result["summary"][mode]["choice_accuracy"] for mode in artifacts
    }
    write_json(path, result)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
