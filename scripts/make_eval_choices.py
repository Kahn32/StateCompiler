#!/usr/bin/env python3
"""Create reproducible evaluation Choice questions using a local LFM3 server."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from statecompiler.data.choices import LocalGenerator, make_choice
from statecompiler.data.schema import load_histories, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--histories", type=Path, default=Path("data/cache/histories.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/cache"))
    parser.add_argument("--server", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="LiquidAI/LFM3-1.7B")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    histories = load_histories(args.histories)
    generator = LocalGenerator(args.server, args.model)
    model_info = generator.model_info()
    generator_id = args.model + ":" + hashlib.sha256(json.dumps(model_info, sort_keys=True).encode()).hexdigest()
    output = {"schema_version": 1, "split": "evaluation", "seed": args.seed,
              "generator": args.model, "server_model_info": model_info, "status": "partial", "histories": []}
    write_json(args.output_dir / "eval_choices.json", output)
    for history in histories:
        questions, excluded = [], []
        for question in history.eval_questions:
            try:
                questions.append(make_choice(question, generate=generator, cache_dir=args.output_dir / "distractors",
                                             generator_id=generator_id, seed=args.seed))
            except ValueError as error:
                # No valid Choice after every attempt. The question leaves the
                # cohort for every method, with its reason kept here.
                excluded.append({"id": question.id, "reason": str(error)})
        output["histories"].append({"history_id": history.history_id, "dataset": history.dataset,
                                    "eval_questions": questions, "excluded": excluded})
        write_json(args.output_dir / "eval_choices.json", output)
        print(f"{history.history_id}: {len(questions)} Choice questions cached", flush=True)
    output["excluded_total"] = sum(len(h["excluded"]) for h in output["histories"])
    output["status"] = "complete"
    write_json(args.output_dir / "eval_choices.json", output)
    print(json.dumps({"histories": len(histories), "status": "complete"}))


if __name__ == "__main__":
    main()
