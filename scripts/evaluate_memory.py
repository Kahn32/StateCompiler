#!/usr/bin/env python3
"""Evaluate a compiled artifact with an explicit inference batch size."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--histories", type=Path, default=Path("data/cache/histories.json")
    )
    parser.add_argument(
        "--choices", type=Path, default=Path("data/cache/eval_choices.json")
    )
    parser.add_argument("--memory", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/memory_eval"))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    from statecompiler.data.schema import load_histories
    from statecompiler.eval.memory import evaluate_memory
    from statecompiler.models.d1_api import D1Reader

    meta = json.loads(args.memory.with_suffix(".json").read_text())
    history = next(
        h for h in load_histories(args.histories) if h.history_id == meta["history_id"]
    )
    payload = json.loads(args.choices.read_text())
    if payload["split"] != "evaluation" or payload["status"] != "complete":
        raise ValueError("A complete evaluation Choice cache is required")
    choices = next(
        row["eval_questions"]
        for row in payload["histories"]
        if row["history_id"] == history.history_id
    )
    reader = D1Reader.load(
        device=args.device, revision=meta["identity"]["reader_revision"]
    )
    evaluate_memory(
        reader,
        history,
        choices,
        args.memory,
        args.output_dir,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
