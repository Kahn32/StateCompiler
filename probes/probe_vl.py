#!/usr/bin/env python3
"""Inspect VL text layout, global layers, and label-token likelihoods."""

import argparse
import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/probe_vl.json"))
    args = parser.parse_args()
    result = {"status": "failed"}
    try:
        from statecompiler.models.vl_api import VLReader

        reader = VLReader.load()
        prefix = reader.prefix(
            "Kahn lives in Brampton.",
            "Where does Kahn live?",
            dict(A="Brampton", B="Ottawa"),
        )
        result.update(
            status="ok",
            revision=reader.revision,
            prefix_ids=prefix.tolist(),
            label_tokens={
                label: reader.tokenizer.encode(label, add_special_tokens=False)
                for label in "ABCD"
            },
            layers=list(reader.backbone.config.layer_types),
            probabilities=reader.choice(
                "Kahn lives in Brampton.",
                "Where does Kahn live?",
                dict(A="Brampton", B="Ottawa"),
            ),
        )
    except Exception:
        result["traceback"] = traceback.format_exc()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
