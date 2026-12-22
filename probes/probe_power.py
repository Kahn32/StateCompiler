#!/usr/bin/env python3
"""Save and validate a short local powermetrics sample before energy runs."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from statecompiler.measure.power import finish_sampler, start_sampler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/probe_power.txt"))
    args = parser.parse_args()
    _, samples = finish_sampler(start_sampler(1), 1, args.output)
    print(
        json.dumps(
            {"status": "ok", "samples": len(samples), "raw_file": str(args.output)}
        )
    )


if __name__ == "__main__":
    main()
