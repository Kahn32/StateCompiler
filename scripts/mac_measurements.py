#!/usr/bin/env python3
"""Measure B1, BM25 B3, and Z_2048 package-rail energy on one Mac history."""

import argparse
import json
import platform
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from statecompiler.data.schema import write_json
from statecompiler.measure.power import finish_sampler, integrate, start_sampler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--histories", type=Path, default=Path("data/cache/histories.json")
    )
    parser.add_argument("--memory", type=Path, required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--options", required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/mac"))
    parser.add_argument("--cooldown", type=float, default=10.0)
    args = parser.parse_args()
    if platform.system() != "Darwin":
        raise RuntimeError("powermetrics measurements require macOS")
    from statecompiler.demo import load_session

    session = load_session(args.histories, args.memory, "mps")
    if session.memory.slots != 2048:
        raise ValueError("Step 13 requires the p=2048 artifact")
    options = json.loads(args.options)
    output = {
        "status": "partial",
        "platform": platform.platform(),
        "history_id": session.history.history_id,
        "power_scope": "powermetrics estimated CPU plus GPU rails, idle-subtracted; within-device comparison",
        "rows": [],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    # Authorize sudo in the interactive terminal before invoking this script.
    # The subprocess itself always uses noninteractive sudo.
    for repeat in range(3):
        methods = ["B1_full", "B3", "Z"]
        random.Random(42 + repeat).shuffle(methods)
        for method in methods:
            warm = session.answer(method, args.question, options)
            idle = start_sampler(30)
            raw, samples = finish_sampler(
                idle, 30, args.output_dir / f"{repeat}_{method}_idle.txt"
            )
            (args.output_dir / f"{repeat}_{method}_idle.txt").write_text(raw)
            idle_duration = samples[-1]["end"]
            idle_watts = integrate(samples, 0, idle_duration) / idle_duration
            window = max(2.0, warm["total_seconds"] * 4)
            process = start_sampler(window + 1)
            begin = time.perf_counter()
            decisions = []
            while time.perf_counter() - begin < window - max(
                warm["total_seconds"], 0.1
            ):
                decisions.append(session.answer(method, args.question, options))
            work_end = time.perf_counter() - begin
            raw, samples = finish_sampler(
                process, window + 1, args.output_dir / f"{repeat}_{method}_work.txt"
            )
            (args.output_dir / f"{repeat}_{method}_work.txt").write_text(raw)
            if not decisions:
                raise RuntimeError("Measurement window contained no decisions")
            gross = integrate(samples, 0, work_end)
            net = gross - idle_watts * work_end
            row = {
                "repeat": repeat,
                "method": decisions[0]["method"],
                "decisions": len(decisions),
                "idle_watts": idle_watts,
                "work_seconds": work_end,
                "gross_joules": gross,
                "net_joules_per_decision": net / len(decisions),
                "mean_decision_seconds": sum(d["total_seconds"] for d in decisions)
                / len(decisions),
                "peak_accelerator_memory_bytes": max(
                    d["peak_accelerator_memory_bytes"] for d in decisions
                ),
                "reader_memory_fp16_bytes": decisions[0]["reader_memory_fp16_bytes"],
            }
            output["rows"].append(row)
            write_json(args.output_dir / "mac_measurements.json", output)
            time.sleep(args.cooldown)
    means = {}
    for method in sorted({row["method"] for row in output["rows"]}):
        rows = [row for row in output["rows"] if row["method"] == method]
        means[method] = {
            "net_joules_per_decision": sum(r["net_joules_per_decision"] for r in rows)
            / len(rows),
            "decision_seconds": sum(r["mean_decision_seconds"] for r in rows)
            / len(rows),
        }
    base = means["B1_full"]
    for row in means.values():
        row["relative_net_energy_vs_B1"] = (
            row["net_joules_per_decision"] / base["net_joules_per_decision"]
            if base["net_joules_per_decision"] > 0
            else None
        )
        row["relative_latency_vs_B1"] = (
            row["decision_seconds"] / base["decision_seconds"]
        )
    output["summary"] = means
    output["status"] = "complete"
    write_json(args.output_dir / "mac_measurements.json", output)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
