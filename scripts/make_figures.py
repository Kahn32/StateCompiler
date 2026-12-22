#!/usr/bin/env python3
"""Create figures from completed measured runs and record missing inputs explicitly."""

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from statecompiler.data.schema import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--main", type=Path, default=Path("results/main/main_results.json")
    )
    parser.add_argument("--predictions", type=Path, nargs="*", default=[])
    parser.add_argument(
        "--ablations",
        type=Path,
        default=Path("results/ablations/ablation_accuracy.png"),
    )
    parser.add_argument(
        "--living", type=Path, default=Path("results/living/living_retention.png")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"figures": {}, "pending": []}
    for name, source in [
        ("layer_ablation", args.ablations),
        ("living_retention", args.living),
    ]:
        if source.exists():
            destination = args.output_dir / (name + ".png")
            shutil.copyfile(source, destination)
            manifest["figures"][name] = str(destination)
        else:
            manifest["pending"].append(name)
    if args.main.exists() or args.predictions:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    if args.main.exists():
        rows = [
            row
            for row in json.loads(args.main.read_text())["results"]
            if row["question_type"] == "all"
        ]
        for dataset in sorted({row["dataset"] for row in rows}):
            fig, ax = plt.subplots(figsize=(7, 4))
            for row in rows:
                memory = row["reader_memory_fp16_bytes_mean"]
                if row["dataset"] != dataset or memory is None:
                    continue
                low, high = row["ci95"]["accuracy"]
                ax.errorbar(
                    memory / 2**20,
                    row["accuracy"],
                    yerr=[
                        [max(0, row["accuracy"] - low)],
                        [max(0, high - row["accuracy"])],
                    ],
                    fmt="o",
                )
                ax.annotate(
                    row["method"],
                    (memory / 2**20, row["accuracy"]),
                    xytext=(4, 4),
                    textcoords="offset points",
                )
            ax.set(
                xscale="log",
                xlabel="Reader memory FP16 MiB",
                ylabel="Choice accuracy",
                ylim=(0, 1),
                title=dataset,
            )
            fig.tight_layout()
            path = args.output_dir / f"accuracy_memory_{dataset}.png"
            fig.savefig(path, dpi=180)
            plt.close(fig)
            manifest["figures"][f"accuracy_memory_{dataset}"] = str(path)
    else:
        manifest["pending"].append("accuracy_vs_memory")
    if args.predictions:
        from statecompiler.eval.metrics import metrics
        from statecompiler.eval.report import merge_predictions

        rows, _ = merge_predictions(args.predictions)
        datasets = sorted({row["dataset"] for row in rows})
        for dataset in datasets:
            selected = [
                row
                for row in rows
                if row["dataset"] == dataset and row["status"] == "ok"
            ]
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.plot([0, 1], [0, 1], color="gray", linestyle="--")
            methods = sorted(
                {
                    row["method"]
                    for row in selected
                    if row["method"] == "B1_full" or row["method"].startswith("Z_p")
                }
            )
            for method in methods:
                buckets = [[] for _ in range(15)]
                for row in selected:
                    if row["method"] != method:
                        continue
                    p = row["probabilities"]
                    pick = max(range(len(p)), key=p.__getitem__)
                    buckets[min(int(max(p) * 15), 14)].append(
                        (max(p), int(pick == row["gold_index"]))
                    )
                nonempty = [b for b in buckets if b]
                ax.plot(
                    [sum(p for p, _ in b) / len(b) for b in nonempty],
                    [sum(hit for _, hit in b) / len(b) for b in nonempty],
                    marker="o",
                    label=method,
                )
            ax.set(
                xlabel="Mean confidence",
                ylabel="Observed accuracy",
                xlim=(0, 1),
                ylim=(0, 1),
                title=dataset,
            )
            if methods:
                ax.legend()
            fig.tight_layout()
            path = args.output_dir / f"reliability_{dataset}.png"
            fig.savefig(path, dpi=180)
            plt.close(fig)
            manifest["figures"][f"reliability_{dataset}"] = str(path)
            singles = [
                row
                for row in selected
                if row["batch_question_count"] == 1
                and json.loads(row["metadata_json"])
                .get("reader_device", "")
                .startswith("mps")
            ]
            if singles:
                fig, ax = plt.subplots(figsize=(7, 4))
                for method in sorted({row["method"] for row in singles}):
                    group = [row for row in singles if row["method"] == method]
                    accuracy = metrics(
                        [row["probabilities"] for row in group],
                        [row["gold_index"] for row in group],
                    )["accuracy"]
                    seconds = sum(row["decision_seconds"] for row in group) / len(group)
                    ax.scatter(seconds, accuracy)
                    ax.annotate(method, (seconds, accuracy))
                ax.set(
                    xlabel="Single-question Mac decision seconds",
                    ylabel="Choice accuracy",
                    ylim=(0, 1),
                    title=dataset,
                )
                fig.tight_layout()
                path = args.output_dir / f"accuracy_time_{dataset}.png"
                fig.savefig(path, dpi=180)
                plt.close(fig)
                manifest["figures"][f"accuracy_time_{dataset}"] = str(path)
            else:
                manifest["pending"].append(f"accuracy_time_{dataset}")
    else:
        manifest["pending"] += ["reliability", "accuracy_vs_single_question_mac_time"]
    write_json(args.output_dir / "figure_manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
