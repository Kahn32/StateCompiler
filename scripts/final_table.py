#!/usr/bin/env python3
"""Build the final LoCoMo comparison from saved prediction files.

Methods are compared only on the same questions (conv-26 and conv-30).
Accuracy CIs are a 2000-sample bootstrap over questions; with two
histories a history-level bootstrap would be meaningless.
"""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from statecompiler.eval.metrics import metrics  # noqa: E402

HISTORIES = ["locomo:conv-26", "locomo:conv-30"]


def stats(probs, gold, rng):
    probs = np.asarray([np.asarray(p, dtype=float) for p in probs])
    gold = np.asarray(gold)
    correct = probs.argmax(1) == gold
    boots = [correct[rng.integers(0, len(correct), len(correct))].mean() for _ in range(2000)]
    return {"n": int(len(correct)), "accuracy": float(correct.mean()),
            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            **{k if k != "ece" else "ece15": float(v) for k, v in metrics(probs.tolist(), gold.tolist()).items() if k != "accuracy"}}


def main():
    rng = np.random.default_rng(42)
    flagged = {r["question_id"] for r in json.loads(Path("results/choice_review.json").read_text())["rows"] if r["flags"]}
    frames = []
    for path in ["results/locomo_baselines_2/predictions.parquet", "results/locomo_baselines/predictions.parquet"]:
        if Path(path).exists():
            frames.append(pd.read_parquet(path))
    base = pd.concat(frames).drop_duplicates(["method", "history_id", "question_id"])
    rows = {m: g for m, g in base[base.history_id.isin(HISTORIES)].groupby("method")}
    for name, pattern in [("Z_p1024 (lr 0.01)", "results/memory_eval/{h}-p1024/predictions.parquet"),
                          ("Z_p1024 (lr 0.003, conv-26 only)", "results/memory_eval/{h}-p1024-lr003/predictions.parquet")]:
        parts = [pd.read_parquet(pattern.format(h=h.split(":")[1])) for h in HISTORIES
                 if Path(pattern.format(h=h.split(":")[1])).exists()]
        if parts:
            rows[name] = pd.concat(parts)
    ns = json.loads(Path("results/no_state_baseline.json").read_text())
    rows["No history (control)"] = pd.DataFrame([{**r, "history_id": h} for h in HISTORIES for r in ns[h]["rows"]])

    out = {}
    for name, df in rows.items():
        df = df[df.history_id.isin(HISTORIES)]
        entry = {"histories": sorted(df.history_id.unique()), **stats(df.probabilities, df.gold_index, rng)}
        clean = df[~df.question_id.isin(flagged)]
        entry["accuracy_unflagged"] = float((np.stack(clean.probabilities.map(np.asarray)).argmax(1) == clean.gold_index).mean())
        if "decision_seconds" in df:
            entry["mean_batch_seconds"] = float(df.decision_seconds.mean())
            entry["batch_note"] = "seconds per call; one call scores a batch of questions"
        for col in ("estimated_global_kv_bytes", "retrieval_index_bytes"):
            if col in df:
                entry[col] = float(df[col].mean())
        out[name] = entry
    Path("results/final_summary.json").write_text(json.dumps(out, indent=2))
    lines = ["| Method | Histories | n | Accuracy (95% CI) | Unflagged acc. | ECE | Brier | s per call |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name, e in out.items():
        sec = f"{e['mean_batch_seconds']:.1f}" if "mean_batch_seconds" in e else "-"
        lines.append(f"| {name} | {len(e['histories'])} | {e['n']} | {e['accuracy']:.3f} ({e['ci95'][0]:.3f}-{e['ci95'][1]:.3f}) "
                     f"| {e['accuracy_unflagged']:.3f} | {e['ece15']:.3f} | {e['brier']:.3f} | {sec} |")
    table = "\n".join(lines)
    Path("results/final_table.md").write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
