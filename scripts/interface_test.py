#!/usr/bin/env python3
"""Compare full d1 reads to reusable and question-conditioned global K/V replay."""

import argparse
import csv
import inspect
import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from statecompiler.models.d1_api import ChoiceQuestion, D1Reader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="JSON with state and questions containing question/options")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--state-tokens", type=int, default=8192)
    parser.add_argument("--questions", type=int, default=50)
    parser.add_argument("--output", type=Path, default=Path("results/interface_test.json"))
    args = parser.parse_args()
    if args.state_tokens < 1 or args.questions < 1:
        parser.error("state token and question counts must be positive")
    payload = json.loads(args.input.read_text())
    if not isinstance(payload["state"], str) or not payload["state"].strip():
        parser.error("input state must be nonempty text")
    questions = [ChoiceQuestion(item["question"], item["options"]) for item in payload["questions"][:args.questions]]
    if len(questions) != args.questions:
        parser.error("input does not contain the requested number of questions")
    for question in questions:
        question.as_d1()
    import torch
    from statecompiler.models.inject import GlobalMemory, global_kv

    reader = D1Reader.load(device=args.device)
    engine = reader.engine
    runner = inspect.getmodule(engine._sequences)
    backbone = runner.language_model(reader.model)
    typed = [engine.ask(question.as_d1()) for question in questions]
    original = engine._sequences([(payload["state"], typed, [])], set_size=1)
    if any(seq[3] is None for seq in original):
        raise RuntimeError("Interface experiment requires the inspected set mask")
    prefix = original[0][2][:original[0][3]]
    length = min(len(prefix), args.state_tokens)
    prefix = prefix[:length]
    separator = engine.tokenizer.encode("\n", add_special_tokens=False)
    if len(separator) != 1:
        raise RuntimeError("The tokenizer must encode a newline as one token for this fixed separator")
    separator_id = separator[0]
    report = {"status": "running", "model_revision": reader.model._revision(),
              "input": str(args.input.resolve()), "state_tokens": length,
              "questions": len(questions), "separator_token_id": separator_id,
              "position_offset": length, "rows": [], "summary": []}
    started = time.perf_counter()

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(args.output)

    def score(seq, question):
        slots = [(0, (0, 0), question, seq[5][0][0])]
        logits, _ = engine._slot_logits([seq], [0], slots, None)
        return engine._readouts([question], logits, [True])[0]

    # This sequence contains only the actual prefix tokens. No question or
    # options are present when the reusable tables are extracted.
    prefix_seq = (0, 0, prefix, length, [-1] * length, [[length - 1]], {})
    with torch.inference_mode():
        with global_kv(backbone, capture_length=length) as tables:
            score(prefix_seq, typed[0])
        reusable = GlobalMemory(tables)
        report["memory_bytes"] = reusable.memory_bytes
        for m in (0, 16, 64, 256):
            for index, (source, question) in enumerate(zip(original, typed)):
                old_end = source[3]
                suffix = source[2][old_end:]
                offsets = [position - old_end for position in source[5][0]]
                if len(offsets) != 1:
                    raise RuntimeError("Choice interface changed to multiple answer slots")
                tail = [separator_id] * m + suffix
                full = (0, 0, prefix + tail, length + m,
                        [-1] * (length + m) + [1] * len(suffix),
                        [[length + m + offset for offset in offsets]], {})
                reduced = (0, 0, tail, m, [-1] * m + [1] * len(suffix),
                           [[m + offset for offset in offsets]], {})
                with global_kv(backbone, capture_length=length) as oracle_tables:
                    full_probs = score(full, question)
                # The oracle uses the current question's prefix K/V. It is a
                # diagnostic upper bound and cannot serve a new question.
                oracle = GlobalMemory(oracle_tables)
                for name, memory in (("state_only", reusable), ("question_conditioned", oracle)):
                    with global_kv(backbone, memory=memory):
                        replay = score(reduced, question)
                    kl = sum(p * (math.log(max(p, 1e-30)) - math.log(max(q, 1e-30)))
                             for p, q in zip(full_probs, replay) if p > 0)
                    report["rows"].append({"separator_tokens": m, "question_index": index,
                                           "memory_source": name, "kl_full_to_replay": kl,
                                           "top1_agreement": max(range(len(full_probs)), key=full_probs.__getitem__)
                                           == max(range(len(replay)), key=replay.__getitem__),
                                           "full_probabilities": full_probs, "replay_probabilities": replay})
                save()
                print(f"separator {m}, question {index + 1}/{len(questions)}", flush=True)
    for m in (0, 16, 64, 256):
        for name in ("state_only", "question_conditioned"):
            rows = [row for row in report["rows"] if row["separator_tokens"] == m and row["memory_source"] == name]
            report["summary"].append({"separator_tokens": m, "memory_source": name,
                                      "mean_kl": sum(row["kl_full_to_replay"] for row in rows) / len(rows),
                                      "top1_agreement": sum(row["top1_agreement"] for row in rows) / len(rows)})
    report.update({"status": "ok", "elapsed_seconds": time.perf_counter() - started})
    save()
    table = args.output.with_suffix(".csv")
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report["summary"][0]))
        writer.writeheader()
        writer.writerows(report["summary"])
    results = Path(__file__).resolve().parents[1] / "RESULTS.md"
    lines = ["\n## Step 3. Measured interface replay\n", f"Command run from the repository root\n\n```sh\n{' '.join(sys.argv)}\n```\n",
             "| Separator tokens | Memory source | Mean KL | Top-1 agreement |",
             "| --- | --- | --- | --- |"]
    for row in report["summary"]:
        lines.append(f"| {row['separator_tokens']} | {row['memory_source']} | {row['mean_kl']:.8g} | {row['top1_agreement']:.4f} |")
    with results.open("a") as stream:
        stream.write("\n".join(lines) + "\n")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
