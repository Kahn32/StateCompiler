#!/usr/bin/env python3
"""Flag evaluation Choices whose distractors may be wrong, ambiguous, or give the answer away.

This is an automatic screen, not a human review. It writes one flag list per
question and a summary. Flagged questions stay in the cohort; the report
gives accuracy with and without them so the effect is visible.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from statecompiler.data.choices import normalized

NUMBER = re.compile(r"-?\d+(?:[.,]\d+)?")


def words(text):
    return set(re.findall(r"\w+", normalized(text)))


def flags_for(question):
    gold = question["options"][question["correct_option"]]
    others = [v for k, v in question["options"].items() if k != question["correct_option"]]
    flags = []
    g = normalized(gold)
    for d in others:
        n = normalized(d)
        if g and (g in n or n in g):
            flags.append("substring_of_gold")
        a, b = words(gold), words(d)
        if a and b and len(a & b) / len(a | b) >= 0.8:
            flags.append("high_word_overlap")
        if NUMBER.findall(g) and sorted(NUMBER.findall(g)) == sorted(NUMBER.findall(n)):
            flags.append("same_numbers_as_gold")
    lengths = [len(d) for d in others]
    if lengths and len(gold) > 2.5 * max(lengths) and len(gold) > 20:
        flags.append("gold_much_longer")
    if lengths and len(gold) * 2.5 < min(lengths) and min(lengths) > 20:
        flags.append("gold_much_shorter")
    return sorted(set(flags))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--choices", type=Path, default=Path("data/cache/eval_choices.json"))
    parser.add_argument("--output", type=Path, default=Path("results/choice_review.json"))
    args = parser.parse_args()
    payload = json.loads(args.choices.read_text())
    rows, counts, by_dataset = [], Counter(), Counter()
    for history in payload["histories"]:
        for q in history["eval_questions"]:
            f = flags_for(q)
            rows.append({"history_id": history["history_id"], "question_id": q["id"], "flags": f})
            counts.update(f)
            by_dataset[(history["dataset"], bool(f))] += 1
    summary = {"questions": len(rows), "flagged": sum(bool(r["flags"]) for r in rows), "flag_counts": dict(counts),
               "by_dataset": {f"{d}:{'flagged' if k else 'clean'}": v for (d, k), v in sorted(by_dataset.items())},
               "method": "automatic string screen; not a human or semantic review"}
    args.output.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
