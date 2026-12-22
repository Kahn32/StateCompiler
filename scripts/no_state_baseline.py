#!/usr/bin/env python3
"""Control: d1 answers each eval Choice with an empty state (question priors only)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from statecompiler.data.schema import load_histories
from statecompiler.models.d1_api import ChoiceQuestion, D1Reader

ids = sys.argv[1:] or ["locomo:conv-26", "locomo:conv-30"]
choices = {r["history_id"]: r["eval_questions"] for r in json.loads(Path("data/cache/eval_choices.json").read_text())["histories"]}
hist = {h.history_id: h for h in load_histories(Path("data/cache/histories_locomo.json"))}
reader = D1Reader.load(device="mps", revision="8d1a2371d74692795ed438fef5c425f2978c80f0")
out = {}
for hid in ids:
    src = {q.id: q for q in hist[hid].eval_questions}
    qs = choices[hid]
    rows = []
    for i in range(0, len(qs), 16):
        batch = qs[i:i + 16]
        ans = reader.answer_choice("", [ChoiceQuestion(src[q["id"]].question, q["options"]) for q in batch])
        rows += [{"question_id": q["id"], "correct": a.choice == q["correct_option"],
                  "probabilities": [a.post_temperature[l] for l in q["options"]],
                  "gold_index": list(q["options"]).index(q["correct_option"])} for q, a in zip(batch, ans)]
    out[hid] = {"n": len(rows), "accuracy": sum(r["correct"] for r in rows) / len(rows), "rows": rows}
    print(hid, out[hid]["n"], round(out[hid]["accuracy"], 3))
Path("results/no_state_baseline.json").write_text(json.dumps(out, indent=1))
