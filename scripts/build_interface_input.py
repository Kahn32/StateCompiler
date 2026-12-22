#!/usr/bin/env python3
"""Build data/cache/interface_input.json for scripts/interface_test.py.

The state is the leading sessions of one history, up to about --state-tokens
d1 tokens. Questions are self-study questions (never evaluation questions)
whose source sessions all lie inside that state.
"""

import argparse
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from statecompiler.baselines.run import render_sessions
from statecompiler.data.choices import normalized
from statecompiler.data.schema import load_histories, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--histories", type=Path, default=Path("data/cache/histories.json"))
    parser.add_argument("--task-cache", type=Path, default=Path("data/self_study/locomo/task_cache"),
                        help="validated self-study task replies (questions.json is only written at the end)")
    parser.add_argument("--history-id", default="locomo:conv-26")
    parser.add_argument("--state-tokens", type=int, default=8192)
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("data/cache/interface_input.json"))
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("LiquidAI/d1-2B", revision="8d1a2371d74692795ed438fef5c425f2978c80f0", trust_remote_code=True)
    history = next(h for h in load_histories(args.histories) if h.history_id == args.history_id)
    chosen = []
    for session in history.sessions:
        trial = render_sessions(chosen + [session])
        if len(tokenizer.encode(trial, add_special_tokens=False)) > args.state_tokens:
            break
        chosen.append(session)
    state = render_sessions(chosen)
    inside = {s.id for s in chosen}
    forbidden = {normalized(q.question) for q in history.eval_questions}
    cached = [r for path in sorted(args.task_cache.glob("*.json")) for r in json.loads(path.read_text())["records"]]
    pool = [r for r in cached
            if r["history_id"] == history.history_id and set(r["source_session_ids"]) <= inside
            and normalized(r["question"]) not in forbidden]
    if len(pool) < args.count:
        raise SystemExit(f"Only {len(pool)} self-study questions fall inside the state")
    picked = random.Random(args.seed).sample(pool, args.count)
    write_json(args.output, {
        "history_id": history.history_id, "sessions": sorted(inside, key=[s.id for s in history.sessions].index),
        "state_tokens": len(tokenizer.encode(state, add_special_tokens=False)), "state": state,
        "question_source": "self_study (not evaluation)",
        "questions": [{"id": r["id"], "question": r["question"], "options": r["options"]} for r in picked],
    })
    print(f"{len(chosen)} sessions, {len(picked)} questions -> {args.output}")


if __name__ == "__main__":
    main()
