#!/usr/bin/env python3
"""Download or load the two benchmarks and cache the normalized evaluation histories."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from statecompiler.data.loaders import LONGMEMEVAL_URL, LOCOMO_URL, load_longmemeval, load_locomo, stratified_subset
from statecompiler.data.schema import save_histories, write_json


def download(url: str, destination: Path):
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".download")
    try:
        with urlopen(url, timeout=120) as source, partial.open("wb") as target:
            shutil.copyfileobj(source, target)
        # Avoid retaining an HTML error page as a dataset cache.
        with partial.open() as source:
            if not source.read(100).lstrip().startswith("["):
                raise ValueError("Dataset download is not a JSON array")
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def token_statistics(histories, tokenizer):
    rows = []
    for history in histories:
        counts = [len(tokenizer.encode(session.text, add_special_tokens=False)) for session in history.sessions]
        rows.append({"history_id": history.history_id, "dataset": history.dataset,
                     "session_count": len(history.sessions), "eval_question_count": len(history.eval_questions),
                     "state_tokens": len(tokenizer.encode(history.state_text(), add_special_tokens=False)),
                     "session_tokens": counts})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--longmemeval", type=Path, default=Path("data/raw/longmemeval_s.json"))
    parser.add_argument("--locomo", type=Path, default=Path("data/raw/locomo10.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/cache"))
    parser.add_argument("--size", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-token-stats", action="store_true", help="Prepare records without downloading a tokenizer")
    args = parser.parse_args()
    for url, path in ((LONGMEMEVAL_URL, args.longmemeval), (LOCOMO_URL, args.locomo)):
        download(url, path)
    longmem = load_longmemeval(args.longmemeval)
    selected = stratified_subset(longmem, args.size, args.seed)
    locomo = load_locomo(args.locomo)
    histories = selected + locomo
    save_histories(args.output_dir / "histories.json", histories)
    (args.output_dir / "token_stats.json").unlink(missing_ok=True)
    manifest = {"schema_version": 1, "split": "evaluation", "seed": args.seed,
                "sources": [{"dataset": name, "url": url, "local_path": str(path.resolve()), "sha256": sha256(path)}
                            for name, url, path in (("longmemeval_s", LONGMEMEVAL_URL, args.longmemeval),
                                                    ("locomo10", LOCOMO_URL, args.locomo))],
                "longmemeval_eligible_histories": len(longmem),
                "selected_history_ids": [history.history_id for history in selected],
                "question_type_counts": dict(Counter(history.eval_questions[0].type for history in selected)),
                "locomo_histories": len(locomo),
                "locomo_unresolved_evidence_turns": sum(len(question.unresolved_evidence_turn_ids)
                                                        for history in locomo for question in history.eval_questions),
                "locomo_skipped_adversarial": sum(history.metadata["skipped_adversarial"] for history in locomo),
                "token_statistics": "skipped" if args.skip_token_stats else "pending"}
    write_json(args.output_dir / "manifest.json", manifest)
    if not args.skip_token_stats:
        from huggingface_hub import HfApi
        from transformers import AutoTokenizer
        model = "LiquidAI/d1-2B"
        commit = HfApi().model_info(model).sha
        tokenizer = AutoTokenizer.from_pretrained(model, revision=commit)
        rows = token_statistics(histories, tokenizer)
        write_json(args.output_dir / "token_stats.json", {"tokenizer": model, "revision": commit, "histories": rows})
        for row in rows:
            print(f"{row['history_id']}  {row['state_tokens']} tokens  {row['session_count']} sessions")
        manifest["token_statistics"] = "complete"
        write_json(args.output_dir / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
