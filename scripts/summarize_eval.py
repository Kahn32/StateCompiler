#!/usr/bin/env python3
"""Summarize successful prediction rows with history-clustered confidence intervals."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from statecompiler.eval.metrics import summarize
from statecompiler.data.schema import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('parquets', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, default=Path('results/eval_summary.json'))
    parser.add_argument('--bootstrap-repeats', type=int, default=2000)
    args = parser.parse_args()
    import pyarrow.parquet as pq
    tables = [pq.read_table(path) for path in args.parquets]
    if any((table.schema.metadata or {}).get(b"run_status") != b"complete" for table in tables):
        raise ValueError("An input run is incomplete. Resume it before summarizing accuracy.")
    rows = [row for table in tables for row in table.to_pylist()]
    keys = [(row['dataset'], row['method'], row['history_id'], row['question_id']) for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate predictions across input files')
    result = summarize(rows, repeats=args.bootstrap_repeats)
    write_json(args.output, {'bootstrap_repeats': args.bootstrap_repeats, 'results': result})
    lines = ['\n## Measured evaluation results\n', f'Command\n\n```sh\n{" ".join(sys.argv)}\n```\n',
             '| Dataset | Method | Type | Questions | Accuracy | ECE | Brier |', '| --- | --- | --- | --- | --- | --- | --- |']
    for row in result:
        lines.append(f"| {row['dataset']} | {row['method']} | {row['question_type']} | {row['questions']} | {row['accuracy']:.6f} | {row['ece']:.6f} | {row['brier']:.6f} |")
    with (Path(__file__).resolve().parents[1] / 'RESULTS.md').open('a') as stream:
        stream.write('\n'.join(lines) + '\n\nConfidence intervals are in the JSON summary.\n')
    print(args.output)


if __name__ == '__main__':
    main()
