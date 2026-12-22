#!/usr/bin/env python3
"""Merge complete measured runs and produce main tables, CIs and supported findings."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from statecompiler.eval.report import merge_predictions, write_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', nargs='+', type=Path)
    parser.add_argument('--output-dir', type=Path, default=Path('results/main'))
    parser.add_argument('--bootstrap-repeats', type=int, default=2000)
    args = parser.parse_args()
    rows, files = merge_predictions(args.inputs)
    _, observations = write_report(rows, args.output_dir, args.bootstrap_repeats)
    with (Path(__file__).resolve().parents[1] / 'RESULTS.md').open('a') as stream:
        stream.write(f'\nMain measured results from `{ " ".join(sys.argv) }`\n\n')
        stream.write(f'Merged {len(files)} complete parquet files and {len(rows)} predictions.\n\n')
        stream.write('\n'.join(f'- {text}' for text in observations) + '\n')
        stream.write('\n' + (args.output_dir / 'main_results.md').read_text() + '\n')
    print(args.output_dir / 'main_results.md')


if __name__ == '__main__':
    main()
