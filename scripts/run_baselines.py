#!/usr/bin/env python3
"""Run reproducible B1-B4 decision baselines and export the common parquet schema."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from statecompiler.data.schema import load_histories, write_json
from statecompiler.models.d1_api import D1Reader
from statecompiler.baselines.run import run_baselines, METHODS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--histories', type=Path, default=Path('data/cache/histories.json'))
    parser.add_argument('--choices', type=Path, default=Path('data/cache/eval_choices.json'))
    parser.add_argument('--output-dir', type=Path, default=Path('results/baselines'))
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    parser.add_argument('--revision', default='main')
    parser.add_argument('--device', default='auto', choices=('auto', 'cpu', 'mps', 'cuda'))
    parser.add_argument('--retriever', choices=('auto', 'colbert', 'bm25'), default='auto')
    parser.add_argument('--server', default='http://127.0.0.1:8080')
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args()
    import pyarrow  # Check the export dependency before loading any weights.
    from statecompiler.baselines.retrieval import load_colbert
    from statecompiler.models.generation import LocalJSON
    histories = load_histories(args.histories)
    choices = json.loads(args.choices.read_text())
    colbert, resolved, fallback = None, args.retriever, None
    if any(method.startswith('B3') for method in args.methods) and resolved in ('auto', 'colbert'):
        try:
            colbert = load_colbert()
            colbert.similarity(colbert.encode_query('probe'), colbert.encode_document(['probe document']))
            resolved = 'colbert'
        except (ImportError, OSError, RuntimeError) as error:
            if args.retriever == 'colbert':
                raise
            resolved, fallback = 'bm25', f'{type(error).__name__}: {error}'
            print(f'ColBERT unavailable. Using BM25. Reason: {fallback}', flush=True)
    generator = LocalJSON(args.server) if 'B4_notes' in args.methods else None
    reader = D1Reader.load(device=args.device, revision=args.revision)
    write_json(args.output_dir / 'retrieval_status.json', {'requested': args.retriever, 'actual': resolved, 'fallback': fallback})
    run_baselines(histories, choices, reader, args.output_dir, methods=args.methods,
                  retriever=resolved, colbert=colbert, generator=generator, batch_size=args.batch_size)


if __name__ == '__main__':
    main()
