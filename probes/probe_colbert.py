#!/usr/bin/env python3
"""Probe Liquid's published MultiVectorEncoder API before running B3."""
import argparse
import inspect
import json
from pathlib import Path
import sys
import traceback
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results/probe_colbert.json'))
    args = parser.parse_args()
    report = {'status': 'failed', 'model': 'LiquidAI/LFM2-ColBERT-350M'}
    try:
        from statecompiler.baselines.retrieval import load_colbert
        model = load_colbert()
        queries = model.encode_query('Which planet is red?')
        documents = model.encode_document(['Mars is red.', 'Venus has a thick atmosphere.'])
        scores = model.similarity(queries, documents)
        report.update({'query_shape': list(queries.shape), 'document_shapes': [list(d.shape) for d in documents],
                       'score_shape': list(scores.shape), 'scores': scores.detach().cpu().tolist(),
                       'class': f'{type(model).__module__}.{type(model).__name__}',
                       'encode_query_signature': str(inspect.signature(model.encode_query)),
                       'encode_document_signature': str(inspect.signature(model.encode_document)),
                       'tokenizer_class': type(model.tokenizer).__name__, 'status': 'ok'})
    except Exception:
        report['traceback'] = traceback.format_exc()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    return 0 if report['status'] == 'ok' else 1


if __name__ == '__main__':
    raise SystemExit(main())
