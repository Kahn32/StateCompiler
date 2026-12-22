#!/usr/bin/env python3
"""Generate session-only Choice tasks, then label them with the source-session teacher."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from statecompiler.compile.questions import session_tasks, generate_self_study, label_self_study
from statecompiler.data.schema import load_histories, write_json
from statecompiler.eval.storage import fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('generate', 'label'), required=True)
    parser.add_argument('--histories', type=Path, default=Path('data/cache/histories.json'))
    parser.add_argument('--output-dir', type=Path, default=Path('data/self_study'))
    parser.add_argument('--generator', choices=('local', 'transformers'), default='local')
    parser.add_argument('--server', default='http://127.0.0.1:8080')
    parser.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--datasets', nargs='+', choices=('locomo10', 'longmemeval_s'),
                        default=['locomo10', 'longmemeval_s'], help='Histories to include')
    args = parser.parse_args()
    histories = [h for h in load_histories(args.histories) if h.dataset in args.datasets]
    session_identity = fingerprint({h.history_id: [{'id': s.id, 'date': s.date, 'text': s.text} for s in h.sessions] for h in histories})
    if args.stage == 'generate':
        from statecompiler.models.generation import LocalJSON, TransformersJSON
        generator = LocalJSON(args.server) if args.generator == 'local' else TransformersJSON()
        tasks = [task for history in histories for task in session_tasks(history.history_id, history.sessions, seed=args.seed)]
        records, counts = generate_self_study(tasks, generator, args.output_dir / 'task_cache', seed=args.seed,
            forbidden_questions=[q.question for h in histories for q in h.eval_questions])
        write_json(args.output_dir / 'questions.json', {'schema_version': 1, 'split': 'self_study', 'status': 'complete',
            'session_identity': session_identity, 'generator': generator.identity, 'counts': counts, 'records': records})
    else:
        from statecompiler.models.d1_api import D1Reader
        payload = json.loads((args.output_dir / 'questions.json').read_text())
        if payload['split'] != 'self_study' or payload['status'] != 'complete' or payload['session_identity'] != session_identity:
            raise ValueError('Self-study source sessions changed or question cache incomplete')
        reader = D1Reader.load(device=args.device)
        kept, counts = label_self_study(payload['records'], {h.history_id: h.sessions for h in histories}, reader,
                                       args.output_dir / 'teacher_checkpoint.json')
        write_json(args.output_dir / 'training_questions.json', {'schema_version': 1, 'split': 'self_study',
            'status': 'complete', 'teacher_revision': reader.model._revision(), 'counts': counts, 'records': kept})
    print(json.dumps(counts))
    with (Path(__file__).resolve().parents[1] / 'RESULTS.md').open('a') as stream:
        stream.write(f'\nSelf-study {args.stage}, command `{ " ".join(sys.argv) }`\n\n```json\n{json.dumps(counts)}\n```\n')


if __name__ == '__main__':
    main()
