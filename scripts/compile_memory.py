#!/usr/bin/env python3
"""Compile one history. Defaults to the first LoCoMo conversation and 1024 slots."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from statecompiler.compile.plan import TrainConfig
from statecompiler.compile.inputs import load_inputs, records_for, check_teacher


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--histories', type=Path, default=Path('data/cache/histories.json'))
    parser.add_argument('--training', type=Path, default=Path('data/self_study/training_questions.json'))
    parser.add_argument('--history-id')
    parser.add_argument('--slots', type=int, default=1024)
    parser.add_argument('--steps', type=int, default=500)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--tau', type=float, default=1.)
    parser.add_argument('--learning-rate', type=float, default=0.01)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--init', choices=('tokens', 'random', 'captured_strided', 'captured_chunks'), default='tokens')
    parser.add_argument('--output-dir', type=Path, default=Path('results/compile_first_locomo'))
    parser.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    args = parser.parse_args()
    from statecompiler.models.d1_api import D1Reader
    from statecompiler.compile.train import train_memory
    histories, payload = load_inputs(args.histories, args.training)
    eligible = [h for h in histories if h.history_id == args.history_id] if args.history_id else [h for h in histories if h.dataset == 'locomo10']
    if not eligible:
        raise ValueError('No matching history; prepare the LoCoMo data or pass --history-id')
    history = eligible[0]
    reader = D1Reader.load(device=args.device, revision=payload['teacher_revision'])
    check_teacher(payload, reader)
    _, metadata = train_memory(reader, history, records_for(payload, history.history_id), args.output_dir,
        TrainConfig(slots=args.slots, steps=args.steps, batch_size=args.batch_size, tau=args.tau, init=args.init,
        learning_rate=args.learning_rate, patience=args.patience))
    print(json.dumps(metadata, indent=2))
    with (Path(__file__).resolve().parents[1] / 'RESULTS.md').open('a') as stream:
        stream.write(f'\nCompiler run `{ " ".join(sys.argv) }`\n\n```json\n{json.dumps(metadata, indent=2)}\n```\n')


if __name__ == '__main__':
    main()
