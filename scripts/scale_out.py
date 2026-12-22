#!/usr/bin/env python3
"""Resume a per-history memory sweep, with a measured pilot cost estimate."""
import argparse
import gc
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from statecompiler.compile.inputs import load_inputs, records_for, check_teacher
from statecompiler.compile.plan import TrainConfig
from statecompiler.eval.storage import fingerprint
from statecompiler.data.schema import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--histories', type=Path, default=Path('data/cache/histories.json'))
    parser.add_argument('--training', type=Path, default=Path('data/self_study/training_questions.json'))
    parser.add_argument('--choices', type=Path, default=Path('data/cache/eval_choices.json'))
    parser.add_argument('--output-dir', type=Path, default=Path('results/scale'))
    parser.add_argument('--device', default='auto', choices=('auto', 'cpu', 'mps', 'cuda'))
    parser.add_argument('--steps', type=int, default=500)
    parser.add_argument('--slots', type=int, nargs='+', default=[256, 1024, 2048])
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    from statecompiler.models.d1_api import D1Reader
    from statecompiler.compile.train import train_memory
    from statecompiler.eval.memory import evaluate_memory
    histories, payload = load_inputs(args.histories, args.training)
    choice_payload = json.loads(args.choices.read_text())
    if choice_payload['split'] != 'evaluation' or choice_payload['status'] != 'complete':
        raise ValueError('Scale-out requires the complete evaluation Choice cache')
    choices = {row['history_id']: row['eval_questions'] for row in choice_payload['histories']}
    reader = D1Reader.load(device=args.device, revision=payload['teacher_revision'])
    check_teacher(payload, reader)
    jobs = [(history, slots) for history in histories for slots in args.slots]
    if args.pilot:
        preferred = next((h for h in histories if h.dataset == 'longmemeval_s'), histories[0])
        jobs = [(preferred, 1024)]
    for history, slots in jobs:
        directory = args.output_dir / ('pilot' if args.pilot else 'sweep') / fingerprint(history.history_id)[:16] / f'p{slots}'
        steps = min(args.steps, 50) if args.pilot else args.steps
        trained, metadata = train_memory(reader, history, records_for(payload, history.history_id), directory / 'compile',
                                         TrainConfig(slots=slots, steps=steps))
        del trained
        gc.collect()
        if args.pilot:
            # One pilot cannot measure slot scaling. This extrapolation states
            # its fixed-per-job assumption and leaves generation/evaluation out.
            per_job = metadata['compile_seconds'] / max(metadata['steps_completed'], 1) * args.steps
            estimate = {'device': str(reader.engine.device), 'estimate_kind': 'device_wall_time', 'pilot_history': history.history_id, 'pilot_steps': metadata['steps_completed'],
                        'pilot_seconds': metadata['compile_seconds'], 'target_histories': len(histories),
                        'target_slot_counts': args.slots, 'target_steps_per_job': args.steps,
                        'estimated_compile_hours': per_job * len(histories) * len(args.slots) / 3600,
                        'assumptions': 'Same seconds per step for every history and slot count. Includes pilot overhead in step average. Excludes generation, teacher labels, evaluation, and model loading.'}
            write_json(args.output_dir / 'pilot_estimate.json', estimate)
            print(json.dumps(estimate, indent=2))
        else:
            evaluate_memory(reader, history, choices[history.history_id], directory / 'compile/memory.safetensors', directory / 'eval')
            print(f'{history.history_id} p={slots} compiled and evaluated', flush=True)


if __name__ == '__main__':
    main()
