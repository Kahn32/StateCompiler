#!/usr/bin/env python3
"""Run LoCoMo layer, initialization, and temperature ablations at fixed capacity."""
import argparse
import gc
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from statecompiler.compile.inputs import load_inputs, records_for, check_teacher
from statecompiler.compile.plan import TrainConfig, ablation_plan
from statecompiler.eval.storage import fingerprint
from statecompiler.data.schema import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--histories', type=Path, default=Path('data/cache/histories.json'))
    parser.add_argument('--training', type=Path, default=Path('data/self_study/training_questions.json'))
    parser.add_argument('--choices', type=Path, default=Path('data/cache/eval_choices.json'))
    parser.add_argument('--output-dir', type=Path, default=Path('results/ablations'))
    parser.add_argument('--total-slots', type=int, default=6144)
    parser.add_argument('--steps', type=int, default=500)
    parser.add_argument('--device', default='auto', choices=('auto', 'cpu', 'mps', 'cuda'))
    args = parser.parse_args()
    from statecompiler.models.d1_api import D1Reader
    from statecompiler.models.differentiable import DecisionLogits
    from statecompiler.models.inject import global_layers
    from statecompiler.compile.train import train_memory
    from statecompiler.eval.memory import evaluate_memory
    from statecompiler.eval.report import merge_predictions, write_report
    histories, payload = load_inputs(args.histories, args.training)
    histories = [history for history in histories if history.dataset == 'locomo10']
    if not histories:
        raise ValueError('No LoCoMo histories are present')
    cached = json.loads(args.choices.read_text())
    if cached['split'] != 'evaluation' or cached['status'] != 'complete':
        raise ValueError('A complete evaluation Choice cache is required')
    choices = {row['history_id']: row['eval_questions'] for row in cached['histories']}
    reader = D1Reader.load(device=args.device, revision=payload['teacher_revision'])
    check_teacher(payload, reader)
    plan = ablation_plan(sorted(global_layers(DecisionLogits(reader).backbone)), args.total_slots)
    write_json(args.output_dir / 'plan.json', plan)
    files = []
    for history in histories:
        for case in plan:
            directory = args.output_dir / 'runs' / fingerprint(history.history_id)[:16] / case['name']
            memory, _ = train_memory(reader, history, records_for(payload, history.history_id), directory / 'compile',
                TrainConfig(slots=case['slots'], steps=args.steps, init=case['init'], tau=case['tau'], layers=tuple(case['layers'])))
            del memory
            gc.collect()
            evaluate_memory(reader, history, choices[history.history_id], directory / 'compile/memory.safetensors',
                            directory / 'eval', method='A_' + case['name'])
            files.append(directory / 'eval/predictions.parquet')
    rows, _ = merge_predictions(files)
    summary, _ = write_report(rows, args.output_dir / 'summary')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    overall = [row for row in summary if row['question_type'] == 'all']
    fig, ax = plt.subplots(figsize=(13, 5))
    x = list(range(len(overall)))
    values = [row['accuracy'] for row in overall]
    low = [max(0, row['accuracy'] - row['ci95']['accuracy'][0]) for row in overall]
    high = [max(0, row['ci95']['accuracy'][1] - row['accuracy']) for row in overall]
    ax.bar(x, values, yerr=[low, high], capsize=3)
    ax.set_xticks(x, [row['method'].removeprefix('A_') for row in overall], rotation=45, ha='right')
    ax.set(ylabel='LoCoMo Choice accuracy', ylim=(0, 1), title=f'Fixed {args.total_slots} layer-slots')
    fig.tight_layout()
    fig.savefig(args.output_dir / 'ablation_accuracy.png', dpi=160)
    plt.close(fig)
    with (Path(__file__).resolve().parents[1] / 'RESULTS.md').open('a') as stream:
        stream.write(f'\nMeasured ablations from `{ " ".join(sys.argv) }`\n\n')
        for row in overall:
            stream.write(f"- {row['method']}: accuracy {row['accuracy']:.6f}, 95% CI {row['ci95']['accuracy']}.\n")


if __name__ == '__main__':
    main()
