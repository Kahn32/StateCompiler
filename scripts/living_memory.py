#!/usr/bin/env python3
"""Compare four chronological updates across scratch, warm, and replay strategies."""
import argparse
import csv
import json
from pathlib import Path
import random
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from statecompiler.compile.inputs import load_inputs, records_for, check_teacher
from statecompiler.compile.living import living_pools
from statecompiler.data.schema import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--histories', type=Path, default=Path('data/cache/histories.json'))
    parser.add_argument('--training', type=Path, default=Path('data/self_study/training_questions.json'))
    parser.add_argument('--choices', type=Path, default=Path('data/cache/eval_choices.json'))
    parser.add_argument('--output-dir', type=Path, default=Path('results/living'))
    parser.add_argument('--history-count', type=int, default=20)
    parser.add_argument('--steps', type=int, default=500)
    parser.add_argument('--slots', type=int, default=1024)
    parser.add_argument('--device', default='auto', choices=('auto', 'cpu', 'mps', 'cuda'))
    args = parser.parse_args()
    from statecompiler.models.d1_api import D1Reader
    from statecompiler.compile.living import run_living
    histories, payload = load_inputs(args.histories, args.training)
    eligible, exclusions = [], []
    for history in histories:
        if history.dataset != 'longmemeval_s':
            continue
        try:
            living_pools(history, records_for(payload, history.history_id))
            eligible.append(history)
        except ValueError as error:
            exclusions.append({'history_id': history.history_id, 'reason': str(error)})
    if not 1 <= args.history_count <= len(eligible):
        raise ValueError(f'Requested {args.history_count} histories; {len(eligible)} have valid first-day probes')
    selected = random.Random(42).sample(sorted(eligible, key=lambda h: h.history_id), args.history_count)
    write_json(args.output_dir / 'selection.json', {'selected': [h.history_id for h in selected], 'excluded': exclusions})
    choice_payload = json.loads(args.choices.read_text())
    if choice_payload['split'] != 'evaluation' or choice_payload['status'] != 'complete':
        raise ValueError('Living evaluation requires complete Choice records')
    choices = {row['history_id']: row['eval_questions'] for row in choice_payload['histories']}
    reader = D1Reader.load(device=args.device, revision=payload['teacher_revision'])
    check_teacher(payload, reader)
    output = run_living(reader, selected, payload, choices, args.output_dir, steps=args.steps, slots=args.slots)
    rows = output['rows']
    with (args.output_dir / 'living_results.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    summary = []
    for mode in ('scratch', 'warm_no_replay', 'warm_replay'):
        retention, accuracies = [], []
        for day in range(1, 5):
            group = [row for row in rows if row['mode'] == mode and row['day'] == day]
            retained = sum(row['day1_synthetic_probe_accuracy'] for row in group) / len(group)
            accuracy = sum(row['evaluation_accuracy'] for row in group) / len(group)
            retention.append(retained)
            accuracies.append(accuracy)
            ratios = [row['day1_retention_ratio'] for row in group if row['day1_retention_ratio'] is not None]
            summary.append({'mode': mode, 'day': day, 'mean_day1_synthetic_probe_accuracy': retained,
                            'mean_evaluation_accuracy': accuracy,
                            'mean_day1_retention_ratio': sum(ratios) / len(ratios) if ratios else None,
                            'histories_with_defined_retention_ratio': len(ratios),
                            'mean_update_seconds': sum(row['update_seconds'] for row in group) / len(group),
                            'mean_steps': sum(row['steps'] for row in group) / len(group)})
        label = {'scratch': 'From scratch', 'warm_no_replay': 'Warm start', 'warm_replay': 'Warm start + replay'}[mode]
        axes[0].plot(range(1, 5), retention, marker='o', label=label)
        axes[1].plot(range(1, 5), accuracies, marker='o', label=label)
    axes[0].set(xlabel='Chronological day', ylabel='Held-out day-one synthetic accuracy', ylim=(0, 1))
    axes[1].set(xlabel='Chronological day', ylabel='Evaluation Choice accuracy', ylim=(0, 1))
    for ax in axes:
        ax.set_xticks(range(1, 5))
        ax.legend()
    fig.tight_layout()
    fig.savefig(args.output_dir / 'living_retention.png', dpi=160)
    plt.close(fig)
    write_json(args.output_dir / 'living_summary.json', summary)
    with (Path(__file__).resolve().parents[1] / 'RESULTS.md').open('a') as stream:
        stream.write(f'\nLiving-memory measurements from `{ " ".join(sys.argv) }`\n\n```json\n{json.dumps(summary, indent=2)}\n```\n')


if __name__ == '__main__':
    main()
