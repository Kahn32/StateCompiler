"""Chronological updates with fixed held-out day-one synthetic probes."""

from dataclasses import asdict
import inspect
import json
from pathlib import Path

from statecompiler.compile.plan import TrainConfig, arrival_day, day_partition, replay_pool, split_records, validate_study
from statecompiler.compile.artifacts import load_memory, save_memory
from statecompiler.data.schema import History, write_json
from statecompiler.eval.storage import fingerprint


def living_pools(history, records, seed=42):
    validate_study(records, history)
    days = day_partition(history.sessions)
    session_days = {session.id: day for day, sessions in enumerate(days, 1) for session in sessions}
    train, validation = [], []
    for day in range(1, 5):
        group = [record for record in records if arrival_day(record, session_days) == day]
        if day == 1 and len(group) < 2:
            raise ValueError('Day one needs at least two kept synthetic questions for a held-out probe')
        if len(group) >= 2:
            part_train, part_validation = split_records(group, seed)
            train.extend(part_train)
            validation.extend(part_validation)
        else:
            train.extend(group)
    return days, session_days, train, validation


def probe_accuracy(reader, records, memory):
    from statecompiler.models.d1_api import ChoiceQuestion
    from statecompiler.models.inject import global_kv
    runner = inspect.getmodule(reader.engine._sequences)
    hits = 0
    with global_kv(runner.language_model(reader.model), memory=memory):
        for start in range(0, len(records), 16):
            batch = records[start:start + 16]
            answers = reader.answer_choice('', [ChoiceQuestion(r['question'], r['options']) for r in batch])
            hits += sum(answer.choice == record['intended_answer'] for record, answer in zip(batch, answers))
    return hits / len(records) if records else None


def run_living(reader, histories, payload, choices, output_dir: Path, *, steps=500, slots=1024):
    from statecompiler.compile.train import train_memory
    from statecompiler.eval.memory import evaluate_memory
    records = payload['records']
    identity = {'histories': fingerprint([asdict(h) for h in histories]), 'training': fingerprint(payload),
                'choices': fingerprint(choices), 'reader': reader.model._revision(), 'steps': steps, 'slots': slots,
                'device': str(next(reader.model.parameters()).device), 'version': 1}
    path = output_dir / 'living_results.json'
    output = {'identity': identity, 'status': 'partial', 'rows': []}
    if path.exists():
        output = json.loads(path.read_text())
        if output['identity'] != identity:
            raise ValueError('Living-memory inputs changed; use a new output directory')
    write_json(path, output)
    completed = {(r['history_id'], r['mode'], r['day']) for r in output['rows']}
    for history in histories:
        own = [record for record in records if record['history_id'] == history.history_id]
        days, session_days, train, validation = living_pools(history, own)
        day_one = [record for record in validation if arrival_day(record, session_days) == 1]
        first_sessions = {session.id for session in days[0]}
        real_day_one = {q.id for q in history.eval_questions if q.evidence_session_ids and set(q.evidence_session_ids) <= first_sessions}
        for mode in ('scratch', 'warm_no_replay', 'warm_replay'):
            previous = None
            previous_metadata = None
            for day in range(1, 5):
                sessions = [session for group in days[:day] for session in group]
                day_history = History(history.history_id, history.dataset, sessions, history.eval_questions, history.metadata)
                new = [record for record in train if arrival_day(record, session_days) == day]
                old = [record for record in train if arrival_day(record, session_days) < day]
                pool = old + new if mode == 'scratch' else new
                if mode == 'warm_replay':
                    pool = replay_pool(new, old, seed=42 + day)
                valid = [record for record in validation if arrival_day(record, session_days) <= day]
                directory = output_dir / 'runs' / fingerprint(history.history_id)[:16] / mode / f'day{day}'
                directory.mkdir(parents=True, exist_ok=True)
                if not pool and previous is not None:
                    # No new labeled facts arrived. The warm memory stays at its
                    # previous best state, with an explicit zero-step update.
                    memory = previous
                    metadata = {**previous_metadata, 'steps_completed': 0, 'best_step': 0, 'compile_seconds': 0.,
                                'compile_gpu_minutes': 0., 'compile_laptop_minutes': 0.,
                                'identity': {**previous_metadata['identity'], 'idle_day': day}}
                    save_memory(memory, directory / 'memory.safetensors', metadata)
                else:
                    memory, metadata = train_memory(reader, day_history, pool, directory,
                        TrainConfig(slots=slots, steps=steps), initial_memory=previous if mode != 'scratch' else None,
                        validation_records=valid)
                previous, previous_metadata = memory, metadata
                key = (history.history_id, mode, day)
                if key in completed:
                    continue
                evaluated = evaluate_memory(reader, history, choices[history.history_id], directory / 'memory.safetensors',
                                            directory / 'eval', method=f'L_{mode}_day{day}')
                parameter = next(reader.model.parameters())
                inference_memory = load_memory(directory / 'memory.safetensors', parameter.device, parameter.dtype)
                retention = probe_accuracy(reader, day_one, inference_memory)
                def accuracy(rows):
                    return sum(max(range(len(row['probabilities'])), key=row['probabilities'].__getitem__) == row['gold_index'] for row in rows) / len(rows) if rows else None
                old_probe = [row for row in evaluated.rows if row['question_id'] in real_day_one]
                baseline = retention if day == 1 else next(
                    row['day1_synthetic_probe_accuracy'] for row in output['rows']
                    if row['history_id'] == history.history_id and row['mode'] == mode and row['day'] == 1)
                ratio = retention / baseline if baseline and retention is not None else None
                row = {'history_id': history.history_id, 'mode': mode, 'day': day,
                       'evaluation_accuracy': accuracy(evaluated.rows), 'evaluation_questions': len(evaluated.rows),
                       'day1_synthetic_probe_accuracy': retention, 'day1_synthetic_probe_questions': len(day_one),
                       'day1_retention_ratio': ratio,
                       'day1_real_accuracy': accuracy(old_probe), 'day1_real_questions': len(old_probe),
                       'steps': metadata['steps_completed'], 'update_seconds': metadata['compile_seconds'],
                       'new_training_questions': len(new), 'replay_questions': len(pool) - len(new) if mode == 'warm_replay' else 0,
                       'device': str(parameter.device)}
                output['rows'].append(row)
                completed.add(key)
                write_json(path, output)
                print(f'{history.history_id} {mode} day {day} complete', flush=True)
    output['status'] = 'complete'
    write_json(path, output)
    return output
