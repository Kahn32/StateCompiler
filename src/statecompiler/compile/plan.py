"""Deterministic training splits, initialization positions, and experiment plans."""

from dataclasses import dataclass
import math
import random
from statecompiler.data.choices import normalized
from statecompiler.models.d1_api import ChoiceQuestion, distribution


INITS = ('tokens', 'random', 'captured_strided', 'captured_chunks')


@dataclass(frozen=True)
class TrainConfig:
    slots: int = 1024
    steps: int = 500
    batch_size: int = 16
    learning_rate: float = 0.01
    tau: float = 1.0
    seed: int = 42
    init: str = 'tokens'
    layers: tuple[int, ...] | None = None
    validation_every: int = 10
    patience: int = 10

    def validate(self):
        if self.steps < 0 or min(self.slots, self.batch_size, self.validation_every, self.patience) < 1:
            raise ValueError('Slot count, steps, batch size, and validation controls must be positive')
        if self.init not in INITS:
            raise ValueError(f'Initialization must be one of {INITS}')
        if not math.isfinite(self.tau) or self.tau <= 0 or not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError('Temperature and learning rate must be finite and positive')
        if self.layers is not None and (not self.layers or len(set(self.layers)) != len(self.layers)):
            raise ValueError('Selected layers must be a nonempty set')


def validate_study(records, history):
    if not records:
        raise ValueError('No self-study labels are available for this history')
    forbidden = {normalized(q.question) for q in history.eval_questions}
    known_sessions = {session.id for session in history.sessions}
    ids = []
    for record in records:
        if record.get('split') != 'self_study' or record.get('kept') is not True or record['history_id'] != history.history_id:
            raise ValueError('Training requires kept self-study records for this history')
        if normalized(record['question']) in forbidden:
            raise ValueError('An evaluation question reached the training pool')
        if not record['source_session_ids'] or not set(record['source_session_ids']) <= known_sessions:
            raise ValueError('Training question has invalid source session IDs')
        ChoiceQuestion(record['question'], record['options']).as_d1()
        labels = list(record['options'])
        if len(labels) != 4 or set(record['teacher_raw']) != set(labels):
            raise ValueError('Teacher distribution must cover the four Choice options')
        distribution([record['teacher_raw'][label] for label in labels], labels)
        if max(record['teacher_raw'], key=record['teacher_raw'].__getitem__) != record['intended_answer']:
            raise ValueError('A kept question disagrees with its raw teacher argmax')
        ids.append(record['id'])
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate self-study IDs')


def split_records(records, seed=42, fraction=0.1):
    if len(records) < 2 or not 0 < fraction < 1:
        raise ValueError('Training and validation require at least two synthetic questions')
    ordered = sorted(records, key=lambda record: record['id'])
    random.Random(seed).shuffle(ordered)
    count = min(len(ordered) - 1, max(1, math.ceil(len(ordered) * fraction)))
    return ordered[count:], ordered[:count]


def chunk_positions(length, slots, seed=42, chunk_size=64):
    if min(length, slots, chunk_size) < 1:
        raise ValueError('Source length, slots and chunk size must be positive')
    if slots > length:
        raise ValueError('Token initialization needs at least as many history tokens as slots; use random init for short histories')
    rng = random.Random(seed)
    count = math.ceil(slots / chunk_size)
    positions = []
    for part in range(count):
        low = part * length // count
        high = (part + 1) * length // count
        width = min(chunk_size, slots - len(positions))
        # Since slots <= length, equal strata can supply the required chunk.
        if high - low < width:
            width = high - low
        start = rng.randint(low, high - width)
        positions.extend(range(start, start + width))
    if len(positions) < slots:
        used = set(positions)
        unused = [index for index in range(length) if index not in used]
        positions.extend(rng.sample(unused, slots - len(positions)))
    return sorted(positions)


def ablation_plan(global_indices, total_slots=6144):
    indices = list(global_indices)
    groups = {f'layer_{index}': [index] for index in indices}
    groups.update(first_three=indices[:3], last_three=indices[-3:], all_layers=indices)
    if len(indices) != 6 or total_slots < 6 or total_slots % 6:
        raise ValueError('Ablations require six global layers and a total budget divisible by six')
    cases = [{'name': name, 'layers': layers, 'slots': total_slots // len(layers), 'init': 'tokens', 'tau': 1.0}
             for name, layers in groups.items()]
    cases.append({'name': 'all_random', 'layers': indices, 'slots': total_slots // 6, 'init': 'random', 'tau': 1.0})
    for tau in (0.5, 2.0):
        cases.append({'name': f'all_tau_{tau}', 'layers': indices, 'slots': total_slots // 6, 'init': 'tokens', 'tau': tau})
    return cases


def day_partition(sessions, days=4):
    if len(sessions) < days:
        raise ValueError('Living memory needs at least one chronological session per day')
    return [sessions[day * len(sessions) // days:(day + 1) * len(sessions) // days] for day in range(days)]


def arrival_day(record, session_days):
    return max(session_days[sid] for sid in record['source_session_ids'])


def replay_pool(new_records, old_records, seed=42, fraction=0.2):
    if not 0 <= fraction < 1:
        raise ValueError('Replay fraction must be in [0, 1)')
    count = min(len(old_records), math.ceil(len(new_records) * fraction / (1 - fraction)))
    selected = random.Random(seed).sample(sorted(old_records, key=lambda r: r['id']), count)
    return list(new_records) + selected


def strided_positions(length, slots):
    """Evenly spaced source positions, always including the last token."""
    if not 1 <= slots <= length:
        raise ValueError('Strided selection needs 1 <= slots <= source length')
    if slots == 1:
        return [length - 1]
    return sorted({round(i * (length - 1) / (slots - 1)) for i in range(slots)})
