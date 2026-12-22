"""Evaluate a saved memory with the common prediction schema."""
import inspect
import json
from pathlib import Path

from statecompiler.eval.storage import RunStore, fingerprint
from statecompiler.models.d1_api import ChoiceQuestion
from statecompiler.measure.runtime import measure_call


def evaluate_memory(reader, history, choices, artifact: Path, output_dir: Path, *, method=None, batch_size=16):
    from statecompiler.compile.artifacts import load_memory
    from statecompiler.models.inject import global_kv
    if batch_size < 1:
        raise ValueError('Evaluation batch size must be positive')
    metadata = json.loads(artifact.with_suffix('.json').read_text())
    if metadata['status'] != 'complete' or metadata['history_id'] != history.history_id:
        raise ValueError('Memory artifact belongs to another history or is incomplete')
    if metadata['identity']['reader_revision'] != reader.model._revision():
        raise ValueError('Memory and evaluation reader revisions differ')
    parameter = next(reader.model.parameters())
    memory = load_memory(artifact, parameter.device, parameter.dtype)
    method = method or f'Z_p{memory.slots}'
    identity = {'method': method, 'artifact_identity': metadata['identity'], 'artifact_sha256': metadata['tensor_file_sha256'], 'best_step': metadata['best_step'],
                'choices': fingerprint(choices), 'option_orders': [list(q['options']) for q in choices], 'device': str(parameter.device), 'dtype': str(parameter.dtype),
                'batch_size': batch_size, 'version': 1}
    store = RunStore(output_dir / 'checkpoint.json', identity)
    done = {row['question_id'] for row in store.rows}
    questions = {q.id: q for q in history.eval_questions}
    # Choices may omit questions that make_eval_choices excluded (recorded there).
    if not {q['id'] for q in choices} <= set(questions):
        raise ValueError('Memory evaluation Choice IDs differ from the history')
    pending = [q for q in choices if q['id'] not in done]
    runner = inspect.getmodule(reader.engine._sequences)
    backbone = runner.language_model(reader.model)
    reader.model.eval()
    device = parameter.device.type
    with global_kv(backbone, memory=memory):
        for start in range(0, len(pending), batch_size):
            batch = pending[start:start + batch_size]
            inputs = []
            for choice in batch:
                source = questions[choice['id']]
                if choice['question'] != source.question or choice['gold'] != source.gold or choice['options'].get(choice['correct_option']) != source.gold:
                    raise ValueError('Memory evaluation Choice gold or prompt differs from the source')
                text = source.question + (f'\nQuestion date: {source.question_date}' if source.question_date else '')
                inputs.append(ChoiceQuestion(text, choice['options']))
            answers, measured = measure_call(lambda: reader.answer_choice('', inputs), device)
            forward = sum(b['forward_seconds'] for b in reader.last_trace['batches'])
            for choice, answer in zip(batch, answers):
                labels = list(choice['options'])
                store.rows.append({'dataset': history.dataset, 'method': method, 'history_id': history.history_id,
                    'question_id': choice['id'], 'question_type': choice['type'], 'status': 'ok', 'error': None,
                    'labels': labels, 'gold_index': labels.index(choice['correct_option']),
                    'probabilities': [answer.post_temperature[label] for label in labels],
                    'raw_probabilities': [answer.pre_temperature[label] for label in labels],
                    'temperature': answer.temperature, **measured, 'prefill_forward_seconds': forward,
                    'batch_question_count': len(batch), 'state_tokens': 0,
                    'estimated_global_kv_bytes': memory.memory_bytes, 'retrieval_index_bytes': 0,
                    'preparation_seconds': 0., 'metadata_json': json.dumps({
                        'artifact_tensor_bytes': metadata['artifact_tensor_bytes'], 'slots': memory.slots,
                        'layers': metadata['layers'], 'reader_device': str(parameter.device),
                        'reader_dtype': str(parameter.dtype), 'reader_revision': reader.model._revision(), 'batch_latency_shared': True,
                        'batch_id': fingerprint([q['id'] for q in batch]), 'choice_fingerprint': fingerprint(choice)})})
            store.save()
            store.export_parquet(output_dir / 'predictions.parquet')
    if len(store.rows) != len(choices):
        raise RuntimeError('Memory evaluation did not return every question')
    store.complete = True
    store.save()
    store.export_parquet(output_dir / 'predictions.parquet')
    return store
