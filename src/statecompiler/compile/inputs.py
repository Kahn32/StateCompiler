"""Load experiment inputs without allowing evaluation records into training."""
import json
from pathlib import Path
from statecompiler.data.schema import load_histories


def load_inputs(history_path: Path, training_path: Path):
    histories = load_histories(history_path)
    payload = json.loads(training_path.read_text())
    if payload.get('schema_version') != 1 or payload.get('split') != 'self_study' or payload.get('status') != 'complete':
        raise ValueError('A complete Step 7 self-study training cache is required')
    return histories, payload


def records_for(payload, history_id):
    return [record for record in payload['records'] if record['history_id'] == history_id]


def check_teacher(payload, reader):
    if payload['teacher_revision'] != reader.model._revision():
        raise ValueError('Teacher and reader revisions differ; load the teacher revision explicitly')
