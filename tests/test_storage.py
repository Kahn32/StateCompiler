import importlib.util
from pathlib import Path
import tempfile
import unittest
from statecompiler.eval.storage import RunStore


class StorageTests(unittest.TestCase):
    def test_resume_retains_last_successful_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'checkpoint.json'
            store = RunStore(path, {'seed': 42})
            store.rows = [{'status': 'ok', 'question_id': 'first'}]
            store.save()
            store.rows.append({'status': 'ok', 'question_id': 'not_saved'})
            resumed = RunStore(path, {'seed': 42})
            self.assertEqual([r['question_id'] for r in resumed.rows], ['first'])

    @unittest.skipUnless(importlib.util.find_spec('pyarrow'), 'PyArrow required for parquet round trip')
    def test_parquet_schema_and_metadata(self):
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            store = RunStore(path / 'checkpoint.json', {'seed': 42})
            store.rows = [{'dataset': 'test', 'method': 'B1', 'history_id': 'h', 'question_id': 'q',
                           'status': 'ok', 'probabilities': [0.8, 0.2], 'raw_probabilities': [0.9, 0.1]}]
            store.export_parquet(path / 'predictions.parquet')
            result = pq.read_table(path / 'predictions.parquet')
            self.assertEqual(result.to_pylist()[0]['probabilities'], [0.8, 0.2])
            self.assertEqual(result.schema.metadata[b'schema_version'], b'1')
