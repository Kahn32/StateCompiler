from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from statecompiler.baselines.notes import running_notes
from statecompiler.baselines.retrieval import BM25Sessions
from statecompiler.baselines.run import tail_text, run_baselines
from statecompiler.compile.questions import session_tasks, generate_self_study, label_self_study
from statecompiler.data.schema import Session, History, EvalQuestion
from statecompiler.models.d1_api import ChoiceDistribution
from statecompiler.eval.storage import RunStore


class Tokenizer:
    def encode(self, text, **kwargs):
        return list(text.encode())
    def decode(self, ids, **kwargs):
        return bytes(ids).decode()


class StudyGenerator:
    identity = {'model': 'test_double'}
    def __init__(self):
        self.prompts = []
    def complete(self, prompts, **kwargs):
        self.prompts.extend(prompts)
        results = []
        for prompt in prompts:
            pair = 'exactly 4' in prompt
            results.append({'questions': [{'question': f'{"pair" if pair else "single"} question {i}?',
                'options': {'A': 'Correct', 'B': 'Wrong one', 'C': 'Wrong two', 'D': 'Wrong three'},
                'intended_answer': 'A'} for i in range(4 if pair else 8)]})
        return results


class BaselineStudyTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.sessions = [Session('s1', 'Day 1', 'Visited Ottawa.'), Session('s2', 'Day 2', 'Enjoys chess.')]

    def test_bm25_returns_selected_sessions_in_history_order(self):
        index = BM25Sessions(self.sessions)
        self.assertEqual([s.id for s in index.retrieve('chess', 1)], ['s2'])
        self.assertEqual([s.id for s in index.retrieve('chess Ottawa', 2)], ['s1', 's2'])
        self.assertEqual(tail_text('abcdefgh', Tokenizer(), budget=3), 'fgh')

    def test_notes_cap_cache_and_no_eval_input(self):
        class Generator:
            identity = {'model': 'notes_double'}
            calls = []
            def complete(self, prompts, **kwargs):
                self.calls.extend(prompts)
                return [{'notes': 'abcdefghij'}]
        generator = Generator()
        notes = running_notes(self.sessions, Tokenizer(), generator, self.root, cap=4)
        self.assertEqual(notes, 'abcd')
        running_notes(self.sessions, Tokenizer(), generator, self.root, cap=4)
        self.assertEqual(len(generator.calls), 2)
        self.assertTrue(all('gold_answer' not in prompt for prompt in generator.calls))

    def test_self_study_generation_is_session_only_and_excludes_eval_overlap(self):
        tasks = session_tasks('h', self.sessions)
        self.assertEqual([t['count'] for t in tasks], [8, 8, 4])
        generator = StudyGenerator()
        records, counts = generate_self_study(tasks, generator, self.root,
            forbidden_questions=['single question 0?'])
        self.assertEqual(counts['generated'], 20)
        self.assertEqual(counts['excluded_eval_overlap'], 2)
        self.assertEqual(counts['excluded_duplicate'], 7)
        self.assertEqual(len(records), 11)
        self.assertTrue(all(r['split'] == 'self_study' for r in records))
        self.assertTrue(all('eval_questions' not in prompt for prompt in generator.prompts))
        before = len(generator.prompts)
        resumed, _ = generate_self_study(tasks, generator, self.root, forbidden_questions=['single question 0?'])
        self.assertEqual(resumed, records)
        self.assertEqual(len(generator.prompts), before)

    def test_teacher_reads_only_source_and_filters_disagreement_and_resumes(self):
        generator = StudyGenerator()
        records, _ = generate_self_study(session_tasks('h', self.sessions)[:1], generator, self.root / 'tasks')
        seen = []
        class Reader:
            model = SimpleNamespace(_revision=lambda: 'commit')
            def answer_choice(self, state, questions):
                seen.append(state)
                return [ChoiceDistribution({'A': .1, 'B': .9, 'C': 0., 'D': 0.}, {'A': .1, 'B': .9, 'C': 0., 'D': 0.}, 1) for q in questions]
        kept, counts = label_self_study(records, {'h': self.sessions}, Reader(), self.root / 'teacher.json')
        self.assertEqual(counts, {'candidates': 8, 'kept': 0, 'rejected': 8})
        self.assertEqual(kept, [])
        self.assertIn('Ottawa', seen[0])
        self.assertNotIn('chess', seen[0])
        label_self_study(records, {'h': self.sessions}, Reader(), self.root / 'teacher.json')
        self.assertEqual(len(seen), 1)
        with self.assertRaises(ValueError):
            label_self_study([{**records[0], 'split': 'evaluation'}], {'h': self.sessions}, Reader(), self.root / 'bad.json')

    def test_baseline_normal_entry_point_and_resume(self):
        question = EvalQuestion('q', 'City?', 'Ottawa', 'single')
        history = History('h', 'test', self.sessions, [question])
        choice = {**asdict(question), 'options': {'A': 'Ottawa', 'B': 'Rome', 'C': 'Paris', 'D': 'Delhi'}, 'correct_option': 'A'}
        payload = {'split': 'evaluation', 'status': 'complete', 'histories': [{'history_id': 'h', 'eval_questions': [choice]}]}
        calls = []
        class Reader:
            model = SimpleNamespace(_revision=lambda: 'commit', config=SimpleNamespace(text_config=SimpleNamespace(
                layer_types=['full_attention'] * 6, num_key_value_heads=4, head_dim=128)),
                parameters=lambda: iter([SimpleNamespace(element_size=lambda: 2)]))
            engine = SimpleNamespace(tokenizer=Tokenizer(), device='cpu')
            last_trace = {'batches': [{'forward_seconds': .01}]}
            def answer_choice(self, state, questions):
                calls.append(state)
                return [ChoiceDistribution(dict(A=1., B=0., C=0., D=0.), dict(A=1., B=0., C=0., D=0.), 1.)]
        def measured(call, device):
            return call(), {'decision_seconds': .02, 'peak_accelerator_memory_bytes': None, 'peak_rss_bytes': 100,
                            'memory_measurement': 'test_double'}
        with patch.object(RunStore, 'export_parquet'):
            store = run_baselines([history], payload, Reader(), self.root, methods=('B1_full', 'B2_last32k', 'B3_k3'), measure=measured)
            self.assertEqual(len(store.rows), 3)
            self.assertTrue(store.complete)
            run_baselines([history], payload, Reader(), self.root, methods=('B1_full', 'B2_last32k', 'B3_k3'), measure=measured)
        self.assertEqual(len(calls), 3)
        self.assertTrue(all(row['probabilities'] == [1., 0., 0., 0.] for row in store.rows))
        with self.assertRaisesRegex(ValueError, 'inputs changed'):
            RunStore(self.root / 'checkpoint.json', {'different': True})
