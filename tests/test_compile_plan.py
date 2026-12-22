from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

from statecompiler.compile.plan import TrainConfig, chunk_positions, split_records, validate_study, ablation_plan, day_partition, replay_pool
from statecompiler.compile.living import living_pools
from statecompiler.data.schema import EvalQuestion, History, Session
from statecompiler.eval.report import write_report


def record(index, session='s1'):
    return {'id': f'q{index}', 'history_id': 'h', 'split': 'self_study', 'kept': True,
            'question': f'Synthetic question {index}?', 'source_session_ids': [session],
            'options': {'A': 'one', 'B': 'two', 'C': 'three', 'D': 'four'}, 'intended_answer': 'A',
            'teacher_raw': {'A': .7, 'B': .1, 'C': .1, 'D': .1}}


class CompilePlanTests(unittest.TestCase):
    def test_synthetic_split_is_stable_disjoint_and_nonempty(self):
        records = [record(i) for i in range(20)]
        train, val = split_records(records)
        again = split_records(list(reversed(records)))
        self.assertEqual((train, val), again)
        self.assertEqual(len(val), 2)
        self.assertFalse({r['id'] for r in train} & {r['id'] for r in val})

    def test_eval_labels_and_unfiltered_teacher_records_are_rejected(self):
        history = History('h', 'test', [Session('s1', 'date', 'text')], [EvalQuestion('eval', 'Evaluation question?', 'gold', 'type')])
        validate_study([record(1)], history)
        for changed in ({'split': 'evaluation'}, {'question': 'evaluation question!'}, {'kept': False},
                        {'source_session_ids': ['unknown']}, {'teacher_raw': {'A': .1, 'B': .7, 'C': .1, 'D': .1}}):
            with self.assertRaises(ValueError):
                validate_study([{**record(1), **changed}], history)

    def test_sampled_positions_are_unique_and_cover_the_history(self):
        selected = chunk_positions(10000, 1024)
        self.assertEqual(len(selected), 1024)
        self.assertEqual(len(set(selected)), 1024)
        self.assertLess(min(selected), 625)
        self.assertGreater(max(selected), 9375)
        self.assertEqual(chunk_positions(65, 65), list(range(65)))
        with self.assertRaises(ValueError):
            chunk_positions(10, 11)

    def test_ablation_capacity_is_fixed_for_every_case(self):
        plan = ablation_plan([2, 6, 10, 14, 18, 22], 6144)
        self.assertEqual(len(plan), 12)
        self.assertTrue(all(case['slots'] * len(case['layers']) == 6144 for case in plan))
        self.assertEqual(next(case['slots'] for case in plan if case['name'] == 'layer_2'), 6144)
        self.assertEqual(next(case['slots'] for case in plan if case['name'] == 'all_layers'), 1024)

    def test_living_probes_never_enter_update_or_replay_pools(self):
        sessions = [Session(f's{i}', f'day{i}', 'text') for i in range(1, 9)]
        history = History('h', 'test', sessions, [])
        records = [record(i, f's{1 + i // 4}') for i in range(32)]
        days, mapping, train, val = living_pools(history, records)
        self.assertEqual([len(day) for day in days], [2, 2, 2, 2])
        self.assertFalse({r['id'] for r in train} & {r['id'] for r in val})
        old = [r for r in train if mapping[r['source_session_ids'][0]] == 1]
        new = [r for r in train if mapping[r['source_session_ids'][0]] == 2]
        replay = replay_pool(new, old)
        self.assertTrue(set(r['id'] for r in replay) <= set(r['id'] for r in train))
        self.assertTrue(any(mapping[r['source_session_ids'][0]] == 1 for r in val))

    def test_replay_fraction_counts_new_and_old_examples(self):
        new = [record(i) for i in range(8)]
        old = [record(i) for i in range(20, 40)]
        pool = replay_pool(new, old)
        self.assertEqual(len(pool), 10)
        self.assertEqual(sum(r in old for r in pool), 2)

    def test_report_declines_rankings_for_mismatched_cohorts(self):
        rows = []
        for method, question in [('B1_full', 'q1'), ('Z_p256', 'q2')]:
            rows.append({'dataset': 'fixture', 'method': method, 'history_id': 'h', 'question_id': question,
                         'question_type': 'type', 'status': 'ok', 'probabilities': [.8, .2], 'gold_index': 0,
                         'estimated_global_kv_bytes': 1024, 'retrieval_index_bytes': 0, 'decision_seconds': 1,
                         'metadata_json': json.dumps({'reader_element_bytes': 2, 'reader_device': 'test_double'})})
        with tempfile.TemporaryDirectory() as directory:
            summary, findings = write_report(rows, Path(directory), repeats=10)
            self.assertEqual(len(summary), 4)
            self.assertIn('different question', findings[0])
            self.assertEqual(json.loads((Path(directory) / 'main_results.json').read_text())['findings_status'],
                             'fewer_than_five_supported_findings')

    def test_config_rejects_invalid_temperature(self):
        with self.assertRaises(ValueError):
            replace(TrainConfig(), tau=0).validate()
