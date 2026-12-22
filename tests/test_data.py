"""Benchmark format, sampling, and evaluation-label isolation regressions."""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from statecompiler.data.choices import distractor_prompt, make_choice, validate_distractors
from statecompiler.data.loaders import load_locomo, load_longmemeval, stratified_subset
from statecompiler.data.schema import EvalQuestion, History, Session, load_histories, save_histories


class DataTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def input_file(self, records):
        path = self.root / 'input.json'
        path.write_text(json.dumps(records))
        return path

    def test_longmem_skips_abstention_and_excludes_evidence_annotations(self):
        record = {'question_id': 'q1', 'question_type': 'knowledge-update', 'question': 'Latest city?',
                  'answer': 'Ottawa', 'question_date': '2023/03/01', 'haystack_session_ids': ['s1'],
                  'haystack_dates': ['2023/01/01'], 'answer_session_ids': ['s1'],
                  'haystack_sessions': [[{'role': 'user', 'content': 'Moved to Ottawa.', 'has_answer': True}]]}
        histories = load_longmemeval(self.input_file([record, {**record, 'question_id': 'q2_abs'}]))
        self.assertEqual(len(histories), 1)
        self.assertEqual(histories[0].eval_questions[0].evidence_session_ids, ['s1'])
        self.assertEqual(histories[0].sessions[0].text, 'user: Moved to Ottawa.')
        self.assertNotIn('has_answer', histories[0].state_text())
        with self.assertRaisesRegex(ValueError, 'Misaligned'):
            load_longmemeval(self.input_file([{**record, 'haystack_dates': []}]))

    def test_locomo_numeric_session_order_and_mistyped_evidence(self):
        record = {'sample_id': 'conv-1', 'conversation': {
            'session_10': [{'dia_id': 'D10:1', 'speaker': 'A', 'text': 'Later.'}],
            'session_10_date_time': 'Later date',
            'session_2': [{'dia_id': 'D2:1', 'speaker': 'B', 'text': 'Earlier.', 'blip_caption': 'A landscape.'}],
            'session_2_date_time': 'Earlier date'},
            'qa': [{'question': 'Year?', 'answer': 2022, 'category': 2, 'evidence': ['D2:1; D10:99']},
                   {'question': 'Unanswerable?', 'category': 5, 'adversarial_answer': 'A false answer'}]}
        history = load_locomo(self.input_file([record]))[0]
        self.assertEqual([s.id for s in history.sessions], ['session_2', 'session_10'])
        self.assertIn('A landscape.', history.sessions[0].text)
        question = history.eval_questions[0]
        self.assertEqual(question.gold, '2022')
        self.assertEqual(question.evidence_session_ids, ['session_2', 'session_10'])
        self.assertEqual(question.unresolved_evidence_turn_ids, ['D10:99'])
        self.assertEqual(history.metadata['skipped_adversarial'], 1)

    def test_stratification_is_order_independent_and_covers_small_strata(self):
        histories = [History(f'h{i}', 'test', [Session('s', 'date', 'text')],
                             [EvalQuestion(f'q{i}', 'Question?', 'Gold', 'rare' if i == 0 else 'common')])
                     for i in range(100)]
        selected = stratified_subset(histories, 60, 42)
        again = stratified_subset(list(reversed(histories)), 60, 42)
        self.assertEqual([h.history_id for h in selected], [h.history_id for h in again])
        self.assertEqual(len({h.history_id for h in selected}), 60)
        self.assertIn('rare', {h.eval_questions[0].type for h in selected})
        with self.assertRaises(ValueError):
            stratified_subset(histories, 101)

    def test_shared_schema_round_trip(self):
        history = History('h', 'test', [Session('s', 'date', 'message')],
                          [EvalQuestion('q', 'Question?', 'Answer', 'type', ['s'])])
        path = self.root / 'histories.json'
        save_histories(path, [history])
        self.assertEqual(load_histories(path), [history])

    def test_choice_request_has_no_history_or_evidence_and_resumes_from_cache(self):
        question = EvalQuestion('q', 'Which city?', 'Ottawa', 'type', ['SECRET_EVIDENCE'],
                                ['SECRET_TURN'], 'SECRET_DATE')
        seen = []
        def generate(text, gold, seed):
            seen.append((text, gold, seed))
            return ['Brampton', 'Toronto', 'Montreal']
        first = make_choice(question, generate=generate, cache_dir=self.root, generator_id='lfm3')
        second = make_choice(question, generate=generate, cache_dir=self.root, generator_id='lfm3')
        self.assertEqual(seen, [('Which city?', 'Ottawa', 42)])
        self.assertEqual(first, second)
        self.assertEqual(first['options'][first['correct_option']], question.gold)
        self.assertEqual(first['split'], 'evaluation')
        self.assertNotIn('SECRET', distractor_prompt(question.question, question.gold))
        changed = replace(question, gold='Vancouver')
        make_choice(changed, generate=generate, cache_dir=self.root, generator_id='lfm3')
        self.assertEqual(len(seen), 2)

    def test_numeric_distractors_preserve_sign_and_decimal_differences(self):
        self.assertEqual(validate_distractors(['-3', '0.3', '30'], '3'), ['-3', '0.3', '30'])

    def test_duplicate_gold_or_distractors_fail_without_poisoning_cache(self):
        question = EvalQuestion('q', 'Question?', 'Gold!', 'type')
        with self.assertRaisesRegex(ValueError, 'generation failed'):
            make_choice(question, generate=lambda *args: ['gold', 'Other', 'Third'],
                        cache_dir=self.root, generator_id='lfm3')
        self.assertEqual(list(self.root.iterdir()), [])


if __name__ == '__main__':
    unittest.main()
