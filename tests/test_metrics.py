import unittest
from statecompiler.eval.metrics import metrics, bootstrap_ci, summarize


class MetricsTests(unittest.TestCase):
    def test_hand_computed_metrics(self):
        result = metrics([[0.8, 0.2], [0.6, 0.4]], [0, 1])
        self.assertAlmostEqual(result['accuracy'], 0.5)
        self.assertAlmostEqual(result['ece'], 0.4)
        self.assertAlmostEqual(result['brier'], 0.4)

    def test_perfect_and_uniform_predictions(self):
        self.assertEqual(metrics([[1., 0.], [0., 1.]], [0, 1]), {'accuracy': 1., 'ece': 0., 'brier': 0.})
        result = metrics([[0.25] * 4], [3])
        self.assertEqual(result['brier'], 0.75)
        self.assertEqual(result['accuracy'], 0.)

    def test_bootstrap_resamples_entire_histories(self):
        # Each history has one correct and one wrong answer. Every cluster
        # resample therefore has accuracy exactly one half.
        result = bootstrap_ci([[1., 0.]] * 4, [0, 1, 0, 1], ['h1', 'h1', 'h2', 'h2'], repeats=100)
        self.assertEqual(result['accuracy'], [0.5, 0.5])

    def test_bad_probabilities_and_gold_rejected(self):
        for probabilities, gold in [([], []), ([[0.4, 0.4]], [0]), ([[float('nan'), 0.]], [0]), ([[1., 0.]], [2])]:
            with self.assertRaises(ValueError):
                metrics(probabilities, gold)

    def test_per_type_breakdown(self):
        row = {'dataset': 'd', 'method': 'B1', 'history_id': 'h', 'status': 'ok',
               'question_type': 'temporal', 'probabilities': [0., 1.], 'gold_index': 1}
        result = summarize([row], repeats=10)
        self.assertEqual({r['question_type'] for r in result}, {'all', 'temporal'})
        self.assertTrue(all(r['accuracy'] == 1 for r in result))
