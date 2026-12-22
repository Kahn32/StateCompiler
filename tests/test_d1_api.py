"""Exercise ordering, raw readouts, batching, and cleanup without model weights."""

from types import SimpleNamespace
import unittest

from statecompiler.models.d1_api import ChoiceQuestion, D1Reader


class FakeCalibration:
    def temperature(self, question):
        return 2.0


class FakeEngine:
    attention = "set"
    calibration = FakeCalibration()

    def __init__(self):
        self.calls = 0
        self.fail = False
        self.corrupt = False
        self.drop = False

    def ask(self, payload):
        return SimpleNamespace(criteria=payload["criteria"], instructions=payload["instructions"])

    def _readouts(self, qs, logz, tempered):
        # Normalized powers represent temperature scaling without torch.
        return [[0.8, 0.2] if flag else [16 / 17, 1 / 17] for flag in tempered]

    def _slot_logits(self, seqs, batch, slots, pointer):
        self.calls += 1
        if self.fail:
            raise RuntimeError("forward failed")
        return None

    def run(self, requests):
        _, qs, _ = requests[0]
        output = [None] * len(qs)
        # Reverse processing order, as a length-based batcher can do.
        for i in reversed(range(len(qs))):
            seq = (0, i, [5, 6, 7], 1, [-1, 1, 1], [[2]], {})
            logz = self._slot_logits([seq], [0], [(0, (0, i), qs[i], 2)], None)
            output[i] = self._readouts([qs[i]], logz, [True])[0]
        if self.corrupt:
            output[0] = [float("nan"), 0.0]
        return [(output[:-1] if self.drop else output, 3 * len(qs))]


class D1ReaderTests(unittest.TestCase):
    def setUp(self):
        self.engine = FakeEngine()
        self.reader = D1Reader(SimpleNamespace(engine=self.engine))
        self.questions = [ChoiceQuestion("City?", {"city": "Brampton", "other": "Ottawa"}),
                          ChoiceQuestion("Colour?", {"blue": "Blue", "red": "Red"})]

    def test_capture_raw_and_calibrated_with_reordered_batches(self):
        answers = self.reader.answer_choice("History", self.questions)
        self.assertEqual(self.engine.calls, 2)
        self.assertEqual([answer.choice for answer in answers], ["city", "blue"])
        self.assertAlmostEqual(answers[0].pre_temperature["city"], 16 / 17)
        self.assertEqual(answers[0].post_temperature["city"], 0.8)
        self.assertEqual(answers[0].temperature, 2.0)
        self.assertEqual(self.reader.last_trace["input_tokens"], 6)
        self.assertEqual(self.reader.last_trace["batches"][0]["slots"][0]["question"], [0, 1])
        self.assertNotIn("_readouts", vars(self.engine))
        self.assertNotIn("_slot_logits", vars(self.engine))

    def test_hooks_restore_and_reader_can_retry_after_forward_failure(self):
        self.engine.fail = True
        with self.assertRaisesRegex(RuntimeError, "forward failed"):
            self.reader.answer_choice("History", self.questions)
        self.assertNotIn("_readouts", vars(self.engine))
        self.assertNotIn("_slot_logits", vars(self.engine))
        self.engine.fail = False
        self.assertEqual(len(self.reader.answer_choice("History", self.questions)), 2)

    def test_invalid_inputs_fail_before_forward(self):
        for question in [ChoiceQuestion("", {"A": "one", "B": "two"}),
                         ChoiceQuestion("Question", {"A": "one"}),
                         ChoiceQuestion("Question", {"A": "one", "B": ""})]:
            with self.assertRaises(ValueError):
                self.reader.answer_choice("History", [question])
        with self.assertRaises(TypeError):
            self.reader.answer_choice(None, self.questions)
        self.assertEqual(self.engine.calls, 0)

    def test_empty_batch_clears_trace(self):
        self.reader.answer_choice("History", self.questions)
        self.assertEqual(self.reader.answer_choice("History", []), [])
        self.assertEqual(self.reader.last_trace, {"batches": [], "input_tokens": 0})

    def test_corrupt_final_readout_rejected(self):
        self.engine.corrupt = True
        with self.assertRaisesRegex(RuntimeError, "invalid option"):
            self.reader.answer_choice("History", self.questions)

    def test_missing_final_question_rejected(self):
        self.engine.drop = True
        with self.assertRaisesRegex(RuntimeError, "answer count"):
            self.reader.answer_choice("History", self.questions)

    def test_missing_calibration_gives_identity_readout(self):
        self.engine.calibration = None
        self.engine._readouts = lambda qs, logz, tempered: [[0.5, 0.5] for q in qs]
        answers = self.reader.answer_choice("History", self.questions)
        self.assertEqual(answers[0].temperature, 1.0)
        self.assertEqual(answers[0].pre_temperature, answers[0].post_temperature)
        self.assertIn("_readouts", vars(self.engine))


if __name__ == "__main__":
    unittest.main()
