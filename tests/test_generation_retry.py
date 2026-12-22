import json
import tempfile
import unittest
from pathlib import Path

from statecompiler.compile.questions import generate_self_study

GOOD = {"questions": [{"question": "Where did Ana move?", "options": {"A": "Lisbon", "B": "Porto", "C": "Faro", "D": "Braga"},
                       "intended_answer": "A"}]}


class FlakyGenerator:
    """Returns a broken reply for the first call of each task, then a valid one.
    Prompts containing NEVER always fail."""

    identity = {"model": "fake"}

    def __init__(self):
        self.calls = {}

    def complete(self, prompts, *, seed=42, max_tokens=4096, temperature=0.0):
        out = []
        for prompt in prompts:
            self.calls[prompt] = self.calls.get(prompt, 0) + 1
            if "NEVER" in prompt:
                out.append(ValueError("Generator response was incomplete: length"))
            elif self.calls[prompt] == 1:
                out.append({"questions": "not a list"})
            else:
                out.append(GOOD)
        return out


def task(text):
    return {"history_id": "h", "sessions": [{"id": text, "date": "", "text": text}], "count": 1, "kind": "single_session"}


class GenerationRetryTest(unittest.TestCase):
    def test_bad_reply_is_retried_and_persistent_failure_is_counted(self):
        with tempfile.TemporaryDirectory() as tmp:
            records, counts = generate_self_study([task("ok"), task("NEVER")], FlakyGenerator(), Path(tmp))
            self.assertEqual(len(records), 1)
            self.assertEqual(counts["failed_tasks"], 1)
            self.assertEqual(counts["tasks"], 2)
            failed = [json.loads(p.read_text()) for p in Path(tmp).glob("*.json")]
            self.assertEqual(sum(bool(f.get("failed")) for f in failed), 1)
            # A rerun reads the cache and makes no new requests.
            again = FlakyGenerator()
            records2, counts2 = generate_self_study([task("ok"), task("NEVER")], again, Path(tmp))
            self.assertEqual(again.calls, {})
            self.assertEqual(records2, records)
            self.assertEqual(counts2["failed_tasks"], 1)


if __name__ == "__main__":
    unittest.main()
