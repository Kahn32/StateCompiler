import importlib.util
import unittest
from pathlib import Path

from statecompiler.measure.power import integrate, parse_samples


def load_script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location("test_" + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FinalToolsTests(unittest.TestCase):
    def test_power_integration_uses_elapsed_time_and_avoids_double_counting(self):
        fixture = """*** Sampled system activity (100ms elapsed) ***
CPU Power: 1000 mW
GPU Power: 500 mW
Combined Power (CPU + GPU + ANE): 1500 mW
*** Sampled system activity (200ms elapsed) ***
CPU Power: 2 W
GPU Power: 1 W
"""
        samples = parse_samples(fixture)
        self.assertAlmostEqual(integrate(samples, 0, 0.3), 0.75)
        self.assertAlmostEqual(integrate(samples, 0.05, 0.2), 0.375)

    def test_incomplete_or_unsupported_power_samples_are_rejected(self):
        with self.assertRaises(ValueError):
            parse_samples("*** (100ms elapsed) ***\nCPU Power: 1 W\n")
        with self.assertRaises(ValueError):
            integrate([{"start": 0.0, "end": 0.1, "watts": 1.0}], 0, 0.2)

    def test_cross_reader_string_judging_is_explicit(self):
        score = load_script("cross_reader").answer_scores("Brampton!", "brampton")
        self.assertTrue(score["exact_match"])
        self.assertEqual(score["fuzzy_score"], 1.0)
        self.assertFalse(
            load_script("cross_reader").answer_scores("Ottawa", "Brampton")[
                "exact_match"
            ]
        )

    def test_report_escapes_tex_special_characters(self):
        self.assertEqual(load_script("build_report").tex("A_B & 50%"), r"A\_B \& 50\%")
