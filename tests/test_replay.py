"""Run from the repository root with python -m unittest discover -s tests -v."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import integrity
from reproduce import FULL, QUICK, DEPENDENCIES
from verify import arrays, compare, read, FR, REF


class ReplayTests(unittest.TestCase):
    def test_original_sources_and_manifest(self):
        self.assertEqual(integrity.check_sources(), 61)
        self.assertEqual(integrity.check_release()["r03_computational_files"], 7)

    def test_changed_file_fails(self):
        with TemporaryDirectory() as d:
            p = Path(d)
            f = p / "one"
            f.write_bytes(b"old")
            (p / "SHA256SUMS").write_text(integrity.sha(f) + "  one\n")
            f.write_bytes(b"new")
            with patch.object(integrity, "ROOT", p), self.assertRaisesRegex(ValueError, "changed"):
                integrity.check_release()

    def test_false_pass_guards(self):
        for a, b in [(float("nan"), 0.0), (True, 1), ([1], [1, 2]), ({"x": 3}, {"y": 3}),
                     (440, 441), ([441.0], [441]), (1e-5, 1e-8)]:
            with self.assertRaises(ValueError):
                compare(a, b)
        compare(3e-17, 8e-17)

    def test_corrupt_minor_fails(self):
        source = read(FR / "exact_rank_certificate_1009.json")
        faulty = json.loads(json.dumps(source))
        faulty["mean"]["rows"][:2] = faulty["mean"]["rows"][:2][::-1]
        with self.assertRaisesRegex(ValueError, "rows"):
            compare(faulty, source)

    def test_modular_array_equality(self):
        with TemporaryDirectory() as d:
            f, g = Path(d) / "x.npz", Path(d) / "y.npz"
            np.savez(f, m=np.array([0, 1]))
            np.savez(g, m=np.array([0, 2]))
            with self.assertRaisesRegex(ValueError, "modular entries"):
                arrays(f, g, integer=True)

    def test_failure_control_is_not_the_reference(self):
        runs = read(REF / "ent441/numerical_results.json")["runs"]
        self.assertIsNone(runs[-1]["W_error_op"])
        self.assertIn("REJECTED", runs[-1]["status"])
        old = read(integrity.ROOT / "history/initial_unguarded_negative_control.json")
        self.assertGreater(old["runs"][-1]["W_error_op"], 1)

    def test_profiles(self):
        self.assertEqual(len(set(FULL)), 21)
        self.assertTrue(set(QUICK) < set(FULL))
        for k, v in DEPENDENCIES.items():
            self.assertLess(FULL.index(v), FULL.index(k))


if __name__ == "__main__":
    unittest.main()
