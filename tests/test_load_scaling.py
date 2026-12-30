"""Matched low- and high-pressure exports and guard conditions."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import load_scaling as ls


class ScalingChecks(unittest.TestCase):
    def test_pressure_pair(self):
        result = ls.audit(ls.read("relative/fixed_loads.csv")[::-1])
        self.assertEqual(result["changed_decisions"], [])
        self.assertLess(max(result["max_relative_mismatch"].values()), 1e-9)
        for p in ("100", "1000000"):
            self.assertEqual(result[p]["candidate_passes"], 206)
            self.assertAlmostEqual(result[p]["CM_GPa"], 16.21976364)
        self.assertEqual(result["100"]["proxy_above_one"], 0)
        self.assertEqual(result["1000000"]["proxy_above_one"], 302)

    def test_unmatched_or_invalid(self):
        rows = ls.read("relative/fixed_loads.csv")
        for bad in [rows[1:], rows + [rows[0]]]:
            with self.assertRaises(ValueError):
                ls.audit(bad)
        for invalid in (dict(pressure_Pa="1000"), dict(section_key="wrong"),
                        dict(opposite_ux_um="0.01"), dict(peak_vm_over_E="nan"),
                        dict(exported_GPa="123.45")):
            with self.assertRaises(ValueError):
                ls.audit([dict(rows[0], **invalid)] + rows[1:])


if __name__ == "__main__":
    unittest.main()
