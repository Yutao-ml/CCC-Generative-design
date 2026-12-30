"""Independent checks on shortening, threshold decisions and exclusions."""
import csv
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import relative_screen as rs


class RelativeScreenTests(unittest.TestCase):
    def test_signed_difference_and_invariance(self):
        face = dict(record_id="example", support_id="test", pressure_Pa=1e6,
                    length_um=60, loaded_ux_um=-0.75, opposite_ux_um=-0.5)
        a = rs.face_values(face, "test")
        self.assertAlmostEqual(a["eq19_GPa"], 0.24)
        self.assertEqual(a["sign_status"], "shortening")
        shifted = dict(face, loaded_ux_um=7.25, opposite_ux_um=7.5)
        self.assertEqual(a, rs.face_values(shifted, "test"))
        reversed_case = rs.face_values(dict(face, opposite_ux_um=-1), "test")
        self.assertEqual(a["eq19_GPa"], reversed_case["eq19_GPa"])
        self.assertEqual(reversed_case["sign_status"], "extension")
        self.assertIsNone(rs.face_values(dict(face, opposite_ux_um=-0.75), "test")["eq19_GPa"])
        for invalid in (dict(pressure_Pa=1), dict(length_um=60e-6), dict(support_id="other"),
                        dict(loaded_ux_um=float("nan"))):
            with self.assertRaises(ValueError):
                rs.face_values(dict(face, **invalid), "test")
        with self.assertRaises(ValueError):
            rs.face_values(dict(face, support_id="fixed_x0"), "fixed_x0")

    def test_all_faces_and_archived_outputs(self):
        with (ROOT / "data/relative/face_screen.csv").open(encoding="utf-8") as fp:
            saved = list(csv.DictReader(fp))
        rows, s = rs.compute()
        self.assertEqual(len(rows), 302)
        for actual, expected in zip(rows, saved, strict=True):
            self.assertEqual(set(actual), set(expected))
            for key, val in actual.items():
                if isinstance(val, float):
                    self.assertAlmostEqual(val, float(expected[key]), places=10)
                else:
                    self.assertEqual("" if val is None else str(val), expected[key])
        self.assertEqual(s, json.loads((ROOT / "data/relative/summary.json").read_text("utf8")))
        by_id = {r["record_id"]: r for r in rows}
        for kind, (name, _) in rs.CASES.items():
            with (ROOT / "data/validation" / name).open(encoding="utf-8-sig") as fp:
                raw = list(csv.DictReader(fp))
            magnitudes = {}
            for obs in raw:
                key = obs["record_id"]
                length_change = float(obs["loaded_ux_um"]) - float(obs["opposite_ux_um"])
                magnitudes[key] = 0.001 / abs(length_change / 60.0)
                self.assertAlmostEqual(by_id[key][kind + "_eq19_GPa"], magnitudes[key])
                self.assertEqual(by_id[key][kind + "_sign_screen"] == "review", length_change >= 0)
            for key, modulus in magnitudes.items():
                self.assertEqual(modulus >= magnitudes[rs.CM], by_id[key][kind + "_eq19_pass"])
        self.assertAlmostEqual(s["original"]["CM_GPa"], 31.7694781351)
        self.assertAlmostEqual(s["fixed"]["CM_GPa"], 16.2197636410)
        self.assertEqual(s["original"]["eq19_passes"], 151)
        self.assertEqual(s["original"]["sign_bounds"], [149, 184])
        self.assertEqual(s["original"]["extended_bounds"], [148, 184])
        self.assertEqual(s["fixed"]["sign_bounds"], [206, 206])
        self.assertEqual(s["historical"]["passes"], 63)
        self.assertEqual({r["record_id"] for r in rows if r["original_sign_status"] == "extension"
                          and r["original_eq19_pass"]}, {"SRS_086", "SYS_074"})
        self.assertEqual(s["original"]["above_phase_young"], ["SRS_015"])

    def test_joint_logic(self):
        rows, summary = rs.compute()
        cases = [r for r in rows if r["role"] == "candidate"]
        self.assertEqual(len(cases), 300)
        self.assertTrue(all(r["ratio_range_integral"] > 1 for r in cases))
        self.assertTrue(all(r["original_joint_sign_screen"] == "fail" for r in cases))
        self.assertEqual(next(r for r in rows if r["record_id"] == rs.ET)
                         ["original_joint_sign_screen"], "pass")
        for case in summary["sensitivity"]:
            if case["omitted"] == "range_integral":
                self.assertEqual(case["ET_pass"], 18)
                self.assertEqual(case["joint_original_sign_bounds"], [9, 11])
                self.assertEqual(case["joint_fixed_sign_bounds"], [16, 16])
            else:
                self.assertEqual(case["ET_pass"], 0)
                self.assertEqual(case["joint_original_sign_bounds"], [0, 0])


if __name__ == "__main__":
    unittest.main()
