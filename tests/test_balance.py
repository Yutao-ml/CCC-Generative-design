"""Independent regression tests for load signs, energy and cohort decisions."""
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_balance as cb


def record(mode):
    # A 1.2 mN axial resultant and a shortening of 0.006 um.
    pair = mode == "balanced"
    return dict(cb.GEO, record_id="demo", condition=mode, pressure_Pa=1e6,
                u0_um=0.002 if pair else 0, uL_um=-0.004 if pair else -0.006,
                Rx_N=0 if pair else 0.0012, Ry_N=0, Rz_N=0, Mx_Nm=0,
                My_Nm=0 if pair else 1.2e-8, Mz_Nm=0 if pair else -3.6e-8,
                peak_ratio=0.2, U_J=3.6e-12)


class BalanceTest(unittest.TestCase):
    def test_single_and_double_loading(self):
        for mode in ("balanced", "fixed"):
            a = cb.mechanics(record(mode))
            self.assertAlmostEqual(a["apparent_GPa"], 10.0)
            self.assertLess(a["work_residual"], 1e-12)
        b = record("balanced")
        b.update(u0_um=0.045, uL_um=0.039)
        self.assertAlmostEqual(cb.mechanics(b)["apparent_GPa"], 10.0)
        c = record("legacy")
        c["u0_um"] = -0.009
        self.assertLess(cb.mechanics(c)["shortening_um"], 0)
        self.assertIsNone(cb.mechanics(c)["apparent_GPa"])

    def test_corrupt_solver_output(self):
        for mode, k, v in [("fixed", "u0_um", 0.001), ("fixed", "Mz_Nm", 0),
                           ("fixed", "My_Nm", -1.2e-8), ("balanced", "Rx_N", 0.0012),
                           ("balanced", "AL_um2", 3600), ("balanced", "U_J", 1.8e-12),
                           ("balanced", "peak_ratio", float("nan")),
                           ("balanced", "u0_um", -0.015), ("legacy", "Rx_N", 0)]:
            with self.subTest(mode=mode, field=k):
                with self.assertRaises(ValueError):
                    cb.mechanics({**record(mode), k: v})

    def test_independent_counts_and_reciprocity(self):
        residuals, screen, summary = cb.evaluate()
        self.assertEqual(len(residuals), 382)
        self.assertEqual(len(screen), 302)
        self.assertEqual(summary["historical_extensions"], 35)
        solved = cb.read("balance/solver_rows.csv")
        by_mode = {mode: {r["record_id"]:r for r in solved if r["condition"] == mode}
                   for mode in cb.MODES}
        for mode, count in zip(cb.MODES, (40, 40, 302)):
            self.assertEqual(len(by_mode[mode]), count)
        balanced = by_mode["balanced"]
        d = {k:float(r["u0_um"]) - float(r["uL_um"]) for k, r in balanced.items()}
        passed = {k for k in d if d[k] <= d[cb.CM]} - {cb.CM, cb.ET}
        self.assertTrue(all(x > 0 for x in d.values()))
        self.assertEqual(len(passed), summary["opposed_passes"])
        self.assertEqual(summary["fixed_passes"], 206)
        self.assertEqual(summary["paired_counts"], dict(both=176, fixed_only=30, opposed_only=1, neither=93))
        self.assertEqual(summary["opposed_passes"], 177)
        ratios = summary["fixed_over_opposed"]
        self.assertGreaterEqual(ratios["minimum"], 1)
        self.assertEqual(ratios["largest_case"], "SYS_009")
        self.assertEqual(len(ratios["at_least_2"]), 20)
        self.assertEqual(len(ratios["at_least_10"]), 9)
        for row in summary["threshold_sensitivity"]:
            self.assertEqual(row["different"], row["fixed"]+row["opposed"]-2*row["both"])
        self.assertEqual(summary["threshold_sensitivity"][2]["different"], 31)
        for r in screen:
            k = r["record_id"]
            self.assertAlmostEqual(0.060/d[k], r["opposed_GPa"], places=8)
            if r["old_extension"]:
                self.assertIn(k, by_mode["legacy"])
                self.assertGreater(float(balanced[k]["uL_um"]), 0.)
            if r["role"] == "candidate":
                self.assertEqual(bool(r["opposed_pass"]), k in passed)
                self.assertEqual((r["joint_fixed"], r["joint_opposed"]), (0, 0))
        self.assertEqual(summary["sensitivity"][3]["ET_passes"], 18)

    def test_source_order_and_completeness(self):
        import unittest.mock as mock
        rows = cb.read("balance/solver_rows.csv")
        read = cb.read
        for bad in (rows[1:], rows + rows[:1], [dict(rows[0], section_key="bad")] + rows[1:]):
            def fake(name):
                return bad if name == "balance/solver_rows.csv" else read(name)
            with mock.patch.object(cb, "read", fake), self.assertRaises(ValueError):
                cb.evaluate()


if __name__ == "__main__":
    unittest.main()
