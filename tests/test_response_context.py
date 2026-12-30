"""Numerical checks of the screening and fine-field reanalysis."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import response_context as context


class ResponseContextChecks(unittest.TestCase):
    def test_energy_units_and_endpoint(self):
        times = np.array([0., 10., 20., 50.])
        powers = np.array([0., 0.001, 0.002, 0.005])
        self.assertAlmostEqual(context.work(times, powers, 20), 20.0)
        self.assertAlmostEqual(context.work(times, powers, 50), 125.0)
        with self.assertRaises(ValueError):
            context.work(times, powers, 25.)

    def test_scale_invariance(self):
        rise = np.array([5., 30., 25., 27.])
        self.assertAlmostEqual(context.dispersion(rise), context.dispersion(rise * 0.7))
        with self.assertRaises(ValueError):
            context.dispersion(rise * 0.)

    def test_response_tables(self):
        context.run()
        details, tables = context.build()
        ratios = details["ET_over_REF"]
        self.assertAlmostEqual(details["cases"]["REF"]["work_20ms_uJ"], 40.635237, places=5)
        self.assertAlmostEqual(details["cases"]["ET"]["work_20ms_uJ"], 29.283400, places=5)
        self.assertAlmostEqual(ratios["rise_cv"], 0.297119, places=5)
        self.assertAlmostEqual(ratios["sd_per_work_K_per_uJ"], 0.279051, places=5)
        history = tables["et_settings.csv"]
        self.assertEqual([r["time_ms"] for r in history], [10, 20, 30, 40, 50])
        self.assertAlmostEqual(history[1]["J_change_percent"], 39.730699, places=5)
        self.assertGreater(history[1]["fine_max_J_A_cm2"], details["cases"]["ET"]["section_max_J_A_cm2"])
        peaks = tables["candidate_currents.csv"]
        self.assertEqual(len(peaks), 300)
        self.assertEqual([r["record_id"] for r in peaks if r["above_800"]], ["SYS_094"])


if __name__ == "__main__":
    unittest.main()
