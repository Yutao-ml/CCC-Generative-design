"""Run with Python directly or through pytest. Only the standard library is needed."""
import csv
import math
from pathlib import Path
import sys
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import compression_plot as plot


class CompressionPlotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with plot.SOURCE.open(encoding="utf8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        cls.cm = next(float(r["fixed_eq19_GPa"]) for r in rows if r["record_id"] == "CM_selected")
        cls.candidates = {r["record_id"]: r for r in rows if r["role"] == "candidate"}
        cls.svg = plot.OUT.read_text(encoding="utf8")
        cls.root = ET.fromstring(cls.svg)

    def test_reproduction_and_thresholds(self):
        self.assertEqual(self.svg, plot.render())
        self.assertIn("CM = 16.220 GPa", self.svg)
        for name, lines in (("distribution", 1), ("joint", 2)):
            panel = self.root.find(f".//{{*}}g[@id='{name}']")
            thresholds = panel.findall("{*}path[@stroke-dasharray]")
            self.assertEqual(len(thresholds), lines)
            cm_y = 450 - 304 * self.cm / 20
            self.assertEqual(thresholds[0].get("d").count(f" {cm_y:.3f}"), 2)
            if name == "joint":
                et_x = 656 + 470 * math.log10(2) / math.log10(72)
                self.assertEqual(thresholds[1].get("d").count(f"{et_x:.3f} "), 2)

    def test_full_range_and_order(self):
        self.assertEqual(len(self.candidates), 300)
        values = sorted(float(r["fixed_eq19_GPa"]) for r in self.candidates.values())
        for name in ("distribution", "joint"):
            points = self.root.findall(f".//{{*}}g[@id='{name}']/{{*}}circle")
            self.assertEqual(len(points), 300)
            ids = [point.find("{*}title").text.split()[0] for point in points]
            self.assertCountEqual(ids, self.candidates.keys())
            for index, (key, point) in enumerate(zip(ids, points)):
                row = self.candidates[key]
                modulus = float(row["fixed_eq19_GPa"])
                self.assertEqual(modulus, values[index])
                self.assertAlmostEqual(float(point.get("cy")), 450 - 304 * modulus / 20, places=3)
                if name == "distribution":
                    expected_x = 80 + index * 470 / 299
                else:
                    ratio = max(float(v) for k, v in row.items() if k.startswith("ratio_"))
                    expected_x = 656 + 470 * math.log10(2 * ratio) / math.log10(72)
                self.assertAlmostEqual(float(point.get("cx")), expected_x, places=3)
                self.assertEqual(point.get("fill"), plot.PASS if row["fixed_sign_screen"] == "pass"
                                 else plot.FAIL)

    def test_comparison_rows(self):
        rows, cm, et = plot.read_screen(plot.SOURCE)
        counts = [row[2:] for row in plot.comparisons(rows, cm, et)]
        self.assertEqual(counts, [
            ("2.094", "2.110", 63, 237, 0, 0),
            ("31.769", "33.295", 151, 149, 0, 0),
            ("31.769", "33.295", 149, 116, 35, 0),
            ("16.220", "17.651", 206, 94, 0, 0),
        ])
        extended = [r for r in rows if r["original_sign_status"] == "extension"]
        self.assertEqual(len(extended), 35)
        self.assertEqual({r["record_id"] for r in extended if r["original_eq19_pass"] == "1"},
                         {"SRS_086", "SYS_074"})
        self.assertTrue(all(r["fixed_sign_status"] == "shortening" for r in rows))


if __name__ == "__main__":
    unittest.main()
