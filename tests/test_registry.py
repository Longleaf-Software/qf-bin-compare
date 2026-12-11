"""Registry integrity: unambiguous filename mapping, synthetic + real-data."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from common import load_tool

M = load_tool()

ORACLE_OUTPUT = Path(os.environ.get("QF_ORACLE_OUTPUT", "qforacle_run/Output"))


def _example_names(spec) -> list[str]:
    demo = {"i5": "00010", "i12": "000000000042", "thread1": "3"}.get(spec.stamp, "")
    return [f"{spec.prefix}{demo}{spec.suffix}"]


def _matches(name: str) -> list[str]:
    return [key for pat, key in M._MATCHERS if pat.match(name)]


class TestMatcherUnambiguity(unittest.TestCase):
    def test_every_spec_maps_to_exactly_itself(self):
        for spec in M.PRODUCTS.values():
            for name in _example_names(spec):
                hits = _matches(name)
                self.assertEqual(hits, [spec.key],
                                 f"{name} matched {hits}, expected [{spec.key}]")

    def test_prefix_shadowing_dead(self):
        cases = {
            "qu_windu00100.bin": "qu_windu",
            "qu_windu_ave00100.bin": "qu_windu_ave",
            "windu00100.bin": "windu",
            "surfEnergy00100.bin": "surf_energy",
            "undisturbed_00100.bin": "undisturbed",
            "QU_undisturbed.bin": "qu_undisturbed",
            "fuels-dens-00100.bin": "fuels_dens",
            "fire-max_en_to_fuels.bin": "fire_max_en_to_fuels",
            "fire-avg_en_to_fuels-00100.bin": "fire_avg_en_to_fuels",
        }
        for name, key in cases.items():
            self.assertEqual(_matches(name), [key], name)

    def test_hyphenless_stamp_required(self):
        # Regression: an older matcher demanded a hyphen and matched nothing.
        self.assertEqual(_matches("qu_wplume-00100.bin"), [])   # hyphenated wrong
        self.assertEqual(_matches("qu_wplume00100.bin"), ["qu_wplume"])


class TestSyntheticScan(unittest.TestCase):
    def test_full_synthetic_run_maps_cleanly(self):
        import gen_fixtures as g
        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / "linux-Synth-1"
            g.write_run(run)
            scan = M.scan_output(run)
            self.assertEqual(scan.unknown, [])
            for key in ("fuels_dens", "mburnt_integ", "surf_energy", "qu_wplume",
                        "qu_windu_ave", "windu", "qu_velocity", "qu_celltype",
                        "grid", "fire_indexes", "ignite_selected",
                        "plumes_to_outer", "qu_startup_wind", "qu_undisturbed",
                        "emissions_distribution", "qu_vegetation"):
                self.assertIn(key, scan.stamps, key)
            self.assertEqual(sorted(scan.stamps["fuels_dens"]), [0, 10, 20])
            self.assertEqual(sorted(scan.stamps["surf_energy"]), [0, 1, 2, 3])
            self.assertEqual(list(scan.stamps["grid"]), [-1])
            self.assertEqual(list(scan.stamps["qu_startup_wind"]), [42])


@unittest.skipUnless(ORACLE_OUTPUT.is_dir(), "qforacle_run not on disk")
class TestOracleMapping(unittest.TestCase):
    def test_all_real_filenames_map_to_exactly_one_bucket(self):
        unknown = []
        ambiguous = []
        n = 0
        for p in ORACLE_OUTPUT.iterdir():
            if not p.is_file():
                continue
            n += 1
            hits = _matches(p.name)
            if len(hits) > 1:
                ambiguous.append((p.name, hits))
            elif not hits:
                if p.name not in M.KNOWN_NONPARITY_OUTPUTS and not p.name.endswith(
                        (".csv", ".txt", ".log", ".dat", ".inp", ".png")):
                    unknown.append(p.name)
        self.assertGreater(n, 1000)              # the full-output oracle run
        self.assertEqual(ambiguous, [])
        self.assertEqual(unknown, [])


if __name__ == "__main__":
    unittest.main()
