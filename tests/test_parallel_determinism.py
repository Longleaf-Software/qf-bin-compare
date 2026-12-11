"""--jobs N must be byte-identical to --jobs 1 (stdout AND JSON), and repeat
invocations over the same inputs must be byte-identical too."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from common import run_tool

import gen_fixtures as g


class TestParallelDeterminism(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.ga = g.build_group(root / "gA", "linux", "Synth", 2)
        self.gp = g.build_group(root / "gP", "cuda", "Synth", 2,
                                perturb={"mburnt_integ": 40.0, "fuels_dens": 5.0,
                                         "co_emissions": 3.0, "qu_windu_ave": 1.0,
                                         "qu_celltype": 2, "qu_velocity": 4.0,
                                         "qf_elevation": 1.5})
        self.root = root

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, jobs: int, tag: str):
        out = self.root / f"{tag}.json"
        r = run_tool([self.ga, self.gp, "--families", "all", "--jobs", jobs,
                      "--report", "both", "--out", out, "--no-color"])
        self.assertEqual(r.returncode, 0, r.stderr)
        return r.stdout, out.read_bytes()

    def test_jobs_1_vs_8_byte_identical(self):
        md1, js1 = self._run(1, "j1")
        md8, js8 = self._run(8, "j8")
        self.assertEqual(md1, md8)
        self.assertEqual(js1, js8)

    def test_repeat_invocation_byte_identical(self):
        md_a, js_a = self._run(8, "r1")
        md_b, js_b = self._run(8, "r2")
        self.assertEqual(md_a, md_b)
        self.assertEqual(js_a, js_b)


if __name__ == "__main__":
    unittest.main()
