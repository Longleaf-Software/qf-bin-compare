"""Golden identity: the calibrated fire/fuel gate must produce the same report
as the pristine v0 tool (tests/golden/) on equal AND differing data. The only
allowed stdout delta is the v1.0.0 policy header line; the only JSON deltas
are the version string and the additive top-level metadata keys."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from common import V0, normalize_json, run_tool, strip_policy_header

import gen_fixtures as g


class TestGoldenIdentity(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.ga = g.build_group(root / "gA", "linux", "Synth", 2)
        self.gb = g.build_group(root / "gB", "cuda", "Synth", 2)
        # Differing group: sizeable mburnt + fuels deltas exercise the
        # cross-content compute path (EDT cache, dense fuel expand).
        self.gp = g.build_group(root / "gP", "cuda", "Synth", 1,
                                perturb={"mburnt_integ": 40.0, "fuels_dens": 5.0})

    def tearDown(self):
        self.tmp.cleanup()

    def _identity(self, group_b: Path, jobs: int) -> None:
        out_v0 = Path(self.tmp.name) / "v0.json"
        out_new = Path(self.tmp.name) / f"new{jobs}.json"
        r0 = run_tool([self.ga, group_b, "--families", "fire,fuel",
                       "--report", "both", "--out", out_v0, "--no-color"], tool=V0)
        rn = run_tool([self.ga, group_b, "--families", "fire,fuel",
                       "--report", "both", "--out", out_new, "--no-color",
                       "--jobs", jobs])
        self.assertEqual(r0.returncode, rn.returncode, rn.stderr)
        self.assertEqual(strip_policy_header(rn.stdout),
                         strip_policy_header(r0.stdout), rn.stderr)
        j0 = json.loads(out_v0.read_text())
        j0.pop("version", None)
        self.assertEqual(normalize_json(out_new.read_text()), j0)

    def test_equal_groups_serial(self):
        self._identity(self.gb, jobs=1)

    def test_equal_groups_parallel(self):
        self._identity(self.gb, jobs=8)

    def test_differing_groups_serial(self):
        self._identity(self.gp, jobs=1)

    def test_differing_groups_parallel(self):
        self._identity(self.gp, jobs=8)

    def test_tight_mode_identity(self):
        out_v0 = Path(self.tmp.name) / "t0.json"
        out_new = Path(self.tmp.name) / "t1.json"
        r0 = run_tool([self.ga, self.gp, "--families", "fire,fuel", "--tight",
                       "--report", "both", "--out", out_v0, "--no-color"], tool=V0)
        rn = run_tool([self.ga, self.gp, "--families", "fire,fuel", "--tight",
                       "--report", "both", "--out", out_new, "--no-color"])
        self.assertEqual(r0.returncode, rn.returncode)
        self.assertEqual(strip_policy_header(rn.stdout),
                         strip_policy_header(r0.stdout))
        j0 = json.loads(out_v0.read_text())
        j0.pop("version", None)
        self.assertEqual(normalize_json(out_new.read_text()), j0)


if __name__ == "__main__":
    unittest.main()
