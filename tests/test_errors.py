"""An error is never a verdict: a comparison that could not be computed is ERROR
(exit 3), never SKIP, never PASS, and never silently left out of the results.

Each case injects one way a comparison can fail -- a task that raises, a frame
that cannot be read, a run that cannot be opened, a hash the interpreter refuses
-- and checks the project is ERROR with the reason, in every report form."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from common import HERE, run_tool

import gen_fixtures as g

ERROR_EXIT = 3


def run_faulted(fault: str, args) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(HERE / "fault_wrapper.py"), fault, *[str(a) for a in args]],
        capture_output=True, text=True, timeout=600, cwd=HERE,
    )


class TestErrorsAreNotVerdicts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ga = g.build_group(self.root / "gA", "linux", "Synth", 2)
        self.gb = g.build_group(self.root / "gB", "cuda", "Synth", 2)

    def tearDown(self):
        self.tmp.cleanup()

    def _json(self, name: str) -> Path:
        return self.root / f"{name}.json"

    def _assert_error(self, r: subprocess.CompletedProcess, out: Path, *, reason: str) -> dict:
        self.assertEqual(r.returncode, ERROR_EXIT, r.stdout + r.stderr)
        self.assertIn("ERROR", r.stdout)
        d = json.loads(out.read_text())
        self.assertEqual(d["overall_verdict"], "ERROR")
        self.assertEqual([p["project"] for p in d["projects"]], ["Synth"])
        proj = d["projects"][0]
        self.assertEqual(proj["verdict"], "ERROR")
        blob = json.dumps(proj)
        self.assertIn(reason, blob, blob[:2000])
        return proj

    # -- the gate's families ------------------------------------------------------------------

    def test_fire_tasks_fail_fuel_passes_is_error_not_pass(self):
        """The false PASS: burned mass never computed, fuel mass PASS."""
        for jobs in (1, 4):
            with self.subTest(jobs=jobs):
                out = self._json(f"fire{jobs}")
                r = run_faulted("fire", [self.ga, self.gb, "--families", "fire,fuel", "--report", "both",
                                         "--out", out, "--no-color", "--jobs", jobs])
                proj = self._assert_error(r, out, reason="injected fault")
                cross = [p for p in proj["pairs"] if p["pair_kind"] == "cross"]
                self.assertTrue(cross)
                for p in cross:
                    self.assertEqual(p["burned_mass_verdict"], "ERROR")
                    self.assertEqual(p["fuel_mass_verdict"], "PASS")
                    self.assertEqual(p["pair_verdict"], "ERROR")

    def test_fuel_tasks_fail_is_error(self):
        out = self._json("fuel")
        r = run_faulted("fuel", [self.ga, self.gb, "--families", "fire,fuel", "--report", "both",
                                 "--out", out, "--no-color"])
        self._assert_error(r, out, reason="injected fault")

    def test_unreadable_final_frame_is_error(self):
        """A frame that is listed but cannot be read must not shift the late window
        onto earlier timesteps."""
        bad = self.gb / "cuda-Synth-2" / "Output" / f"mburnt_integ-{g.STAMPS[-1]:05d}.bin"
        bad.write_bytes(bad.read_bytes()[:6])
        out = self._json("frame")
        r = run_tool([self.ga, self.gb, "--families", "fire,fuel", "--report", "both",
                      "--out", out, "--no-color"])
        self.assertNotEqual(r.returncode, 0, r.stdout + r.stderr)
        d = json.loads(out.read_text())
        self.assertIn(d["overall_verdict"], ("ERROR", "FAIL"), r.stdout)
        if d["overall_verdict"] == "ERROR":
            self.assertEqual(r.returncode, ERROR_EXIT)
            self.assertIn(f"t={g.STAMPS[-1]}", json.dumps(d))

    def test_digest_refused_is_error(self):
        """The FIPS case: hashlib.blake2b(digest_size=...) raises."""
        for jobs in (1, 4):
            with self.subTest(jobs=jobs):
                out = self._json(f"fips{jobs}")
                r = run_faulted("blake2b", [self.ga, self.gb, "--families", "fire,fuel", "--report", "both",
                                            "--out", out, "--no-color", "--jobs", jobs])
                self._assert_error(r, out, reason="digest_size")

    # -- projects -----------------------------------------------------------------------------

    def test_unopenable_run_is_an_error_row(self):
        (self.gb / "cuda-Synth-1" / "QU_simparams.inp").write_text("not a deck\n")
        out = self._json("open")
        r = run_tool([self.ga, self.gb, "--families", "fire,fuel", "--report", "both",
                      "--out", out, "--no-color"])
        proj = self._assert_error(r, out, reason="cuda-Synth-1")
        self.assertEqual(proj["pairs"], [])
        self.assertTrue(proj["errors"])

    def test_error_row_does_not_hide_other_projects(self):
        g.build_group(self.root / "gA", "linux", "Other", 2)
        g.build_group(self.root / "gB", "cuda", "Other", 2)
        (self.gb / "cuda-Synth-1" / "QU_simparams.inp").write_text("not a deck\n")
        out = self._json("two")
        r = run_tool([self.ga, self.gb, "--families", "fire,fuel", "--report", "both",
                      "--out", out, "--no-color"])
        self.assertEqual(r.returncode, ERROR_EXIT, r.stdout + r.stderr)
        d = json.loads(out.read_text())
        verdicts = {p["project"]: p["verdict"] for p in d["projects"]}
        self.assertEqual(verdicts, {"Other": "PASS", "Synth": "ERROR"})
        self.assertIn("ERROR=1", r.stdout)

    # -- clean data is untouched --------------------------------------------------------------

    def test_clean_data_has_no_error_keys(self):
        out = self._json("clean")
        r = run_tool([self.ga, self.gb, "--families", "fire,fuel", "--report", "both",
                      "--out", out, "--no-color"])
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        d = json.loads(out.read_text())
        self.assertEqual(d["overall_verdict"], "PASS")
        self.assertNotIn('"errors"', out.read_text())
        self.assertNotIn("ERROR", r.stdout)


if __name__ == "__main__":
    unittest.main()
