"""Call-site contract replays: the invocation shapes that evaluation harness scripts
use (positional groups, --families/--projects, --report/--out JSON, stdout through tee)
must keep their CLI, exit-code, stdout-purity, and JSON-key behavior."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from common import run_tool

import gen_fixtures as g


class TestContracts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.ga = g.build_group(root / "gA", "linux", "Synth", 2)
        self.gb = g.build_group(root / "gB", "cuda", "Synth", 2)
        self.gfail = g.build_group(root / "gFail", "cuda", "Synth", 1,
                                   perturb={"fuels_dens": 1000.0,
                                            "mburnt_integ": 500.0})
        self.root = root

    def tearDown(self):
        self.tmp.cleanup()

    def test_eval_multigpu_invocation(self):
        """run_eval_multigpu.sh: --families fire,fuel --projects CSV --report both --out J --no-color."""
        out = self.root / "cmp.json"
        r = run_tool([self.ga, self.gb, "--families", "fire,fuel",
                      "--projects", "Synth", "--report", "both",
                      "--out", out, "--no-color"])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("Overall:", r.stdout)
        self.assertIn("policy=final-timestep", r.stdout)
        payload = json.loads(out.read_text())
        # ab_suite.sh reads exactly these keys:
        verdicts = {p["project"]: p["verdict"] for p in payload["projects"]}
        self.assertEqual(verdicts, {"Synth": "PASS"})
        self.assertIn("overall_verdict", payload)

    def test_exit_1_on_fail(self):
        r = run_tool([self.ga, self.gfail, "--families", "fire,fuel", "--no-color"])
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)

    def test_exit_2_no_common_projects(self):
        other = g.build_group(self.root / "gOther", "linux", "Elsewhere", 1)
        r = run_tool([self.ga, other, "--no-color"])
        self.assertEqual(r.returncode, 2)

    def test_bare_defaults_gate_all(self):
        """No flags at all (gate_all.sh)."""
        r = run_tool([self.ga, self.gb])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("Overall:", r.stdout)

    def test_threshold_override_flags(self):
        """--burned-mass-pass/--fuel-mass-pass overrides."""
        r = run_tool([self.ga, self.gb, "--report", "md", "--no-color",
                      "--burned-mass-pass", "0.15", "--fuel-mass-pass", "0.05"])
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_symlink_farm_groups(self):
        """run_eval.sh det-mode builds groups of SYMLINKED run dirs."""
        det_a = self.root / "_det_groupA"
        det_b = self.root / "_det_groupB"
        det_a.mkdir()
        det_b.mkdir()
        os.symlink(self.ga / "linux-Synth-1", det_a / "linux-Synth-1")
        os.symlink(self.ga / "linux-Synth-2", det_b / "linux-Synth-2")
        r = run_tool([det_a, det_b, "--tight", "--report", "md", "--no-color"])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("PASS", r.stdout)

    def test_stdout_carries_only_the_report(self):
        """The gate reads stdout through tee; logs/progress belong on stderr."""
        r = run_tool([self.ga, self.gb, "--families", "fire,fuel", "--no-color",
                      "--jobs", 4, "-v"])
        self.assertEqual(r.returncode, 0)
        self.assertNotIn("INFO qf-bin-compare", r.stdout)
        self.assertTrue(r.stdout.lstrip().startswith("=" * 10))

    def test_json_report_to_stdout(self):
        r = run_tool([self.ga, self.gb, "--families", "fire,fuel",
                      "--report", "json", "--no-color"])
        self.assertEqual(r.returncode, 0)
        payload = json.loads(r.stdout)
        self.assertEqual(payload["tool"], "qf-bin-compare")

    def test_list_products(self):
        r = run_tool(["--list-products"])
        self.assertEqual(r.returncode, 0)
        self.assertIn("fuels_dens", r.stdout)
        self.assertIn("qu_startup_wind", r.stdout)

    def test_missing_positionals_error(self):
        r = run_tool(["--no-color"])
        self.assertEqual(r.returncode, 2)          # argparse usage error


class TestBareRunDirs(unittest.TestCase):
    """Direct run-vs-run mode: a path that itself contains Output/ is a run
    directory, accepted on either side without tag-project-index naming."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_two_bare_dirs_arbitrary_names(self):
        g.write_run(self.root / "runBefore")
        g.write_run(self.root / "runAfter")
        r = run_tool([self.root / "runBefore", self.root / "runAfter",
                      "--families", "fire,fuel", "--no-color"])
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("runBefore", r.stdout)
        self.assertIn("runAfter", r.stdout)
        self.assertIn("Overall: PASS", r.stdout)

    def test_two_bare_dirs_detect_divergence(self):
        g.write_run(self.root / "before")
        g.write_run(self.root / "after",
                    perturb={"fuels_dens": 1000.0, "mburnt_integ": 500.0})
        r = run_tool([self.root / "before", self.root / "after",
                      "--families", "fire,fuel", "--no-color"])
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)

    def test_same_basename_becomes_project_label(self):
        g.write_run(self.root / "x" / "MyCase")
        g.write_run(self.root / "y" / "MyCase")
        r = run_tool([self.root / "x" / "MyCase", self.root / "y" / "MyCase",
                      "--no-color"])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("▌ MyCase", r.stdout)

    def test_bare_vs_group_pairs_by_parsed_name(self):
        group = g.build_group(self.root / "gA", "linux", "Synth", 2)
        g.write_run(self.root / "cuda-Synth-1")
        r = run_tool([group, self.root / "cuda-Synth-1",
                      "--families", "fire,fuel", "--no-color"])
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("▌ Synth", r.stdout)

    def test_bare_vs_group_unmatched_name_exits_2(self):
        group = g.build_group(self.root / "gA", "linux", "Synth", 1)
        g.write_run(self.root / "loose_run")
        r = run_tool([group, self.root / "loose_run", "--no-color"])
        self.assertEqual(r.returncode, 2)

    def test_tight_neutral_change_workflow(self):
        """The validation-workflow doc example, literally: two bare run dirs
        with --tight."""
        g.write_run(self.root / "runBefore")
        g.write_run(self.root / "runAfter")
        r = run_tool([self.root / "runBefore", self.root / "runAfter", "--tight",
                      "--no-color"])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("Overall: PASS", r.stdout)


class TestConfigPrecedence(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.ga = g.build_group(root / "gA", "linux", "Synth", 1)
        self.gb = g.build_group(root / "gB", "cuda", "Synth", 1)
        self.root = root

    def tearDown(self):
        self.tmp.cleanup()

    def test_cli_beats_config(self):
        cfg = self.root / "sel.toml"
        cfg.write_text('[selection]\nfamilies = ["plume"]\n[run]\njobs = 2\n')
        r = run_tool([self.ga, self.gb, "--config", cfg,
                      "--families", "fire,fuel", "--no-color", "-v"])
        self.assertEqual(r.returncode, 0)
        self.assertIn("2 products (fire,fuel)", r.stderr)
        self.assertIn("jobs=2", r.stderr)

    def test_json_config_accepted(self):
        cfg = self.root / "sel.json"
        cfg.write_text(json.dumps({"selection": {"families": ["fire"]}}))
        r = run_tool([self.ga, self.gb, "--config", cfg, "--no-color", "-v"])
        self.assertEqual(r.returncode, 0)
        self.assertIn("1 products (fire)", r.stderr)

    def test_product_promotion_gates(self):
        gp = g.build_group(self.root / "gP", "cuda", "Synth", 1,
                           perturb={"co_emissions": 999.0})
        cfg = self.root / "gate.toml"
        cfg.write_text('[product.co_emissions]\nrole = "gate"\n'
                       'metric = "max_abs_diff_worst"\npass = 0.0\nwarn = 0.0\n')
        r = run_tool([self.ga, gp, "--families", "emissions",
                      "--config", cfg, "--no-color"])
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        r2 = run_tool([self.ga, gp, "--families", "emissions", "--no-color"])
        self.assertEqual(r2.returncode, 0)         # INFO-only without promotion

    def test_bad_config_errors_cleanly(self):
        cfg = self.root / "bad.toml"
        cfg.write_text('[product.nosuch]\nrole = "gate"\n')
        r = run_tool([self.ga, self.gb, "--config", cfg])
        self.assertEqual(r.returncode, 2)
        self.assertIn("unknown product key", r.stderr)


if __name__ == "__main__":
    unittest.main()
