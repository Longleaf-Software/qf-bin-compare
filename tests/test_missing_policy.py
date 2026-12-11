"""End-to-end: expected-but-missing output fails; flag-off decks skip; the
t0-only fuels-dens configuration is blessed; policies soften as configured."""
from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from common import run_tool

import gen_fixtures as g


class TestMissingPolicy(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ga = g.build_group(self.root / "gA", "linux", "Synth", 2)

    def tearDown(self):
        self.tmp.cleanup()

    def test_deleted_gate_product_fails(self):
        gb = g.build_group(self.root / "gMiss", "cuda", "Synth", 1,
                           drop={"fuels_dens"})
        r = run_tool([self.ga, gb, "--families", "fire,fuel", "--no-color"])
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("missing_b", r.stdout)

    def test_policy_softens(self):
        gb = g.build_group(self.root / "gMiss2", "cuda", "Synth", 1,
                           drop={"fuels_dens"})
        for pol, rc in (("warn", 0), ("ignore", 0)):
            r = run_tool([self.ga, gb, "--families", "fire,fuel",
                          "--missing-policy", pol, "--no-color"])
            self.assertEqual(r.returncode, rc, f"{pol}: {r.stdout}{r.stderr}")

    def test_crashed_run_partial_output_fails(self):
        """A run that died mid-sim has a strict stamp subset -> partial -> FAIL
        (a crashed run must never PASS)."""
        gb = g.build_group(self.root / "gCrash", "cuda", "Synth", 1)
        out = gb / "cuda-Synth-1" / "Output"
        for t in (10, 20):
            (out / f"mburnt_integ-{t:05d}.bin").unlink()
            (out / f"fuels-dens-{t:05d}.bin").unlink()
        r = run_tool([self.ga, gb, "--families", "fire,fuel", "--no-color"])
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("partial", r.stdout)

    def test_empty_output_dir_fails(self):
        gb_dir = self.root / "gEmpty"
        run = gb_dir / "cuda-Synth-1"
        (run / "Output").mkdir(parents=True)
        g.write_inputs(run)
        r = run_tool([self.ga, gb_dir, "--families", "fire,fuel", "--no-color"])
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)

    def test_flag_off_deck_skips(self):
        """FtStewart analog: flag 9 = 0 on BOTH sides, no mburnt anywhere ->
        fire family SKIPs, fuel-only verdict, exit 0."""
        ga = g.build_group(self.root / "gA9", "linux", "Synth", 1,
                           flag9=0, drop={"mburnt_integ"})
        gb = g.build_group(self.root / "gB9", "cuda", "Synth", 1,
                           flag9=0, drop={"mburnt_integ"})
        r = run_tool([ga, gb, "--families", "fire,fuel", "--no-color"])
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("Overall: PASS", r.stdout)

    def test_t0_only_fuels_dens_blessed(self):
        """flag 3 off: x86 writes only the t=0 fuels-dens frame while the CUDA
        port writes every frame (known superset) — census note, NOT a FAIL."""
        ga = g.build_group(self.root / "gA3", "linux", "Synth", 1, flag3=0)
        for t in (10, 20):
            (ga / "linux-Synth-1" / "Output" / f"fuels-dens-{t:05d}.bin").unlink()
        gb = g.build_group(self.root / "gB3", "cuda", "Synth", 1, flag3=0)
        r = run_tool([ga, gb, "--families", "fire,fuel", "--no-color"])
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("t0_only", r.stdout)

    def test_unknown_binary_census(self):
        gb = g.build_group(self.root / "gUnk", "cuda", "Synth", 1)
        (gb / "cuda-Synth-1" / "Output" / "mystery_field-00010.bin").write_bytes(
            b"\x04\x00\x00\x00abcd\x04\x00\x00\x00")
        r = run_tool([self.ga, gb, "--families", "fire,fuel", "--no-color"])
        self.assertEqual(r.returncode, 0)
        self.assertIn("unknown binary file", r.stdout)
        self.assertIn("mystery_field-00010.bin", r.stdout)


class TestBaselineSafety(unittest.TestCase):
    def test_tool_never_writes_into_groups(self):
        """The compare tool must be strictly read-only over group dirs."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ga = g.build_group(root / "gA", "linux", "Synth", 1)
            gb = g.build_group(root / "gB", "cuda", "Synth", 1)

            def snapshot(p: Path):
                return sorted((str(f.relative_to(p)), f.stat().st_size)
                              for f in p.rglob("*") if f.is_file())

            before = (snapshot(ga), snapshot(gb))
            r = run_tool([ga, gb, "--families", "all", "--no-color",
                          "--report", "both", "--out", root / "out.json"])
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(before, (snapshot(ga), snapshot(gb)))


if __name__ == "__main__":
    unittest.main()
