"""Low-level reader tests: framing, strictness, stream mode."""
from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from common import load_tool

M = load_tool()


def _write_records(path: Path, payloads: list[bytes]) -> None:
    with open(path, "wb") as f:
        for p in payloads:
            f.write(struct.pack("<i", len(p)))
            f.write(p)
            f.write(struct.pack("<i", len(p)))


class TestFortranRecords(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_roundtrip(self):
        payloads = [np.arange(5, dtype="<f4").tobytes(), b"\x01\x02\x03\x04"]
        p = self.dir / "x.bin"
        _write_records(p, payloads)
        self.assertEqual(M.read_fortran_records(p), payloads)
        self.assertEqual(M.scan_record_sizes(p), [20, 4])

    def test_truncated_payload(self):
        p = self.dir / "trunc.bin"
        p.write_bytes(struct.pack("<i", 100) + b"\x00" * 10)
        with self.assertRaises(ValueError):
            M.read_fortran_records(p)

    def test_trailer_mismatch(self):
        p = self.dir / "bad.bin"
        p.write_bytes(struct.pack("<i", 4) + b"\x00" * 4 + struct.pack("<i", 8))
        with self.assertRaises(ValueError):
            M.read_fortran_records(p)
        with self.assertRaises(ValueError):
            M.scan_record_sizes(p)

    def test_strict_single_record(self):
        p = self.dir / "two.bin"
        _write_records(p, [np.zeros(3, "<f4").tobytes()] * 2)
        with self.assertRaises(ValueError):
            M.read_real4_record(p)                       # strict by default
        arr = M.read_real4_record(p, strict_single=False)
        self.assertEqual(arr.size, 3)

    def test_expected_size_enforced(self):
        p = self.dir / "n.bin"
        _write_records(p, [np.zeros(3, "<f4").tobytes()])
        with self.assertRaises(ValueError):
            M.read_real4_record(p, expected=4)

    def test_stream_reader(self):
        p = self.dir / "s.bin"
        vals = np.arange(9, dtype="<f4")
        p.write_bytes(vals.tobytes())                    # no record markers
        np.testing.assert_array_equal(M.read_stream_f4(p), vals)


class TestDeckParsers(unittest.TestCase):
    def test_synthetic_deck_context(self):
        import gen_fixtures as g
        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / "linux-Synth-1"
            g.write_run(run)
            d = M.load_dims_context(run)
            self.assertEqual((d.deck_nx, d.deck_ny, d.deck_nz), (6, 5, 4))
            self.assertEqual(d.flags13, (1, 1, 1, 1, 1, 1, 2, 1, 1, 0, 3, 1, 1))
            self.assertEqual(d.cadence4, (1, 1, 1, 1))
            self.assertEqual((d.nfc, d.max_k), (g.NF, g.MAX_K))
            self.assertEqual((d.ne, d.nw), (g.NE, g.NW))
            self.assertIs(d.terrain, False)
            self.assertEqual(d.frm, 2)
            self.assertEqual(d.gen_startup, 1)

    def test_missing_deck_files_tolerated(self):
        with tempfile.TemporaryDirectory() as td:
            run = Path(td) / "r"
            (run / "Output").mkdir(parents=True)
            (run / "QU_simparams.inp").write_text("6\n5\n4\n2.\n2.\n")
            d = M.load_dims_context(run)
            self.assertIsNone(d.flags13)
            self.assertIsNone(d.nfc)
            self.assertIsNone(d.frm)


class TestShapes(unittest.TestCase):
    def test_qu_extent_is_t2_fixed(self):
        d = M.DimsContext(deck_nx=200, deck_ny=200, deck_nz=25, dx=2.0, dy=2.0)
        shape = M.resolve_shape(M.PRODUCTS["qu_windu_ave"], d)
        self.assertEqual(shape, (200, 200, 26))          # NOT (199,199,24)

    def test_fire3d_extents(self):
        d = M.DimsContext(deck_nx=6, deck_ny=5, deck_nz=4, dx=2.0, dy=2.0,
                          ne=3, nw=1)
        self.assertEqual(M.resolve_shape(M.PRODUCTS["fire_energy_to_atmos"], d),
                         (6, 5, 3))
        self.assertEqual(M.resolve_shape(M.PRODUCTS["windu"], d), (6, 5, 2))
        self.assertIsNone(M.resolve_shape(
            M.PRODUCTS["windu"],
            M.DimsContext(deck_nx=6, deck_ny=5, deck_nz=4, dx=2.0, dy=2.0)))


if __name__ == "__main__":
    unittest.main()
