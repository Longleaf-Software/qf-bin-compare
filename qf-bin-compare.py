#!/usr/bin/env python3
"""qf-bin-compare.py — Binary-field comparison tool for QUIC-Fire simulation outputs.

Compares the Fortran-unformatted-sequential .bin files in <run>/Output/ directly
instead of colormapped PlotsFire PNGs. Produces physical-unit metrics that are
platform-independent and immune to colormap auto-scaling false negatives.

Covers the full QUIC-Fire binary output surface via a declarative product
registry (see PRODUCTS): sparse fire-CA arrays, gridded fire/QU fields,
multi-record statics, appended per-QU-step volumes, and event lists.
ASCII/CSV/log outputs are out of scope.

Verdict policy
--------------
Mass conservation is the final verdict:
    1. Integrated burned mass (mburnt_integ-NNNNN.bin) — relative diff
    2. Integrated fuel mass (fuels-dens-NNNNN.bin)     — relative diff

Spatial firespread metrics (fire-front Hausdorff in meters, fire IoU at threshold,
per-cell RMSE) are reported alongside but do not promote a project to FAIL on
their own — they explain *where* a mass-conservation failure occurred.

All other products are reported as INFO only unless promoted to verdict-bearing
through a --config control file.

A comparison that could not be computed (a task that raised, an unreadable
frame, a planned timestep without a result, a run that would not open) is
ERROR, never a verdict: it outranks FAIL and exits 3 (exit codes: 0 no FAIL,
1 a FAIL, 2 no common projects, 3 an ERROR).

Input layout
------------
Each top-level group directory contains one or more run directories named
``<tag>-<project>-<run>``, e.g.::

    Baselines/
        linux-Canyon-1/
            QU_simparams.inp
            Output/ {grid.bin, fire_indexes.bin, mburnt_integ-NNNNN.bin, ...}
        linux-Canyon-2/
        ...

A BARE run directory (one that itself contains ``Output/``) is also accepted
on either side: two bare run dirs are compared directly against each other
regardless of their names; a bare run dir against a group pairs by its
project name.

Usage
-----
    qf-bin-compare.py [options] groupA_dir groupB_dir
    qf-bin-compare.py [options] run_dir_A run_dir_B
    qf-bin-compare.py --list-products
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import logging
import math
import os
import re
import struct
import sys
import time
import tomllib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, fields, replace
from enum import Enum
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path
from typing import Iterable

# Cap native BLAS/OpenMP thread pools BEFORE numpy/scipy initialize: worker
# processes are the parallelism here (fork), and forked OpenMP/BLAS pools can
# deadlock or oversubscribe 128 hardware threads.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

try:
    from scipy.ndimage import distance_transform_edt
    _HAVE_SCIPY = True
except ImportError:
    distance_transform_edt = None  # type: ignore[assignment]
    _HAVE_SCIPY = False

LOGGER = logging.getLogger("qf-bin-compare")
VERSION = "1.1.0"


# ─────────────────────────────────────────────────────────────────────────────
#  Verdicts
# ─────────────────────────────────────────────────────────────────────────────

# ERROR: a verdict-bearing comparison could not be computed (a task raised, a
# frame could not be read, a run could not be opened). It is not a verdict on
# the data and outranks FAIL, so it can never be read as a PASS or a SKIP; any
# ERROR project exits 3. (Before 1.1.0 such failures were SKIP or dropped, and a
# pair whose burned-mass tasks raised while fuel mass passed was PASS.)
PASS, WARN, FAIL, INFO, SKIP, ERROR = "PASS", "WARN", "FAIL", "INFO", "SKIP", "ERROR"
_VERDICT_RANK = {SKIP: 0, INFO: 0, PASS: 1, WARN: 2, FAIL: 3, ERROR: 4}
EXIT_ERROR = 3


def worst(verdicts: Iterable[str]) -> str:
    vs = [v for v in verdicts if v]
    if not vs:
        return SKIP
    return max(vs, key=lambda v: _VERDICT_RANK.get(v, 0))


@dataclass
class Thresholds:
    """Verdict thresholds.

    Defaults calibrated for cross-mode CPU-vs-CUDA comparison. Per-thread RNG
    ordering differs fundamentally between OMP threads and CUDA blocks, so
    early-timestep firespread is dominated by stochastic ignition order. The
    verdict is therefore driven by the **final-timestep** mass-conservation
    metrics:

      • fuel-mass rel diff at the final timestep is the gold-standard
        mass-conservation signal (PASS ≤ 5%, WARN ≤ 10%).
      • burned-mass rel diff is more RNG-sensitive (cumulative integral over
        stochastic ignitions). Looser bounds: PASS ≤ 15%, WARN ≤ 30%, applied
        as the worst-of-late-timesteps so a single transient blip doesn't
        promote.
      • IoU and Hausdorff are reported alongside but are spatial metrics that
        do not promote a project to FAIL on their own — they explain *where*
        a mass-conservation failure occurred.

    Intra-CPU OMP noise floor on these defaults: burned-mass ≤ ~9% and
    fuel-mass ≤ ~1% across the 14-project baseline → all intra-CPU
    pairs PASS. Genuine regressions (Ft_Huachuca cross fu≈45%, GaussHill
    cross bm≈25%) still FAIL.

    Override per-run with --tight (CUDA-vs-CUDA same-seed expects strict
    determinism) or via individual --*-pass / --*-warn flags.
    """
    burned_mass_rel_pass: float = 0.15      # 15% — RNG-driven cumulative spread
    burned_mass_rel_warn: float = 0.30      # 30% — likely real divergence
    fuel_mass_rel_pass: float = 0.05        # 5% — generous for cross-mode RNG
    fuel_mass_rel_warn: float = 0.10        # 10% — beyond mass-conservation tolerance
    # Spatial firespread (reported alongside, not verdict-bearing on their own)
    fire_iou_pass: float = 0.85
    fire_iou_warn: float = 0.65
    hausdorff_pass_dx_mult: float = 10.0    # ≤ 10·dx (typical baseline noise)
    hausdorff_warn_dx_mult: float = 25.0    # WARN beyond 25·dx
    fire_threshold_pct: float = 5.0         # cells with > X% burned-mass count as fire-front
    # Verdict policy. When True (default), the burned-mass and fuel-mass
    # verdicts are computed from end-of-sim timesteps only — not the worst
    # over the full timeline. This isolates mass conservation from
    # RNG-driven early-timestep ignition-order noise. Burned-mass uses the
    # worst over the last few timesteps to require a *sustained* large
    # divergence rather than a single transient blip; fuel-mass uses the
    # final timestep alone (it's the steady cumulative-loss metric).
    final_timestep_only: bool = True
    burned_mass_late_window: int = 3        # last N timesteps for burned-mass verdict
    spatial_promotes_verdict: bool = False  # False = IoU/Hausdorff are info-only
    # Pair-verdict capping: when fuel-mass conservation is PASS, the cumulative
    # integral matches reference within tolerance. A FAIL on burned-mass alone
    # then reflects a temporal-schedule divergence (e.g., CUDA fire spreads
    # faster early but converges by end-of-sim) rather than a physics regression.
    # When True, cap a burned-mass FAIL at WARN if fuel-mass is PASS for the
    # same pair, so excellent mass-conservation isn't obscured by burn-curve
    # timing. Disabled in --tight mode (all divergences are regressions).
    cap_burned_mass_when_fuel_mass_pass: bool = True

    @classmethod
    def tight(cls) -> "Thresholds":
        """Strict thresholds for deterministic runs (CUDA-vs-CUDA same seed).

        Tight mode reverts to worst-over-all-timesteps and lets all four
        metric families promote a verdict — same-seed CUDA-vs-CUDA must
        match bit-for-bit, so any divergence at any timestep is a regression.
        """
        return cls(
            burned_mass_rel_pass=0.001,  burned_mass_rel_warn=0.01,
            fuel_mass_rel_pass=0.001,    fuel_mass_rel_warn=0.01,
            fire_iou_pass=0.99,          fire_iou_warn=0.95,
            hausdorff_pass_dx_mult=0.5,  hausdorff_warn_dx_mult=2.0,
            final_timestep_only=False,   spatial_promotes_verdict=True,
            cap_burned_mass_when_fuel_mass_pass=False,
        )


@dataclass
class ProductPolicy:
    """Per-product verdict policy, overridable via the --config control file.

    role "info" (default for every non-legacy product) never promotes the
    project verdict; role "gate" applies pass/warn thresholds on the chosen
    metric and joins the pair verdict. missing_policy overrides the global
    --missing-policy for this product only.
    """
    role: str = "info"                 # "gate" | "info" | "census"
    metric: str = "rel_sum_final"      # rel_sum_final | rel_sum_worst |
                                       # max_abs_diff_worst | rmse_worst | byte_equal
    rel_pass: float | None = None
    rel_warn: float | None = None
    missing_policy: str | None = None  # "fail" | "warn" | "ignore"


# ─────────────────────────────────────────────────────────────────────────────
#  Fortran unformatted sequential reader
# ─────────────────────────────────────────────────────────────────────────────
#
# Each record is wrapped: <int32 length> <payload> <int32 length>.
# The trailer length must equal the header length. All multi-byte values are
# stored little-endian (gfortran/ifort/nvfortran on x86_64 / aarch64 default).
# All multi-dimensional arrays follow Fortran column-major ordering.

def read_fortran_records(path: Path) -> list[bytes]:
    """Parse a Fortran unformatted sequential file into a list of payload bytes."""
    records: list[bytes] = []
    with open(path, "rb") as f:
        while True:
            header = f.read(4)
            if not header:
                break
            if len(header) < 4:
                raise ValueError(f"{path}: truncated record header at offset {f.tell() - len(header)}")
            (length,) = struct.unpack("<i", header)
            if length < 0:
                raise ValueError(f"{path}: invalid record length {length}")
            payload = f.read(length)
            if len(payload) != length:
                raise ValueError(f"{path}: truncated payload (got {len(payload)} of {length})")
            trailer = f.read(4)
            if len(trailer) != 4:
                raise ValueError(f"{path}: missing record trailer")
            (trailer_length,) = struct.unpack("<i", trailer)
            if trailer_length != length:
                raise ValueError(
                    f"{path}: header/trailer mismatch ({length} vs {trailer_length})"
                )
            records.append(payload)
    return records


def _record_real4(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype="<f4")


def _record_int4(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype="<i4")


def read_real4_record(path: Path, expected: int | None = None,
                      strict_single: bool = True) -> np.ndarray:
    """Read a file with a single real(4) record and return it as a 1-D array.

    With ``strict_single`` (default) a file holding more than one record is a
    data error — silently returning record 0 of a multi-record product (e.g.
    the two-record emissions_distribution) would mis-compare it. Multi-record
    products go through load_product/record-rule dispatch instead.
    """
    records = read_fortran_records(path)
    if not records:
        raise ValueError(f"{path}: no records")
    if len(records) > 1:
        if strict_single:
            raise ValueError(f"{path}: expected 1 record, found {len(records)}")
        LOGGER.debug("%s: %d records, returning first", path, len(records))
    arr = _record_real4(records[0])
    if expected is not None and arr.size != expected:
        raise ValueError(f"{path}: expected {expected} reals, got {arr.size}")
    return arr


def read_stream_f4(path: Path) -> np.ndarray:
    """Read an access='stream' file (no record markers) as raw little-endian f4.

    Only two QUIC-Fire outputs use stream mode: qu_StartupWind<I0.12>.bin and
    the (never-written) firebrabrands_traj_N.bin stubs.
    """
    return np.fromfile(path, dtype="<f4")


def scan_record_sizes(path: Path) -> list[int]:
    """Framing-only scan: payload sizes of each Fortran record, no data kept.

    Cheap census/count pass for event-list files (seek past payloads).
    """
    sizes: list[int] = []
    with open(path, "rb") as f:
        while True:
            header = f.read(4)
            if not header:
                break
            if len(header) < 4:
                raise ValueError(f"{path}: truncated record header")
            (length,) = struct.unpack("<i", header)
            if length < 0:
                raise ValueError(f"{path}: invalid record length {length}")
            f.seek(length, 1)
            trailer = f.read(4)
            if len(trailer) != 4:
                raise ValueError(f"{path}: missing record trailer")
            (trailer_length,) = struct.unpack("<i", trailer)
            if trailer_length != length:
                raise ValueError(f"{path}: header/trailer mismatch ({length} vs {trailer_length})")
            sizes.append(length)
    return sizes


# ─────────────────────────────────────────────────────────────────────────────
#  Sim params
# ─────────────────────────────────────────────────────────────────────────────

def parse_simparams(path: Path) -> tuple[int, int, int, float, float]:
    """Return (nx, ny, nz, dx, dy) from QU_simparams.inp.

    Parses by position — the first 5 numeric values in the file are
    nx, ny, nz, dx, dy.
    """
    nums: list[float] = []
    with open(path, encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.split("!", 1)[0].split("#", 1)[0].strip()
            if not line:
                continue
            tok = line.split()[0]
            try:
                nums.append(float(tok))
            except ValueError:
                continue
            if len(nums) >= 5:
                break
    if len(nums) < 5:
        raise ValueError(f"{path}: could not parse 5 leading numbers")
    return int(nums[0]), int(nums[1]), int(nums[2]), float(nums[3]), float(nums[4])


def _numeric_lead(line: str) -> float | None:
    """First whitespace token of a comment-stripped line as float, else None."""
    body = line.split("!", 1)[0].split("#", 1)[0].strip()
    if not body:
        return None
    try:
        return float(body.split()[0])
    except ValueError:
        return None


def parse_quic_fire(path: Path) -> dict:
    """Tolerant parse of QUIC_fire.inp: FIRE TIMES numerics + OUTPUT FILES flags.

    Banner-anchored, mirroring the CUDA deck reader's strategy
    (qf_fullbin.cuf:451-476): locate the "! OUTPUT FILES" banner, then collect
    consecutive integer-leading lines (up to 13). FIRE TIMES numerics are
    positional after their banner: ignition unix time, sim time, fire dt,
    fire steps per QU update, then print-cadence lines 8/9/10/11. A missing
    file, missing banner, or short block yields None fields — minimal staged
    compare dirs may carry no QUIC_fire.inp at all, and expectedness then
    degrades to presence-based behavior.
    """
    out: dict = {
        "isfire": None, "sim_time": None, "fire_dt": None,
        "firesteps_to_update": None, "cadence4": None,
        "fire_nz_layers": None, "flags13": None,
    }
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return out
    first = next((v for v in map(_numeric_lead, lines) if v is not None), None)
    if first is not None:
        out["isfire"] = int(first) != 0

    def banner_idx(tag: str) -> int | None:
        for i, ln in enumerate(lines):
            s = ln.strip().lstrip("!").strip().upper()
            if s.startswith(tag):
                return i
        return None

    bt = banner_idx("FIRE TIMES")
    if bt is not None:
        nums: list[float] = []
        for ln in lines[bt + 1:]:
            v = _numeric_lead(ln)
            if v is None:
                break
            nums.append(v)
            if len(nums) >= 8:
                break
        if len(nums) >= 4:
            out["sim_time"] = int(nums[1])
            out["fire_dt"] = float(nums[2])
            out["firesteps_to_update"] = int(nums[3])
        if len(nums) >= 8:
            out["cadence4"] = tuple(int(n) for n in nums[4:8])
    bg = banner_idx("FIRE GRID")
    if bg is not None:
        v = next((x for x in map(_numeric_lead, lines[bg + 1:bg + 3]) if x is not None), None)
        if v is not None:
            out["fire_nz_layers"] = int(v)
    bo = banner_idx("OUTPUT FILES")
    if bo is not None:
        flags: list[int] = []
        for ln in lines[bo + 1:]:
            v = _numeric_lead(ln)
            if v is None:
                break
            flags.append(int(v))
            if len(flags) >= 13:
                break
        out["flags13"] = tuple(flags)
    return out


def parse_fileoptions(path: Path) -> dict:
    """Tolerant positional parse of QU_fileoptions.inp.

    Numerics in order: output format flag (1=ascii, 2=binary, 3=both),
    uofield, uosensorfield, staggered-velocity flag, generate-startup flag.
    """
    out: dict = {"frm": None, "staggered": None, "gen_startup": None}
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return out
    nums = [v for v in map(_numeric_lead, lines) if v is not None]
    if len(nums) >= 1:
        out["frm"] = int(nums[0])
    if len(nums) >= 4:
        out["staggered"] = int(nums[3])
    if len(nums) >= 5:
        out["gen_startup"] = int(nums[4])
    return out


@dataclass(frozen=True)
class DimsContext:
    """Everything a reader needs to size any product, parsed once per run dir.

    deck_* are the raw QU_simparams.inp values. The solver's internal grid is
    deck+1/+1/+2 (RedefineGridCellNumber, read_input_files.F90:1003-1013);
    QU-grid outputs span internal-1 in each dimension, i.e.
    (deck_nx, deck_ny, deck_nz+1). The fire grid equals the QU horizontal grid
    (ratio always 1). NF/max_k come from fire_indexes.bin and NE/NW from
    grid.bin — never guessed. Every field beyond the QU_simparams five is
    Optional: minimal staged dirs (e.g. gate_all.sh) carry only simparams +
    fire_indexes, and consumers must degrade gracefully.
    """
    deck_nx: int
    deck_ny: int
    deck_nz: int
    dx: float
    dy: float
    nfc: int | None = None            # num_fuel_cells (fire_indexes.bin rec 0)
    max_k: int | None = None          # max fire k     (fire_indexes.bin rec 1)
    ne: int | None = None             # nz_en2atmos    (grid.bin)
    nw: int | None = None             # nz_winds       (grid.bin)
    terrain: bool | None = None       # grid.bin record count 10 (vs 5 flat)
    isfire: bool | None = None
    sim_time: int | None = None
    fire_dt: float | None = None
    firesteps_to_update: int | None = None
    cadence4: tuple[int, int, int, int] | None = None   # print lines 8/9/10/11
    fire_nz_layers: int | None = None
    flags13: tuple[int, ...] | None = None              # OUTPUT FILES block
    frm: int | None = None            # QU_fileoptions format (1=ascii,2=bin,3=both)
    staggered: int | None = None
    gen_startup: int | None = None

    def flag(self, n: int) -> int | None:
        """1-based OUTPUT FILES flag n, or None when the block is absent/short."""
        if self.flags13 is None or len(self.flags13) < n:
            return None
        return self.flags13[n - 1]


def load_dims_context(run_path: Path) -> DimsContext:
    """Build the DimsContext for one run dir. QU_simparams.inp is required;
    everything else is best-effort."""
    nx, ny, nz, dx, dy = parse_simparams(run_path / "QU_simparams.inp")
    qf = parse_quic_fire(run_path / "QUIC_fire.inp")
    fo = parse_fileoptions(run_path / "QU_fileoptions.inp")
    nfc = max_k = ne = nw = None
    terrain: bool | None = None
    out = run_path / "Output"
    fi = out / "fire_indexes.bin"
    if fi.is_file():
        try:
            recs = read_fortran_records(fi)
            if len(recs) >= 2:
                nfc = int(_record_int4(recs[0])[0])
                max_k = int(_record_int4(recs[1])[0])
        except (OSError, ValueError) as exc:
            LOGGER.warning("%s: unreadable (%s)", fi, exc)
    gb = out / "grid.bin"
    if gb.is_file():
        try:
            recs = read_fortran_records(gb)
            # Fire runs: 5 records flat / 10 terrain, the int scalars
            # nz_en2atmos and nz_winds sitting at [-3] and [-1]. No-fire runs
            # omit the fire records entirely: 2 flat / 7 terrain.
            if len(recs) in (5, 10):
                terrain = len(recs) == 10
                ne = int(_record_int4(recs[-3])[0])
                nw = int(_record_int4(recs[-1])[0])
            elif len(recs) in (2, 7):
                terrain = len(recs) == 7
            else:
                LOGGER.warning("%s: unexpected record count %d (want 5/10 fire, 2/7 no-fire)",
                               gb, len(recs))
        except (OSError, ValueError) as exc:
            LOGGER.warning("%s: unreadable (%s)", gb, exc)
    return DimsContext(
        deck_nx=nx, deck_ny=ny, deck_nz=nz, dx=dx, dy=dy,
        nfc=nfc, max_k=max_k, ne=ne, nw=nw, terrain=terrain,
        isfire=qf["isfire"], sim_time=qf["sim_time"], fire_dt=qf["fire_dt"],
        firesteps_to_update=qf["firesteps_to_update"], cadence4=qf["cadence4"],
        fire_nz_layers=qf["fire_nz_layers"], flags13=qf["flags13"],
        frm=fo["frm"], staggered=fo["staggered"], gen_startup=fo["gen_startup"],
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Run discovery
# ─────────────────────────────────────────────────────────────────────────────

# folder name = "<tag>-<project>-<runnum>", e.g. "linux-Ft_Huachuca-1"
_RUN_RE = re.compile(r"^(?P<tag>[^-]+)-(?P<project>.+)-(?P<run>\d+)$")


@dataclass(frozen=True)
class RunDir:
    path: Path
    tag: str
    project: str
    run: int

    @property
    def output(self) -> Path:
        return self.path / "Output"

    @classmethod
    def from_path(cls, p: Path) -> "RunDir | None":
        if not p.is_dir():
            return None
        m = _RUN_RE.match(p.name)
        if not m:
            return None
        return cls(p, m["tag"], m["project"], int(m["run"]))


def discover_runs(group_dir: Path) -> dict[str, list[RunDir]]:
    """Return {project_name: [RunDir, ...]} sorted by run number."""
    if not group_dir.is_dir():
        raise FileNotFoundError(group_dir)
    by_project: dict[str, list[RunDir]] = defaultdict(list)
    for child in sorted(group_dir.iterdir()):
        rd = RunDir.from_path(child)
        if rd is None:
            continue
        if not rd.output.is_dir():
            LOGGER.warning("skipping %s — no Output/ directory", child.name)
            continue
        by_project[rd.project].append(rd)
    return {k: sorted(v, key=lambda r: r.run) for k, v in by_project.items()}


def discover_side(path: Path) -> tuple[dict[str, list[RunDir]], bool]:
    """Accept either a group directory or a BARE run directory.

    A path that itself contains an ``Output/`` tree is a run directory, not a
    group — wrap it as a single-run group. Its project is taken from the
    ``<tag>-<project>-<index>`` name when it parses, else from the directory
    basename (so ``runBefore`` vs ``runAfter`` still needs the synthetic-
    project unification done by the caller for direct run-vs-run mode).
    Returns ({project: [RunDir, ...]}, is_bare).
    """
    if (path / "Output").is_dir():
        rd = RunDir.from_path(path)
        if rd is None:
            rd = RunDir(path, "run", path.name or "run", 1)
        return {rd.project: [rd]}, True
    return discover_runs(path), False


# ─────────────────────────────────────────────────────────────────────────────
#  Product registry
# ─────────────────────────────────────────────────────────────────────────────
#
# Declarative catalog of every QUIC-Fire binary output product. Flag gating:
# the QUIC_fire.inp OUTPUT FILES block (read_input_files.F90:2383-2473 /
# qf_fullbin.cuf:451-476).
#
# Filename hyphen rule: the fire family hyphenates
# before the stamp (fuels-dens-00100.bin); the wind/QU families and surfEnergy
# do NOT (qu_windu_ave00100.bin, windu00100.bin, surfEnergy00100.bin). Every
# spec carries its separator inside `prefix` verbatim and is matched with an
# anchored fullmatch regex, so prefixes can never shadow each other
# (qu_windu vs qu_windu_ave vs windu).

class ShapeKind(str, Enum):
    SPARSE_NFC = "sparse_nfc"    # 1-D length-NF fire-CA array (decode: fire_indexes.bin)
    FIRE_2D    = "fire_2d"       # (deck_nx, deck_ny)
    FIRE_3D    = "fire_3d"       # (deck_nx, deck_ny, NE | NW+1)
    QU_3D      = "qu_3d"         # (deck_nx, deck_ny, deck_nz+1)
    STATIC     = "static"        # fixed multi-record layout (grid.bin, ...)
    EVENT_LIST = "event_list"    # variable record count, fixed record layout
    STREAM_RAW = "stream_raw"    # access='stream', no record markers
    CENSUS     = "census"        # presence/size checked only, payload never parsed


class RecordRule(str, Enum):
    SINGLE         = "single"          # exactly one record per file
    TWO_MU_SIGMA   = "two_mu_sigma"    # emissions_distribution: mu then sigma
    APPEND_SETS    = "append_sets"     # one shaped record per QU output step
    APPEND_PACKED3 = "append_packed3"  # QU_velocity: u,v,w packed in ONE record per step
    APPEND_VEG     = "append_veg"      # QU_vegetation: (ustar 2-D, atten 3-D) per step
    STATIC_LIST    = "static_list"     # fixed layout keyed by spec.static_layout
    EVENT_HOMOG    = "event_homog"     # homogeneous event records (spec.event_layout)
    EVENT_PAIRED   = "event_paired"    # alternating i4 stamp / 41-real property records
    NONE           = "none"            # census-only


@dataclass(frozen=True)
class ProductSpec:
    key: str
    family: str
    prefix: str                       # filename prefix verbatim, incl. separator
    stamp: str = "i5"                 # "i5" | "none" | "i12" | "thread1"
    suffix: str = ".bin"
    subdir: str = "Output"
    shape: ShapeKind = ShapeKind.SPARSE_NFC
    dtype: str = "f4"                 # "f4" | "i4"
    records: RecordRule = RecordRule.SINGLE
    z_extent: str | None = None       # FIRE_3D: "NE" | "NW1"
    static_layout: str | None = None  # STATIC: named layout (resolved at compare)
    event_layout: str | None = None   # EVENT_HOMOG: numpy struct dtype string
    cadence: str = "FIRE_VAR"         # FIRE_VAR|INST_WINDS|EMISSIONS|AVE_WINDS|
                                      # EVERY_FIRE_STEP|ONCE|PER_QU_OUTFILE|EVENT
    expected_when: str = "presence"   # predicate name over DimsContext (see product_expected)
    metric_kind: str = "field"        # legacy_fire|legacy_fuel|legacy_plume|
                                      # legacy_wind|field|int_field|static|
                                      # event_list|census
    verdict_role: str = "info"        # "gate" | "info" | "census"
    tolerate_extra: bool = False      # CUDA-port superset quirk: present though
                                      # flag off / extra record sets = census note
    notes: str = ""


def _products(specs: list[ProductSpec]) -> dict[str, ProductSpec]:
    table: dict[str, ProductSpec] = {}
    for s in specs:
        if s.key in table:
            raise ValueError(f"duplicate product key {s.key}")
        table[s.key] = s
    return table


_S, _R = ShapeKind, RecordRule

PRODUCTS: dict[str, ProductSpec] = _products([
    # ── Group A: sparse fire-CA (NF,) real4 ──────────────────────────────────
    ProductSpec("fuels_dens", "fuel", "fuels-dens-", expected_when="flag3_or_t0",
                metric_kind="legacy_fuel", verdict_role="gate", tolerate_extra=True,
                notes="CUDA port writes it unconditionally (superset)"),
    ProductSpec("fuels_moist", "fuelstate", "fuels-moist-", expected_when="flag8"),
    ProductSpec("fire_reaction_rate", "energy", "fire-reaction_rate-", expected_when="flag2"),
    ProductSpec("fire_avg_en_to_fuels", "energy", "fire-avg_en_to_fuels-", expected_when="flag1"),
    ProductSpec("fire_max_en_to_fuels", "energy", "fire-max_en_to_fuels", stamp="none",
                expected_when="flag1", cadence="FIRE_VAR",
                notes="no stamp; status='replace' each event, never reset"),
    ProductSpec("thermalradiation", "thermal", "thermalradiation-", expected_when="flag12",
                cadence="EMISSIONS"),
    ProductSpec("thermaldose", "thermal", "thermaldose-", expected_when="flag12",
                cadence="EMISSIONS", notes="cumulative, never reset"),
    ProductSpec("airtemperature", "thermal", "airtemperature-", expected_when="flag12",
                cadence="EMISSIONS", notes="resets to 300.0 K, not 0"),
    ProductSpec("flamelength", "thermal", "flamelength-", expected_when="flag12",
                cadence="EMISSIONS"),
    ProductSpec("pm_emissions", "emissions", "pm_emissions-", expected_when="flag11_emis",
                cadence="EMISSIONS"),
    ProductSpec("co_emissions", "emissions", "co_emissions-", expected_when="flag11_emis",
                cadence="EMISSIONS"),
    ProductSpec("water_emissions", "emissions", "water_emissions-", expected_when="flag11_emis",
                cadence="EMISSIONS"),
    ProductSpec("emissions_distribution", "emissions", "emissions_distribution-",
                records=_R.TWO_MU_SIGMA, expected_when="flag11_emis", cadence="EMISSIONS",
                notes="TWO records: mu_soot then sigma_soot (outfile.F90:732-737)"),
    ProductSpec("fuels_sav", "fuelstate", "fuels_SAV", stamp="none",
                expected_when="once_isfire", cadence="ONCE"),
    ProductSpec("fuels_patch", "fuelstate", "fuels_patch", stamp="none",
                expected_when="once_isfire", cadence="ONCE"),
    ProductSpec("fuels_gap", "fuelstate", "fuels_gap", stamp="none",
                expected_when="once_isfire", cadence="ONCE"),
    ProductSpec("thick_fuel_mass", "fuelstate", "thick_fuel_mass-",
                notes="aux thickness flag, off in all known decks"),
    ProductSpec("dry_layer_thick", "fuelstate", "dry_layer_thick-",
                notes="aux thickness flag"),
    ProductSpec("fuel_distr_shift", "fuelstate", "fuel_distr_shift-",
                notes="aux thickness flag"),
    # ── Group B: gridded fire grid 2-D (deck_nx, deck_ny) ────────────────────
    ProductSpec("mburnt_integ", "fire", "mburnt_integ-", shape=_S.FIRE_2D,
                expected_when="flag9", metric_kind="legacy_fire", verdict_role="gate",
                tolerate_extra=True,
                notes="front-track distances force it on even when flag 9 = 0"),
    ProductSpec("surf_energy", "energy", "surfEnergy", shape=_S.FIRE_2D,
                expected_when="flag13", cadence="EVERY_FIRE_STEP",
                notes="NO separator; every fire step, not cursor-gated"),
    ProductSpec("groundfuelheight", "fuelstate", "groundfuelheight", stamp="none",
                shape=_S.FIRE_2D, expected_when="once_isfire", cadence="ONCE"),
    ProductSpec("totalinitialfuelheight", "fuelstate", "totalinitialfuelheight", stamp="none",
                shape=_S.FIRE_2D, expected_when="once_isfire", cadence="ONCE"),
    # ── Group C: gridded fire grid 3-D ───────────────────────────────────────
    ProductSpec("fire_energy_to_atmos", "energy", "fire-energy_to_atmos-",
                shape=_S.FIRE_3D, z_extent="NE", expected_when="flag1"),
    ProductSpec("fire_avg_en_to_atmos", "energy", "fire-avg_en_to_atmos-",
                shape=_S.FIRE_3D, z_extent="NE", expected_when="flag1",
                notes="normalized by dataSpacing, accumulator zeroed after write"),
    ProductSpec("windu", "firewinds", "windu", shape=_S.FIRE_3D, z_extent="NW1",
                expected_when="flag4", notes="NO separator (hyphenless)"),
    ProductSpec("windv", "firewinds", "windv", shape=_S.FIRE_3D, z_extent="NW1",
                expected_when="flag4"),
    ProductSpec("windw", "firewinds", "windw", shape=_S.FIRE_3D, z_extent="NW1",
                expected_when="flag4"),
    # ── Group D: QU wind grid 3-D (deck_nx, deck_ny, deck_nz+1) ──────────────
    ProductSpec("qu_windu", "quwinds", "qu_windu", shape=_S.QU_3D,
                expected_when="flag5", cadence="INST_WINDS"),
    ProductSpec("qu_windv", "quwinds", "qu_windv", shape=_S.QU_3D,
                expected_when="flag5", cadence="INST_WINDS"),
    ProductSpec("qu_windw", "quwinds", "qu_windw", shape=_S.QU_3D,
                expected_when="flag5", cadence="INST_WINDS",
                notes="terrain decks write w_cart here"),
    ProductSpec("qu_wplume", "plume", "qu_wplume", shape=_S.QU_3D,
                expected_when="flag5", cadence="INST_WINDS", metric_kind="legacy_plume"),
    ProductSpec("qu_windu_ave", "wind", "qu_windu_ave", shape=_S.QU_3D,
                expected_when="flag6", cadence="AVE_WINDS", metric_kind="legacy_wind"),
    ProductSpec("qu_windv_ave", "wind", "qu_windv_ave", shape=_S.QU_3D,
                expected_when="flag6", cadence="AVE_WINDS", metric_kind="legacy_wind"),
    ProductSpec("qu_windw_ave", "wind", "qu_windw_ave", shape=_S.QU_3D,
                expected_when="flag6", cadence="AVE_WINDS", metric_kind="legacy_wind"),
    ProductSpec("undisturbed", "quwinds", "undisturbed_", shape=_S.QU_3D,
                expected_when="flag6", cadence="AVE_WINDS",
                notes="CUDA port synthesizes constant 1.0 (no-buildings decks)"),
    ProductSpec("qu_velocity", "quvolume", "QU_velocity", stamp="none", shape=_S.QU_3D,
                records=_R.APPEND_PACKED3, expected_when="frm_bin", cadence="PER_QU_OUTFILE",
                tolerate_extra=True,
                notes="u,v,w in ONE record per QU step; x86 appends N sets, CUDA one-shot"),
    ProductSpec("qu_celltype", "quvolume", "QU_celltype", stamp="none", shape=_S.QU_3D,
                dtype="i4", records=_R.APPEND_SETS, expected_when="frm_bin",
                cadence="PER_QU_OUTFILE", metric_kind="int_field", tolerate_extra=True),
    ProductSpec("qu_undisturbed", "quvolume", "QU_undisturbed", stamp="none",
                shape=_S.CENSUS, records=_R.NONE, expected_when="frm_bin",
                cadence="PER_QU_OUTFILE", metric_kind="census", verdict_role="census",
                notes="0 bytes by contract in fire runs — the empty file IS the product"),
    ProductSpec("qu_vegetation", "quvolume", "QU_vegetation", stamp="none", shape=_S.QU_3D,
                records=_R.APPEND_VEG, cadence="PER_QU_OUTFILE", expected_when="once_isfire",
                tolerate_extra=True,
                notes="6.1.9: EVERY fire run (D-75 O1); per set: ustar (2-D) then atten (3-D); "
                      "x86 appends one set per QU_Outfile call (per wind-time step + after each "
                      "averaged-winds output), CUDA prologue + after each averaged-winds output"),
    ProductSpec("qu_staggered_velocity", "quvolume", "QU_staggered_velocity", stamp="none",
                shape=_S.CENSUS, records=_R.NONE, expected_when="never_in_fire",
                metric_kind="census", verdict_role="census",
                notes="written only when isfire==NO"),
    ProductSpec("pre_slopeflow_adjustment", "quvolume", "PreSlopeFlowAdjustment", stamp="none",
                shape=_S.STATIC, records=_R.STATIC_LIST, static_layout="pre_slopeflow",
                cadence="ONCE", metric_kind="static",
                notes="3 records uo/vo/wo, each internal (nx,ny,nz)"),
    ProductSpec("qu_startup_wind", "quvolume", "qu_StartupWind", stamp="i12",
                subdir="StartupFiles", shape=_S.STREAM_RAW, records=_R.NONE,
                expected_when="gen_startup", cadence="PER_QU_OUTFILE",
                notes="access='stream', no record markers; I0.12 unix stamp"),
    # ── Group E: statics, multi-record mixed dtype ───────────────────────────
    ProductSpec("grid", "static", "grid", stamp="none", shape=_S.STATIC,
                records=_R.STATIC_LIST, static_layout="grid", expected_when="always",
                cadence="ONCE", metric_kind="static",
                notes="5 records flat / 10 terrain (fire); 2/7 no-fire"),
    ProductSpec("qf_elevation", "static", "QF_elevation", stamp="none", shape=_S.STATIC,
                records=_R.STATIC_LIST, static_layout="qf_elevation",
                expected_when="once_isfire", cadence="ONCE", metric_kind="static",
                notes="4 records: min_elev scalar + h/dhdx/dhdy on (deck+2)^2"),
    ProductSpec("fire_indexes", "static", "fire_indexes", stamp="none", shape=_S.STATIC,
                records=_R.STATIC_LIST, static_layout="fire_indexes",
                expected_when="once_isfire", cadence="ONCE", metric_kind="static",
                notes="4 int4 records; the sparse-product decode key"),
    ProductSpec("to_slopeflow_algorithms", "static", "ToSlopeFlowAlgorithms", stamp="none",
                shape=_S.STATIC, records=_R.STATIC_LIST, static_layout="to_slopeflow",
                cadence="ONCE", metric_kind="static",
                notes="terrain+slopeflow decks only; not in CUDA port"),
    # ── Group F: variable-length event lists ─────────────────────────────────
    ProductSpec("ignite_selected", "events", "ignite_selected", stamp="none", suffix=".dat",
                shape=_S.EVENT_LIST, records=_R.EVENT_HOMOG,
                event_layout="<i4,<i4,<i4,<i4", expected_when="once_isfire",
                cadence="EVENT", metric_kind="event_list",
                notes="one 16-byte record per ignited cell: i, j, k, time"),
    ProductSpec("plume_trajectory", "events", "plume_trajectory", stamp="none",
                shape=_S.EVENT_LIST, records=_R.EVENT_HOMOG,
                event_layout="<i4,<i4," + ",".join(["<f4"] * 15) + ",<i4",
                expected_when="flag7_bin", cadence="EVENT", metric_kind="event_list",
                notes="72-byte records; RNG/order-sensitive, counts + tight byte-equal only"),
    ProductSpec("plume_mergetrajectory", "events", "plume_mergetrajectory", stamp="none",
                shape=_S.EVENT_LIST, records=_R.EVENT_HOMOG, event_layout="<i4,<i4,<i4",
                expected_when="flag7_bin", cadence="EVENT", metric_kind="event_list",
                tolerate_extra=True, notes="CUDA port header-only (0 records) by design"),
    ProductSpec("plume_removed", "events", "plume_removed", stamp="none",
                shape=_S.EVENT_LIST, records=_R.EVENT_HOMOG, event_layout="<i4,<i4,<i4",
                expected_when="flag7_bin", cadence="EVENT", metric_kind="event_list",
                tolerate_extra=True, notes="CUDA port header-only by design"),
    ProductSpec("plumes_to_outer", "events", "plumes_to_outer", stamp="none",
                shape=_S.EVENT_LIST, records=_R.EVENT_PAIRED,
                cadence="EVENT", metric_kind="event_list",
                notes="alternating records: i4 timestamp / 41-real4 property block"),
    # ── Census-only sentinels ────────────────────────────────────────────────
    ProductSpec("firebrands_traj_stub", "census", "firebrabrands_traj_", stamp="thread1",
                shape=_S.CENSUS, records=_R.NONE, expected_when="flag10",
                metric_kind="census", verdict_role="census",
                notes="typo filename preserved; opened per thread, never written (0 bytes)"),
    ProductSpec("firebrands_bin_stub", "census", "firebrands", stamp="none",
                shape=_S.CENSUS, records=_R.NONE,
                metric_kind="census", verdict_role="census",
                notes="opened when firebrands on, never written (0 bytes)"),
])

# Known non-parity Output/ files: text/CSV/log products and the checkpoint
# blob. Present-but-unmatched files outside this set are surfaced in the
# census as unknown (a new writer nobody taught the tool about).
KNOWN_NONPARITY_OUTPUTS = {
    "total_mass_burnt.csv", "total_emissions.csv", "fire_front_distance.csv",
    "output_times.txt", "timelog.log", "uofield.dat", "uosensorfield.dat",
    "QU_velocity.dat", "QU_celltype.dat", "buildout", "QU_error.dat",
    "nplumes_to_outer.dat", "plume_trajectory.csv", "plume_mergetrajectory.csv",
    "plume_removed.csv", "max_veg_height.txt", "ckpt.bin",
}

_STAMP_PATTERNS = {"i5": r"(\d{5})", "i12": r"(\d{12})", "thread1": r"(\d)"}


def _spec_pattern(spec: ProductSpec) -> re.Pattern[str]:
    core = re.escape(spec.prefix)
    if spec.stamp != "none":
        core += _STAMP_PATTERNS[spec.stamp]
    return re.compile("^" + core + re.escape(spec.suffix) + "$")


_MATCHERS: list[tuple[re.Pattern[str], str]] = [
    (_spec_pattern(s), s.key) for s in PRODUCTS.values()
]


@dataclass
class ScanResult:
    """One directory sweep of a run: product stamps, file sizes, leftovers."""
    stamps: dict[str, dict[int, str]] = field(default_factory=dict)  # key -> {stamp -> relpath}
    sizes: dict[str, int] = field(default_factory=dict)              # relpath -> bytes
    unknown: list[str] = field(default_factory=list)                 # unmatched non-text files


def scan_output(run_path: Path) -> ScanResult:
    """Single scandir pass over Output/ (and StartupFiles/ when present),
    matching every filename against the anchored per-product regexes.

    Unstamped products use stamp -1. Follows symlinks (fixture and det-mode
    group dirs are symlink farms).
    """
    res = ScanResult()
    subdirs = sorted({s.subdir for s in PRODUCTS.values()})
    for sub in subdirs:
        d = run_path / sub
        if not d.is_dir():
            continue
        try:
            entries = sorted(os.scandir(d), key=lambda e: e.name)
        except OSError as exc:
            LOGGER.warning("%s: scan failed (%s)", d, exc)
            continue
        for ent in entries:
            try:
                if not ent.is_file():
                    continue
            except OSError:
                continue
            name = ent.name
            rel = f"{sub}/{name}"
            matched = False
            for pat, key in _MATCHERS:
                if PRODUCTS[key].subdir != sub:
                    continue
                m = pat.match(name)
                if m:
                    stamp = int(m.group(1)) if pat.groups else -1
                    res.stamps.setdefault(key, {})[stamp] = rel
                    try:
                        res.sizes[rel] = ent.stat().st_size
                    except OSError:
                        pass
                    matched = True
                    break
            if not matched and sub == "Output":
                if name not in KNOWN_NONPARITY_OUTPUTS and not name.endswith(
                        (".csv", ".txt", ".log", ".dat", ".inp", ".png")):
                    res.unknown.append(name)
    return res


# ─────────────────────────────────────────────────────────────────────────────
#  Selection & control (families, presets, config file, expectedness, missing)
# ─────────────────────────────────────────────────────────────────────────────

LEGACY_FAMILIES = ("fire", "fuel", "plume", "wind")


def _family_keys() -> dict[str, list[str]]:
    fam: dict[str, list[str]] = {}
    for s in PRODUCTS.values():
        fam.setdefault(s.family, []).append(s.key)
    return fam


FAMILY_KEYS: dict[str, list[str]] = _family_keys()

PRESETS: dict[str, str] = {
    "gate": "fire,fuel",
    "legacy": "fire,fuel,plume,wind",
    "full": "all",
    "winds": "wind,plume,quwinds,firewinds",
    "emissions": "emissions,thermal",
    "statics": "static,events,census",
}


def default_jobs() -> int:
    return min(32, os.cpu_count() or 1)


def product_expected(spec: ProductSpec, d: DimsContext):
    """Whether the deck says this product should exist.

    Returns True / False when the gating flags are readable, the sentinel
    "t0" when only the stamp-0 frame is expected (fuels-dens with flag 3 off),
    and None when undeterminable (missing QUIC_fire.inp etc.) — in which case
    behavior degrades to presence-based symmetric comparison.
    """
    w = spec.expected_when
    if w == "always":
        return True
    if w == "presence":
        return None
    if w == "once_isfire":
        if d.isfire is None:
            return None
        return bool(d.isfire)
    if w == "never_in_fire":
        if d.isfire is None:
            return None
        return False if d.isfire else None
    if w == "flag3_or_t0":
        f3, f11 = d.flag(3), d.flag(11)
        if f11 == 4 or (f3 is not None and f3 != 0):
            return True
        if f3 is None:
            return None
        return "t0"   # flag 3 off: x86 still writes the t=0 frame
    if w == "flag7_bin":
        f = d.flag(7)
        return None if f is None else (f == 2)
    if w == "flag11_emis":
        f = d.flag(11)
        return None if f is None else (f not in (0, 4))
    if w == "frm_bin":
        return None if d.frm is None else d.frm in (2, 3)
    if w == "gen_startup":
        return None if d.gen_startup is None else d.gen_startup == 1
    m = re.fullmatch(r"flag(\d+)", w)
    if m:
        f = d.flag(int(m.group(1)))
        return None if f is None else (f != 0)
    return None


# Presence statuses that bear a missing-policy verdict: expected output
# absent on one/both sides, asymmetric stamp sets (crashed-run partials), or
# present-but-unparseable data.
_MISSING_BEARING = frozenset({"missing", "missing_a", "missing_b", "partial",
                              "unreadable", "error"})


def evaluate_missing(spec: ProductSpec, stamps_a: list[int], stamps_b: list[int],
                     dims_a: DimsContext, dims_b: DimsContext) -> tuple[str, dict]:
    """Classify presence symmetry of one product across a pair.

    Statuses: "ok" (symmetric, comparable), "absent" (nothing anywhere, not
    expected), "missing"/"missing_a"/"missing_b"/"partial" (verdict-bearing
    under the missing policy), "t0_only"/"extra_a"/"extra_b" (census notes —
    legitimate one-sided output such as the CUDA port's ungated fuels-dens).
    """
    sa, sb = set(stamps_a), set(stamps_b)
    ea, eb = product_expected(spec, dims_a), product_expected(spec, dims_b)
    detail = {"a_frames": len(sa), "b_frames": len(sb),
              "a_only": len(sa - sb), "b_only": len(sb - sa),
              "expected_a": ea, "expected_b": eb}
    if not sa and not sb:
        return ("missing" if (ea is True or eb is True) else "absent", detail)
    if sa and not sb:
        return ("extra_a" if eb is False else "missing_b", detail)
    if sb and not sa:
        return ("extra_b" if ea is False else "missing_a", detail)
    if sa != sb:
        if len(sa) < len(sb):
            small, e_small = sa, ea
        else:
            small, e_small = sb, eb
        if small == {0} and e_small == "t0":
            return ("t0_only", detail)
        return ("partial", detail)
    return ("ok", detail)


def missing_verdict_for(status: str, spec: ProductSpec, policy: ProductPolicy | None,
                        global_policy: str) -> str:
    """Map a presence status to a verdict under the missing policy.

    Gate products follow the policy verbatim (fail/warn/ignore); info products
    cap at WARN — an absent INFO product should never fail the gate.
    """
    if status not in _MISSING_BEARING:
        return SKIP
    pol = policy.missing_policy if (policy and policy.missing_policy) else global_policy
    role = policy.role if policy else spec.verdict_role
    if role == "gate":
        return {"fail": FAIL, "warn": WARN, "ignore": SKIP}[pol]
    return SKIP if pol == "ignore" else WARN


def filter_stamps(ts: list[int], mode: str, th: Thresholds) -> list[int]:
    """Restrict the compared stamps per --timesteps. "verdict" keeps exactly
    the frames the default verdict policy reads (late window ⊇ final)."""
    if mode == "all" or not ts:
        return ts
    if mode == "final":
        return ts[-1:]
    if mode == "verdict":
        k = max(1, th.burned_mass_late_window)
        return ts[-k:]
    if mode.startswith("last:"):
        k = max(1, int(mode.split(":", 1)[1]))
        return ts[-k:]
    if mode.startswith("every:"):
        n = max(1, int(mode.split(":", 1)[1]))
        out = list(ts[::n])
        if ts[-1] not in out:
            out.append(ts[-1])
        return out
    raise ValueError(f"bad --timesteps mode {mode!r}")


@dataclass
class Selection:
    """Resolved control state: what to compare and under which policies."""
    families: set[str]                 # family names selected (validated)
    legacy_families: set[str]          # subset of fire/fuel/plume/wind active
    product_keys: list[str]            # registry-ordered selected product keys
    policies: dict[str, ProductPolicy]
    projects: list[str] | None
    jobs: int
    missing_policy: str                # fail | warn | ignore
    json_detail: str                   # summary | full
    csv_out: Path | None
    progress: str                      # auto | none
    timesteps: str
    max_task_bytes: int
    config_thresholds: dict


def load_config(path: Path) -> dict:
    """Load a TOML (default) or JSON control file."""
    raw = path.read_bytes()
    if path.suffix.lower() == ".json" or raw.lstrip()[:1] == b"{":
        return json.loads(raw.decode("utf-8"))
    return tomllib.loads(raw.decode("utf-8"))


def _cfg_csv(v) -> str | None:
    if v is None:
        return None
    if isinstance(v, str):
        return v
    if isinstance(v, (list, tuple)):
        return ",".join(str(x) for x in v)
    raise ValueError(f"expected string or list, got {type(v).__name__}")


def resolve_selection(args, parser: argparse.ArgumentParser) -> Selection:
    """Precedence: built-in defaults → --preset → --config file → explicit CLI."""
    cfg: dict = {}
    if args.config is not None:
        try:
            cfg = load_config(args.config)
            if not isinstance(cfg, dict):
                raise ValueError("top level must be a table/object")
        except Exception as exc:
            parser.error(f"--config {args.config}: {exc}")
    sel_c = cfg.get("selection", {})
    run_c = cfg.get("run", {})
    for section, val in (("selection", sel_c), ("run", run_c)):
        if not isinstance(val, dict):
            parser.error(f"--config [{section}] must be a table")

    families_s = "fire,fuel,plume,wind"
    if args.preset is not None:
        if args.preset not in PRESETS:
            parser.error(f"unknown preset {args.preset!r} (valid: {sorted(PRESETS)})")
        families_s = PRESETS[args.preset]
    try:
        v = _cfg_csv(sel_c.get("families"))
        if v is not None:
            families_s = v
        products_s = _cfg_csv(sel_c.get("products")) or ""
        exclude_s = _cfg_csv(sel_c.get("exclude")) or ""
        projects_s = _cfg_csv(sel_c.get("projects"))
    except ValueError as exc:
        parser.error(f"--config [selection]: {exc}")
    if args.families is not None:
        families_s = args.families
    if args.products is not None:
        products_s = args.products
    if args.exclude is not None:
        exclude_s = args.exclude
    if args.projects is not None:
        projects_s = args.projects

    valid = set(FAMILY_KEYS) | {"all", "none"}
    families = {f.strip() for f in families_s.split(",") if f.strip()}
    bad = families - valid
    if bad:
        parser.error(f"unknown families: {sorted(bad)} (valid: {sorted(valid)})")
    fam_expanded = set(FAMILY_KEYS) if "all" in families else families - {"all", "none"}

    prod_globs = [g.strip() for g in products_s.split(",") if g.strip()]
    for g in prod_globs:
        if not any(fnmatch.fnmatch(s.key, g) or fnmatch.fnmatch(s.prefix, g)
                   for s in PRODUCTS.values()):
            parser.error(f"--products glob matches no product: {g!r} "
                         f"(see --list-products)")
    keys = [s.key for s in PRODUCTS.values()
            if s.family in fam_expanded
            or any(fnmatch.fnmatch(s.key, g) or fnmatch.fnmatch(s.prefix, g)
                   for g in prod_globs)]
    excl_globs = [g.strip() for g in exclude_s.split(",") if g.strip()]
    if excl_globs:
        keys = [k for k in keys
                if not any(fnmatch.fnmatch(k, g) or fnmatch.fnmatch(PRODUCTS[k].prefix, g)
                           for g in excl_globs)]

    policies = {k: ProductPolicy(role=PRODUCTS[k].verdict_role) for k in keys}
    prod_c = cfg.get("product", {})
    if not isinstance(prod_c, dict):
        parser.error("--config [product] must be a table of product tables")
    for k, over in prod_c.items():
        if k not in PRODUCTS:
            parser.error(f"--config [product.{k}]: unknown product key (see --list-products)")
        if not isinstance(over, dict):
            parser.error(f"--config [product.{k}] must be a table")
        if k not in policies:
            policies[k] = ProductPolicy(role=PRODUCTS[k].verdict_role)
            keys.append(k)   # promotion/config implies selection
        pol = policies[k]
        for fld, attr in (("role", "role"), ("metric", "metric"), ("pass", "rel_pass"),
                          ("warn", "rel_warn"), ("missing_policy", "missing_policy")):
            if fld in over:
                setattr(pol, attr, over[fld])
        if pol.role not in ("gate", "info", "census"):
            parser.error(f"--config [product.{k}]: role must be gate/info/census")
        if pol.missing_policy not in (None, "fail", "warn", "ignore"):
            parser.error(f"--config [product.{k}]: missing_policy must be fail/warn/ignore")

    legacy = set()
    if "mburnt_integ" in keys:
        legacy.add("fire")
    if "fuels_dens" in keys:
        legacy.add("fuel")
    if "qu_wplume" in keys:
        legacy.add("plume")
    if all(f"qu_wind{c}_ave" in keys for c in ("u", "v", "w")):
        legacy.add("wind")

    def _run_opt(name: str, cli_val, default, allowed: tuple | None = None):
        v = run_c.get(name, None)
        if cli_val is not None:
            v = cli_val
        if v is None:
            v = default
        if allowed is not None and v not in allowed:
            parser.error(f"{name} must be one of {allowed}, got {v!r}")
        return v

    jobs = _run_opt("jobs", args.jobs, default_jobs())
    try:
        jobs = int(jobs)
    except (TypeError, ValueError):
        parser.error(f"jobs must be an integer, got {jobs!r}")
    jobs = max(1, jobs)
    missing_policy = _run_opt("missing_policy", args.missing_policy, "fail",
                              ("fail", "warn", "ignore"))
    json_detail = _run_opt("json_detail", args.json_detail, "summary", ("summary", "full"))
    progress = _run_opt("progress", args.progress, "auto", ("auto", "none"))
    timesteps = _run_opt("timesteps", args.timesteps, "all")
    try:
        filter_stamps([0, 1, 2], timesteps, Thresholds())
    except ValueError as exc:
        parser.error(str(exc))
    max_task_bytes = _run_opt("max_task_bytes", args.max_task_bytes, 8 << 30)
    try:
        max_task_bytes = max(1 << 20, int(max_task_bytes))
    except (TypeError, ValueError):
        parser.error(f"max_task_bytes must be an integer, got {max_task_bytes!r}")
    csv_out = args.csv_out
    if csv_out is None and run_c.get("csv_out"):
        csv_out = Path(str(run_c["csv_out"]))

    th_c = cfg.get("thresholds", {})
    if not isinstance(th_c, dict):
        parser.error("--config [thresholds] must be a table")

    projects = None
    if projects_s:
        projects = [p.strip() for p in projects_s.split(",") if p.strip()]

    return Selection(
        families=fam_expanded, legacy_families=legacy, product_keys=keys,
        policies=policies, projects=projects, jobs=jobs,
        missing_policy=missing_policy, json_detail=json_detail, csv_out=csv_out,
        progress=progress, timesteps=timesteps, max_task_bytes=max_task_bytes,
        config_thresholds=th_c,
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Run abstraction (lazy-loaded per-run state)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class FireIndex:
    """Fire-CA cell index mapping loaded from fire_indexes.bin.

    The fire-CA grid stores active fuel cells as a 1-D array of length
    ``num_fuel_cells``. ``ijk[k] == (i, j, k_z)`` gives the (1-based) cell
    coordinates for the k-th 1-D entry.
    """
    num_fuel_cells: int
    max_nz: int
    cell_index: np.ndarray   # (num_fuel_cells,)        int32, 1-D global index
    ijk: np.ndarray          # (num_fuel_cells, 3)      int32, 1-based (i, j, k)

    @classmethod
    def load(cls, path: Path) -> "FireIndex":
        recs = read_fortran_records(path)
        if len(recs) != 4:
            raise ValueError(f"{path}: expected 4 records, got {len(recs)}")
        num_fuel_cells = int(_record_int4(recs[0])[0])
        max_nz = int(_record_int4(recs[1])[0])
        cell_index = _record_int4(recs[2])
        ijk_flat = _record_int4(recs[3])
        # Fortran writes (num_fuel_cells, 3) as Fortran column-major, so memory
        # layout is [i_1..i_N, j_1..j_N, k_1..k_N]. Reshape with order='F'.
        ijk = ijk_flat.reshape((num_fuel_cells, 3), order="F").copy()
        return cls(num_fuel_cells, max_nz, cell_index, ijk)

    def expand_1d_to_3d(self, arr_1d: np.ndarray, nx: int, ny: int, fill: float = 0.0) -> np.ndarray:
        """Scatter a 1-D fire-CA array (size num_fuel_cells) into a dense (nx, ny, max_nz)
        volume, with empty cells set to ``fill``. Uses (i, j, k) from self.ijk (1-based)."""
        if arr_1d.size != self.num_fuel_cells:
            raise ValueError(
                f"expand_1d_to_3d: array size {arr_1d.size} != num_fuel_cells {self.num_fuel_cells}"
            )
        out = np.full((nx, ny, self.max_nz), fill, dtype=arr_1d.dtype)
        i = self.ijk[:, 0] - 1
        j = self.ijk[:, 1] - 1
        k = self.ijk[:, 2] - 1
        # Bounds check (the writer should always be in range, but guard anyway)
        valid = (i >= 0) & (i < nx) & (j >= 0) & (j < ny) & (k >= 0) & (k < self.max_nz)
        if not valid.all():
            LOGGER.warning("expand_1d_to_3d: %d cells out of bounds, dropped", (~valid).sum())
        out[i[valid], j[valid], k[valid]] = arr_1d[valid]
        return out


@dataclass
class Run:
    """Lazy view onto a single run directory (dims context + product scan)."""
    rd: RunDir
    dims: DimsContext
    _fireidx: FireIndex | None = None
    _scan: ScanResult | None = None
    _fireidx_digest: str | None = None

    @classmethod
    def open(cls, rd: RunDir) -> "Run":
        return cls(rd=rd, dims=load_dims_context(rd.path))

    # Deck-dims conveniences (legacy names used throughout metrics/reports).
    @property
    def nx(self) -> int:
        return self.dims.deck_nx

    @property
    def ny(self) -> int:
        return self.dims.deck_ny

    @property
    def nz(self) -> int:
        return self.dims.deck_nz

    @property
    def dx(self) -> float:
        return self.dims.dx

    @property
    def dy(self) -> float:
        return self.dims.dy

    @property
    def fireidx(self) -> FireIndex:
        if self._fireidx is None:
            self._fireidx = FireIndex.load(self.rd.output / "fire_indexes.bin")
        return self._fireidx

    @property
    def fireidx_digest(self) -> str:
        """BLAKE2b digest of fire_indexes.bin — the sparse-compare precondition:
        equal digests make positional 1-D comparison of (NF,) products exact."""
        if self._fireidx_digest is None:
            self._fireidx_digest = _file_digest(self.rd.output / "fire_indexes.bin")
        return self._fireidx_digest

    @property
    def scan(self) -> ScanResult:
        if self._scan is None:
            self._scan = scan_output(self.rd.path)
        return self._scan

    def stamps(self, key: str) -> list[int]:
        """Sorted stamps present for a product key (unstamped products → [-1])."""
        return sorted(self.scan.stamps.get(key, {}))

    def product_path(self, key: str, stamp: int) -> Path:
        rel = self.scan.stamps.get(key, {}).get(stamp)
        if rel is None:
            spec = PRODUCTS[key]
            if spec.stamp == "i5":
                stamp_txt = f"{stamp:05d}"
            elif spec.stamp == "i12":
                stamp_txt = f"{stamp:012d}"
            elif spec.stamp == "thread1":
                stamp_txt = str(stamp)
            else:
                stamp_txt = ""
            rel = f"{spec.subdir}/{spec.prefix}{stamp_txt}{spec.suffix}"
        return self.rd.path / rel

    def _load_single(self, key: str, stamp: int) -> np.ndarray:
        sets = load_product(self, PRODUCTS[key], stamp)
        return sets[0][0][1]

    # ─── legacy per-quantity loaders (registry-backed) ───────────────────────

    def load_mburnt(self, t: int) -> np.ndarray:
        """Surface field, shape (deck_nx, deck_ny), integrated burned-mass percent."""
        return self._load_single("mburnt_integ", t)

    def load_fuels_dens(self, t: int) -> np.ndarray:
        """Fire-CA 1-D array (num_fuel_cells,) of remaining fuel density [kg/m^3]."""
        arr = self._load_single("fuels_dens", t)
        if arr.size != self.fireidx.num_fuel_cells:
            raise ValueError(
                f"{self.product_path('fuels_dens', t)}: expected "
                f"{self.fireidx.num_fuel_cells} reals, got {arr.size}")
        return arr

    def load_fuels_dens_dense(self, t: int) -> np.ndarray:
        """Expand fuels-dens to (nx, ny, max_nz_fire) for dense comparison."""
        return self.fireidx.expand_1d_to_3d(self.load_fuels_dens(t), self.nx, self.ny, fill=0.0)

    def load_qu_wplume(self, t: int) -> np.ndarray:
        """QU-grid plume w-component, shape (deck_nx, deck_ny, deck_nz+1)."""
        return self._load_single("qu_wplume", t)

    def load_qu_wind_ave(self, comp: str, t: int) -> np.ndarray:
        """QU-grid time-averaged wind component [m/s], shape (deck_nx, deck_ny, deck_nz+1)."""
        if comp not in ("u", "v", "w"):
            raise ValueError(f"comp must be u/v/w, got {comp!r}")
        return self._load_single(f"qu_wind{comp}_ave", t)


def resolve_shape(spec: ProductSpec, d: DimsContext) -> tuple[int, ...] | None:
    """Expected array shape of one record/component, or None when the dims
    context can't size it (missing fire_indexes/grid.bin) or the kind has no
    fixed shape (statics/events/census)."""
    if spec.shape is ShapeKind.SPARSE_NFC:
        return None if d.nfc is None else (d.nfc,)
    if spec.shape is ShapeKind.FIRE_2D:
        return (d.deck_nx, d.deck_ny)
    if spec.shape is ShapeKind.FIRE_3D:
        if spec.z_extent == "NE":
            z = d.ne
        else:  # "NW1"
            z = None if d.nw is None else d.nw + 1
        return None if z is None else (d.deck_nx, d.deck_ny, z)
    if spec.shape is ShapeKind.QU_3D:
        # The QU output extent is internal-grid-minus-1 per axis, i.e.
        # (deck_nx, deck_ny, deck_nz+1) — NOT (deck_nx-1, deck_ny-1, deck_nz-1).
        return (d.deck_nx, d.deck_ny, d.deck_nz + 1)
    return None


def _rec_array(payload: bytes, dtype: str) -> np.ndarray:
    return np.frombuffer(payload, dtype="<" + dtype)


def _shaped(arr: np.ndarray, shape: tuple[int, ...] | None, path: Path) -> np.ndarray:
    if shape is None:
        return arr
    n = int(np.prod(shape))
    if arr.size != n:
        raise ValueError(f"{path}: expected {n} values {shape}, got {arr.size}")
    if len(shape) > 1:
        # .copy() (default C order) is LOAD-BEARING for bit-exactness: numpy's
        # pairwise reductions (np.mean/np.sum) visit elements in MEMORY order,
        # and the pre-1.0 loaders did .reshape(order='F').copy() — an F-strided
        # view instead drifts rmse by ±1 ULP on production-sized grids.
        return arr.reshape(shape, order="F").copy()
    return arr


RecordSets = list[list[tuple[str, np.ndarray]]]


def load_product(run: Run, spec: ProductSpec, stamp: int) -> RecordSets:
    """Load one product file into record sets: [set][(component, array), ...].

    SINGLE → one set, one unnamed component. TWO_MU_SIGMA → one set with
    ("mu", …), ("sigma", …). APPEND_* → one set per QU output step.
    Statics/events/census are compared record-wise by their own comparators
    and never come through here.
    """
    path = run.product_path(spec.key, stamp)
    d = run.dims
    shape = resolve_shape(spec, d)

    if spec.shape is ShapeKind.STREAM_RAW:
        arr = np.fromfile(path, dtype="<" + spec.dtype)
        if arr.size % 3:
            raise ValueError(f"{path}: stream size {arr.size} not divisible by 3 (u,v,w)")
        e = arr.size // 3
        return [[(c, arr[i * e:(i + 1) * e]) for i, c in enumerate(("u", "v", "w"))]]

    if spec.records in (RecordRule.STATIC_LIST, RecordRule.EVENT_HOMOG,
                        RecordRule.EVENT_PAIRED, RecordRule.NONE):
        raise ValueError(f"{spec.key}: record rule {spec.records} has no array loader")

    recs = read_fortran_records(path)

    if spec.records is RecordRule.SINGLE:
        if len(recs) != 1:
            raise ValueError(f"{path}: expected 1 record, got {len(recs)}")
        return [[("", _shaped(_rec_array(recs[0], spec.dtype), shape, path))]]

    if spec.records is RecordRule.TWO_MU_SIGMA:
        if len(recs) != 2:
            raise ValueError(f"{path}: expected 2 records (mu, sigma), got {len(recs)}")
        return [[("mu", _shaped(_rec_array(recs[0], spec.dtype), shape, path)),
                 ("sigma", _shaped(_rec_array(recs[1], spec.dtype), shape, path))]]

    if spec.records is RecordRule.APPEND_SETS:
        if not recs:
            raise ValueError(f"{path}: no records")
        return [[("", _shaped(_rec_array(r, spec.dtype), shape, path))] for r in recs]

    if spec.records is RecordRule.APPEND_PACKED3:
        if not recs:
            raise ValueError(f"{path}: no records")
        if shape is None:
            raise ValueError(f"{path}: cannot size packed3 without dims")
        e = int(np.prod(shape))
        sets: RecordSets = []
        for r in recs:
            arr = _rec_array(r, spec.dtype)
            if arr.size != 3 * e:
                raise ValueError(f"{path}: packed3 record has {arr.size} values, expected 3*{e}")
            sets.append([(c, arr[i * e:(i + 1) * e].reshape(shape, order="F").copy())
                         for i, c in enumerate(("u", "v", "w"))])
        return sets

    if spec.records is RecordRule.APPEND_VEG:
        if not recs or len(recs) % 2:
            raise ValueError(f"{path}: expected an even record count (ustar, atten pairs), "
                             f"got {len(recs)}")
        plane = (d.deck_nx, d.deck_ny)
        vol = (d.deck_nx, d.deck_ny, d.deck_nz + 1)
        sets = []
        for i in range(0, len(recs), 2):
            sets.append([
                ("ustar", _shaped(_rec_array(recs[i], spec.dtype), plane, path)),
                ("atten", _shaped(_rec_array(recs[i + 1], spec.dtype), vol, path)),
            ])
        return sets

    raise ValueError(f"{spec.key}: unhandled record rule {spec.records}")


# ─────────────────────────────────────────────────────────────────────────────
#  Per-family metrics
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class FirespreadMetrics:
    timestep: int
    burned_mass_a: float            # ∫ mburnt over surface, in cells×percent (proportional units)
    burned_mass_b: float
    burned_mass_rel_diff: float     # |Mb - Ma| / max(Ma, Mb, eps)
    rmse: float                     # per-cell RMSE on mburnt_integ surface field
    max_abs_diff: float             # max absolute per-cell diff
    fire_iou: float                 # IoU at threshold = thresholds.fire_threshold_pct
    hausdorff_m: float              # symmetric Hausdorff between fire-front masks (meters)
    n_cells_a: int                  # cells above threshold in A
    n_cells_b: int


@dataclass
class FuelMetrics:
    timestep: int
    fuel_mass_a: float              # Σ fuels_dens (1-D array sum)
    fuel_mass_b: float
    fuel_mass_rel_diff: float
    rmse_dense: float               # per-cell RMSE on dense (nx, ny, max_nz_fire) field


@dataclass
class PlumeMetrics:
    timestep: int
    rmse: float                     # per-cell RMSE on qu_wplume
    max_w_a: float
    max_w_b: float
    mean_abs_w_a: float
    mean_abs_w_b: float


@dataclass
class WindMetrics:
    timestep: int
    rmse_u: float
    rmse_v: float
    rmse_w: float


def _safe_rel_diff(a: float, b: float, eps: float = 1e-12) -> float:
    denom = max(abs(a), abs(b), eps)
    return abs(a - b) / denom


def _fire_mask(field: np.ndarray, threshold_pct: float) -> np.ndarray:
    return field > threshold_pct


def _hausdorff_meters(mask_a: np.ndarray, mask_b: np.ndarray, dx: float, dy: float) -> float:
    """Symmetric Hausdorff distance in meters between two boolean masks.

    Returns 0.0 if both masks are empty, ``inf`` if exactly one is empty.

    Implementation: Euclidean distance transform from the complement of B gives,
    at every pixel, the distance (in pixels) to the nearest True cell of B.
    Sampled on A, the maximum is d(A→B). Symmetric Hausdorff = max(d(A→B), d(B→A)).
    Uses scipy.ndimage.distance_transform_edt with anisotropic sampling=(dx, dy)
    so the result is already in meters.
    """
    a_empty = not mask_a.any()
    b_empty = not mask_b.any()
    if a_empty and b_empty:
        return 0.0
    if a_empty or b_empty:
        return math.inf
    if not _HAVE_SCIPY:
        # Brute-force fallback over boundary pixels (slow for large fronts).
        return _hausdorff_brute(mask_a, mask_b, dx, dy)
    # distance_transform_edt computes distance from each False pixel to the
    # nearest True pixel — so we pass the complement.
    d_to_b = distance_transform_edt(~mask_b, sampling=(dx, dy))
    d_to_a = distance_transform_edt(~mask_a, sampling=(dx, dy))
    d_ab = float(d_to_b[mask_a].max())
    d_ba = float(d_to_a[mask_b].max())
    return max(d_ab, d_ba)


def _hausdorff_brute(mask_a: np.ndarray, mask_b: np.ndarray, dx: float, dy: float) -> float:
    ai, aj = np.where(mask_a)
    bi, bj = np.where(mask_b)
    if ai.size == 0 or bi.size == 0:
        return math.inf
    # O(N*M) — only used as fallback if scipy unavailable.
    da = ((ai[:, None] - bi[None, :]) * dx) ** 2 + ((aj[:, None] - bj[None, :]) * dy) ** 2
    return float(math.sqrt(max(da.min(axis=1).max(), da.min(axis=0).max())))


def compute_firespread(
    a: np.ndarray, b: np.ndarray, t: int, dx: float, dy: float, th: Thresholds
) -> FirespreadMetrics:
    """Compute firespread metrics for two mburnt_integ surface fields, shape (nx, ny)."""
    if a.shape != b.shape:
        raise ValueError(f"firespread shape mismatch: {a.shape} vs {b.shape}")
    diff = a.astype(np.float64) - b.astype(np.float64)
    rmse = float(np.sqrt(np.mean(diff * diff)))
    max_abs = float(np.max(np.abs(diff)))
    mass_a = float(a.astype(np.float64).sum())
    mass_b = float(b.astype(np.float64).sum())
    mask_a = _fire_mask(a, th.fire_threshold_pct)
    mask_b = _fire_mask(b, th.fire_threshold_pct)
    inter = int(np.logical_and(mask_a, mask_b).sum())
    union = int(np.logical_or(mask_a, mask_b).sum())
    iou = 1.0 if union == 0 else inter / union
    haus = _hausdorff_meters(mask_a, mask_b, dx, dy)
    return FirespreadMetrics(
        timestep=t,
        burned_mass_a=mass_a,
        burned_mass_b=mass_b,
        burned_mass_rel_diff=_safe_rel_diff(mass_a, mass_b),
        rmse=rmse,
        max_abs_diff=max_abs,
        fire_iou=iou,
        hausdorff_m=haus,
        n_cells_a=int(mask_a.sum()),
        n_cells_b=int(mask_b.sum()),
    )


def compute_fuel(
    a_1d: np.ndarray, b_1d: np.ndarray, a_dense: np.ndarray, b_dense: np.ndarray, t: int
) -> FuelMetrics:
    mass_a = float(a_1d.astype(np.float64).sum())
    mass_b = float(b_1d.astype(np.float64).sum())
    diff = a_dense.astype(np.float64) - b_dense.astype(np.float64)
    rmse = float(np.sqrt(np.mean(diff * diff)))
    return FuelMetrics(
        timestep=t,
        fuel_mass_a=mass_a,
        fuel_mass_b=mass_b,
        fuel_mass_rel_diff=_safe_rel_diff(mass_a, mass_b),
        rmse_dense=rmse,
    )


def compute_plume(a: np.ndarray, b: np.ndarray, t: int) -> PlumeMetrics:
    diff = a.astype(np.float64) - b.astype(np.float64)
    return PlumeMetrics(
        timestep=t,
        rmse=float(np.sqrt(np.mean(diff * diff))),
        max_w_a=float(np.max(np.abs(a))),
        max_w_b=float(np.max(np.abs(b))),
        mean_abs_w_a=float(np.mean(np.abs(a))),
        mean_abs_w_b=float(np.mean(np.abs(b))),
    )


def compute_wind(
    ua: np.ndarray, va: np.ndarray, wa: np.ndarray,
    ub: np.ndarray, vb: np.ndarray, wb: np.ndarray, t: int
) -> WindMetrics:
    def rmse(x: np.ndarray, y: np.ndarray) -> float:
        d = x.astype(np.float64) - y.astype(np.float64)
        return float(np.sqrt(np.mean(d * d)))
    return WindMetrics(
        timestep=t,
        rmse_u=rmse(ua, ub),
        rmse_v=rmse(va, vb),
        rmse_w=rmse(wa, wb),
    )


# ─── generic product metrics ─────────────────────────────────────────────────

@dataclass
class FieldMetrics:
    """Generic real-field comparison for one (stamp, component)."""
    timestep: int
    component: str                  # "" | "mu"/"sigma" | "u"/"v"/"w" | "sN:c"
    sum_a: float
    sum_b: float
    rel_diff: float                 # |Σa − Σb| / max(|Σa|, |Σb|, eps)
    rmse: float
    max_abs_diff: float
    n_diff_cells: int
    byte_equal: bool


@dataclass
class IntFieldMetrics:
    """Generic integer-field comparison (QU_celltype)."""
    timestep: int
    component: str
    n_cells: int
    n_diff_cells: int
    max_abs_diff: int
    byte_equal: bool


@dataclass
class StaticMetrics:
    """Multi-record static file comparison (grid.bin, QF_elevation.bin, ...)."""
    n_records_a: int
    n_records_b: int
    byte_equal: bool
    n_diff_records: int
    max_abs_diff: float             # worst FP diff across differing real records
    per_record: list = field(default_factory=list)  # {idx, name, byte_equal, ...}


@dataclass
class EventListMetrics:
    """Event-list comparison: counts + prefix byte equality (order-sensitive
    products are RNG-driven cross-mode; numeric equality only means anything
    under --tight same-seed determinism)."""
    n_records_a: int
    n_records_b: int
    bytes_a: int
    bytes_b: int
    byte_equal: bool
    first_diff_record: int          # -1 when the common prefix is identical


def compute_field(a: np.ndarray, b: np.ndarray, t: int, component: str = "") -> FieldMetrics:
    af = a.astype(np.float64)
    bf = b.astype(np.float64)
    diff = af - bf
    sum_a = float(af.sum())
    sum_b = float(bf.sum())
    n_diff = int(np.count_nonzero(a != b))
    return FieldMetrics(
        timestep=t, component=component, sum_a=sum_a, sum_b=sum_b,
        rel_diff=_safe_rel_diff(sum_a, sum_b),
        rmse=float(np.sqrt(np.mean(diff * diff))) if a.size else 0.0,
        max_abs_diff=float(np.max(np.abs(diff))) if a.size else 0.0,
        n_diff_cells=n_diff, byte_equal=n_diff == 0,
    )


def compute_int_field(a: np.ndarray, b: np.ndarray, t: int, component: str = "") -> IntFieldMetrics:
    n_diff = int(np.count_nonzero(a != b))
    max_abs = int(np.max(np.abs(a.astype(np.int64) - b.astype(np.int64)))) if a.size else 0
    return IntFieldMetrics(
        timestep=t, component=component, n_cells=int(a.size),
        n_diff_cells=n_diff, max_abs_diff=max_abs, byte_equal=n_diff == 0,
    )


@dataclass
class ProductSummary:
    """Everything one (pair, product) comparison produced."""
    key: str
    kind: str                          # spec.metric_kind
    status: str = "ok"                 # presence status (evaluate_missing) or
                                       # "unreadable"/"error"
    presence: dict = field(default_factory=dict)
    frames_compared: int = 0
    frames_byte_equal: int = 0
    sets_a: int | None = None          # append-set products: record sets seen
    sets_b: int | None = None
    verdict: str = INFO
    series: list = field(default_factory=list)      # Field/IntField metrics
    static: StaticMetrics | None = None
    events: EventListMetrics | None = None
    data_errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


_STATIC_LAYOUT_NAMES: dict[str, dict[int, list[tuple[str, str]]]] = {
    # static_layout -> {record count -> [(record name, dtype), ...]}
    "grid": {
        5: [("z", "f4"), ("zm", "f4"), ("nz_en2atmos", "i4"),
            ("z_en2atmos", "f4"), ("nz_winds", "i4")],
        10: [("z", "f4"), ("zm", "f4"), ("sigma", "f4"), ("sigmam", "f4"),
             ("z_tot_topo", "f4"), ("zm_topo", "f4"), ("cellvol_mult", "f4"),
             ("nz_en2atmos", "i4"), ("z_en2atmos", "f4"), ("nz_winds", "i4")],
        2: [("z", "f4"), ("zm", "f4")],
        7: [("z", "f4"), ("zm", "f4"), ("sigma", "f4"), ("sigmam", "f4"),
            ("z_tot_topo", "f4"), ("zm_topo", "f4"), ("cellvol_mult", "f4")],
    },
    "qf_elevation": {
        4: [("min_elev", "f4"), ("h", "f4"), ("dhdx", "f4"), ("dhdy", "f4")],
    },
    "fire_indexes": {
        4: [("num_fuel_cells", "i4"), ("max_k", "i4"),
            ("cell_index", "i4"), ("ijk", "i4")],
    },
    "to_slopeflow": {
        7: [("nx", "i4"), ("ny", "i4"), ("nz", "i4"), ("dx", "f4"), ("dy", "f4"),
            ("h", "f4"), ("zm_topo", "f4")],
    },
    "pre_slopeflow": {
        3: [("uo", "f4"), ("vo", "f4"), ("wo", "f4")],
    },
}


def _static_record_names(spec: ProductSpec, nrec: int) -> list[tuple[str, str]]:
    table = _STATIC_LAYOUT_NAMES.get(spec.static_layout or "", {})
    names = table.get(nrec)
    if names is not None:
        return names
    return [(f"rec{i}", spec.dtype) for i in range(nrec)]


def compare_static(path_a: Path, path_b: Path, spec: ProductSpec) -> StaticMetrics:
    ra = read_fortran_records(path_a)
    rb = read_fortran_records(path_b)
    names = _static_record_names(spec, len(ra))
    n = min(len(ra), len(rb))
    per: list[dict] = []
    n_diff_records = 0
    max_abs = 0.0
    for i in range(n):
        name, dt = names[i] if i < len(names) else (f"rec{i}", spec.dtype)
        eq = ra[i] == rb[i]
        entry: dict = {"idx": i, "name": name, "byte_equal": eq}
        if not eq:
            n_diff_records += 1
            if len(ra[i]) == len(rb[i]):
                if dt == "i4":
                    ia = _record_int4(ra[i]).astype(np.int64)
                    ib = _record_int4(rb[i]).astype(np.int64)
                    entry["n_diff"] = int(np.count_nonzero(ia != ib))
                    entry["max_abs_diff"] = int(np.max(np.abs(ia - ib))) if ia.size else 0
                else:
                    fa = _record_real4(ra[i]).astype(np.float64)
                    fb = _record_real4(rb[i]).astype(np.float64)
                    d = float(np.max(np.abs(fa - fb))) if fa.size else 0.0
                    entry["max_abs_diff"] = d
                    max_abs = max(max_abs, d)
            else:
                entry["size_a"] = len(ra[i])
                entry["size_b"] = len(rb[i])
        per.append(entry)
    return StaticMetrics(
        n_records_a=len(ra), n_records_b=len(rb),
        byte_equal=(len(ra) == len(rb) and n_diff_records == 0),
        n_diff_records=n_diff_records, max_abs_diff=max_abs, per_record=per,
    )


def compare_events(path_a: Path, path_b: Path, spec: ProductSpec) -> EventListMetrics:
    ra = read_fortran_records(path_a)
    rb = read_fortran_records(path_b)
    if spec.records is RecordRule.EVENT_PAIRED:
        for name, recs in (("a", ra), ("b", rb)):
            if len(recs) % 2:
                raise ValueError(f"{spec.key} side {name}: odd record count "
                                 f"{len(recs)} (expected stamp/property pairs)")
        na, nb = len(ra) // 2, len(rb) // 2
    else:
        na, nb = len(ra), len(rb)
    byte_equal = ra == rb
    first_diff = -1
    if not byte_equal:
        first_diff = min(len(ra), len(rb))
        for i, (x, y) in enumerate(zip(ra, rb)):
            if x != y:
                first_diff = i
                break
    return EventListMetrics(
        n_records_a=na, n_records_b=nb,
        bytes_a=path_a.stat().st_size, bytes_b=path_b.stat().st_size,
        byte_equal=byte_equal, first_diff_record=first_diff,
    )


def product_verdict(summ: ProductSummary, pol: ProductPolicy) -> str:
    """Generic product verdict: INFO unless the policy promotes it to gate."""
    if pol.role == "census":
        return SKIP
    if pol.role != "gate":
        return INFO
    if summ.data_errors:
        # a gate product with frames that could not be compared has no verdict
        return ERROR
    if pol.metric == "byte_equal":
        if summ.static is not None:
            return PASS if summ.static.byte_equal else FAIL
        if summ.events is not None:
            return PASS if summ.events.byte_equal else FAIL
        if summ.frames_compared == 0:
            return SKIP
        return PASS if summ.frames_byte_equal == summ.frames_compared else FAIL
    if not summ.series:
        return SKIP
    attr = {"rel_sum_final": "rel_diff", "rel_sum_worst": "rel_diff",
            "max_abs_diff_worst": "max_abs_diff", "rmse_worst": "rmse"}.get(pol.metric)
    if attr is None:
        LOGGER.warning("product %s: unknown gate metric %r", summ.key, pol.metric)
        return INFO
    series = summ.series
    if pol.metric == "rel_sum_final":
        last_t = series[-1].timestep
        vals = [float(getattr(m, attr, 0.0)) for m in series if m.timestep == last_t]
    else:
        vals = [float(getattr(m, attr, 0.0)) for m in series]
    v = max(vals) if vals else 0.0
    if pol.rel_pass is None:
        return INFO
    if v <= pol.rel_pass:
        return PASS
    if pol.rel_warn is not None and v <= pol.rel_warn:
        return WARN
    return FAIL


def product_shell(run_a: Run, run_b: Run, spec: ProductSpec,
                  sel: Selection, th: Thresholds) -> tuple[ProductSummary | None, list[int]]:
    """Parent-side half of one (pair, product) comparison: presence status and
    the cheap non-frame kinds (census/static/event) computed here; for
    field/int_field kinds, returns the stamp list for the worker tasks.
    Returns (None, []) when the product is neither present nor expected."""
    key = spec.key
    status, detail = evaluate_missing(spec, run_a.stamps(key), run_b.stamps(key),
                                      run_a.dims, run_b.dims)
    if status == "absent":
        return None, []
    summ = ProductSummary(key=key, kind=spec.metric_kind, status=status, presence=detail)
    if status in ("extra_a", "extra_b", "t0_only"):
        summ.notes.append(
            f"presence: {status}"
            + (" (known CUDA-port superset)" if spec.tolerate_extra else "")
        )
    common = sorted(set(run_a.stamps(key)) & set(run_b.stamps(key)))
    stamps = filter_stamps(common, sel.timesteps, th)

    if spec.metric_kind == "census":
        for t in common:
            rel_a = run_a.scan.stamps[key][t]
            rel_b = run_b.scan.stamps[key][t]
            sz_a = run_a.scan.sizes.get(rel_a, -1)
            sz_b = run_b.scan.sizes.get(rel_b, -1)
            summ.frames_compared += 1
            if key in ("qu_undisturbed", "firebrands_traj_stub", "firebrands_bin_stub"):
                if sz_a == 0 and sz_b == 0:
                    summ.frames_byte_equal += 1
                else:
                    summ.notes.append(f"t={t}: expected 0 bytes by contract, "
                                      f"got a={sz_a} b={sz_b}")
            elif sz_a == sz_b:
                summ.frames_byte_equal += 1
            else:
                summ.notes.append(f"t={t}: size a={sz_a} b={sz_b}")

    elif spec.metric_kind == "static":
        for t in common:
            try:
                summ.static = compare_static(run_a.product_path(key, t),
                                             run_b.product_path(key, t), spec)
                summ.frames_compared += 1
                if summ.static.byte_equal:
                    summ.frames_byte_equal += 1
                if summ.static.n_records_a != summ.static.n_records_b:
                    summ.notes.append(f"record count a={summ.static.n_records_a} "
                                      f"b={summ.static.n_records_b}")
            except Exception as exc:
                summ.data_errors.append(f"t={t}: {exc}")

    elif spec.metric_kind == "event_list":
        for t in common:
            try:
                summ.events = compare_events(run_a.product_path(key, t),
                                             run_b.product_path(key, t), spec)
                summ.frames_compared += 1
                if summ.events.byte_equal:
                    summ.frames_byte_equal += 1
                if summ.events.n_records_a != summ.events.n_records_b:
                    summ.notes.append(
                        f"record count a={summ.events.n_records_a} "
                        f"b={summ.events.n_records_b}"
                        + (" (known CUDA header-only)" if spec.tolerate_extra else "")
                    )
            except Exception as exc:
                summ.data_errors.append(f"t={t}: {exc}")

    else:  # field / int_field — frames farmed out to worker tasks
        if spec.shape is ShapeKind.SPARSE_NFC:
            try:
                if run_a.fireidx_digest != run_b.fireidx_digest:
                    summ.notes.append("indexes-differ: fire_indexes.bin mismatch — "
                                      "sparse positional compare skipped")
                    stamps = []
            except OSError as exc:
                summ.data_errors.append(f"fire_indexes.bin: {exc}")
                stamps = []
        return summ, stamps

    return summ, []


# ─────────────────────────────────────────────────────────────────────────────
#  Per-family verdicts
# ─────────────────────────────────────────────────────────────────────────────

def verdict_burned_mass(rel_diff: float, th: Thresholds) -> str:
    if rel_diff <= th.burned_mass_rel_pass:
        return PASS
    if rel_diff <= th.burned_mass_rel_warn:
        return WARN
    return FAIL


def verdict_fuel_mass(rel_diff: float, th: Thresholds) -> str:
    if rel_diff <= th.fuel_mass_rel_pass:
        return PASS
    if rel_diff <= th.fuel_mass_rel_warn:
        return WARN
    return FAIL


def verdict_iou(iou: float, th: Thresholds) -> str:
    if iou >= th.fire_iou_pass:
        return PASS
    if iou >= th.fire_iou_warn:
        return WARN
    return FAIL


def verdict_hausdorff(h_m: float, dx: float, th: Thresholds) -> str:
    if not math.isfinite(h_m):
        return FAIL
    if h_m <= th.hausdorff_pass_dx_mult * dx:
        return PASS
    if h_m <= th.hausdorff_warn_dx_mult * dx:
        return WARN
    return FAIL


# ─────────────────────────────────────────────────────────────────────────────
#  Pair-level comparison
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class PairResult:
    """Comparison of one (run_a, run_b) pair across all common timesteps."""
    project: str
    run_a: str
    run_b: str
    pair_kind: str                            # "intra-A" | "intra-B" | "cross"
    firespread: list[FirespreadMetrics] = field(default_factory=list)
    fuel: list[FuelMetrics] = field(default_factory=list)
    plume: list[PlumeMetrics] = field(default_factory=list)
    wind: list[WindMetrics] = field(default_factory=list)

    # Worst-over-time verdicts
    burned_mass_verdict: str = SKIP
    fuel_mass_verdict: str = SKIP
    fire_iou_verdict: str = SKIP
    hausdorff_verdict: str = SKIP
    pair_verdict: str = SKIP                  # the two mass-conservation verdicts

    # Presence bookkeeping: non-"ok" statuses per product key, and the
    # worst policy verdict they carry. SKIP (rank 0) leaves pair_verdict
    # untouched, so fully symmetric output adds nothing to it.
    missing: dict[str, dict] = field(default_factory=dict)
    missing_verdict: str = SKIP

    # Non-legacy product results (registry-driven), and the worst verdict among
    # products a --config promoted to gate role (SKIP when none promoted).
    products: dict[str, ProductSummary] = field(default_factory=dict)
    product_gate_verdict: str = SKIP

    # Legacy family -> reasons its comparison is incomplete: a task that
    # raised, a frame that could not be read, a planned timestep with no
    # result. A fire or fuel entry makes that family's verdicts ERROR.
    errors: dict[str, list[str]] = field(default_factory=dict)

    def finalize(self, dx: float, th: Thresholds) -> None:
        # Verdict-bearing metrics: which timesteps to look at?
        # In default (cross-mode) policy, only end-of-sim mass conservation
        # promotes a verdict — early-timestep RNG-driven ignition spread is
        # not a regression. In --tight, every timestep counts.
        if self.firespread:
            if th.final_timestep_only:
                # Burned-mass: take the worst over the last N timesteps
                # so a single transient blip doesn't promote, but a
                # sustained late-time over/under-burn does.
                window = max(1, th.burned_mass_late_window)
                late_fs = self.firespread[-window:]
                self.burned_mass_verdict = worst(
                    verdict_burned_mass(m.burned_mass_rel_diff, th) for m in late_fs
                )
            else:
                self.burned_mass_verdict = worst(
                    verdict_burned_mass(m.burned_mass_rel_diff, th) for m in self.firespread
                )
            # IoU / Hausdorff verdicts are computed for reporting in either
            # mode, but in default policy they are info-only (see below).
            self.fire_iou_verdict = worst(verdict_iou(m.fire_iou, th) for m in self.firespread)
            self.hausdorff_verdict = worst(
                verdict_hausdorff(m.hausdorff_m, dx, th) for m in self.firespread
            )
        if self.fuel:
            if th.final_timestep_only:
                # Final timestep is the gold-standard mass-conservation signal.
                final_fu = self.fuel[-1]
                self.fuel_mass_verdict = verdict_fuel_mass(
                    final_fu.fuel_mass_rel_diff, th
                )
            else:
                self.fuel_mass_verdict = worst(
                    verdict_fuel_mass(m.fuel_mass_rel_diff, th) for m in self.fuel
                )
        # An incomplete series has no verdict: the late window or the final
        # frame would be read from whatever timesteps happened to survive.
        if self.errors.get("fire"):
            self.burned_mass_verdict = ERROR
            self.fire_iou_verdict = ERROR
            self.hausdorff_verdict = ERROR
        if self.errors.get("fuel"):
            self.fuel_mass_verdict = ERROR
        # Pair verdict: mass-conservation always counts. Spatial (IoU,
        # Hausdorff) only promotes the verdict in --tight mode — in
        # default cross-mode they're reported alongside but RNG-driven
        # spatial divergence is expected.
        bm_v = self.burned_mass_verdict
        # When fuel-mass PASS, cap a burned-mass FAIL at WARN: the cumulative
        # integral matches, so any burned-mass FAIL is a temporal-schedule
        # divergence (e.g., faster early spread that converges by end-of-sim)
        # rather than a mass-conservation regression. Disabled in --tight.
        if (th.cap_burned_mass_when_fuel_mass_pass
                and bm_v == FAIL
                and self.fuel_mass_verdict == PASS):
            bm_v = WARN
        promoting = [bm_v, self.fuel_mass_verdict, self.missing_verdict,
                     self.product_gate_verdict]
        if th.spatial_promotes_verdict:
            promoting += [self.fire_iou_verdict, self.hausdorff_verdict]
        self.pair_verdict = worst(promoting)


# ─────────────────────────────────────────────────────────────────────────────
#  Pair planning (parent) + stamp-major task model (workers)
# ─────────────────────────────────────────────────────────────────────────────
#
# Execution is stamp-major: one task covers ALL runs and ALL pairs of a
# (project, unit, stamp-chunk). Each file is read once per task and each
# distinct file content is parsed once (digest grouping). Every per-frame
# metric remains a pure function of the two files' bytes, computed with the
# same numpy expressions as the serial v0 code — so --jobs N output is
# byte-identical to --jobs 1.

_LEGACY_KINDS = ("legacy_fire", "legacy_fuel", "legacy_plume", "legacy_wind")
_LEGACY_UNIT_KEY = {"fire": "mburnt_integ", "fuel": "fuels_dens",
                    "plume": "qu_wplume", "wind": "qu_windu_ave"}
_LEGACY_ATTR = {"fire": "firespread", "fuel": "fuel", "plume": "plume", "wind": "wind"}
_TASK_TARGET_BYTES = 128 << 20


@dataclass
class PairPlan:
    """Parent-side plan for one run pair: presence statuses, non-frame product
    summaries (already computed), and the stamp lists to farm out."""
    ia: int
    ib: int
    kind: str
    legacy_stamps: dict[str, tuple[int, ...]] = field(default_factory=dict)
    product_stamps: dict[str, tuple[int, ...]] = field(default_factory=dict)
    summaries: dict[str, ProductSummary] = field(default_factory=dict)
    missing: dict[str, dict] = field(default_factory=dict)
    missing_verdict: str = SKIP


@dataclass
class ProjectPlan:
    project: str
    runs: list[Run]                # a-runs then b-runs
    n_a: int
    pair_plans: list[PairPlan] = field(default_factory=list)


def plan_project(project: str, runs_a: list[Run], runs_b: list[Run],
                 sel: Selection, th: Thresholds) -> ProjectPlan:
    runs = list(runs_a) + list(runs_b)
    n_a = len(runs_a)
    pplan = ProjectPlan(project=project, runs=runs, n_a=n_a)

    generic_keys = [k for k in sel.product_keys
                    if PRODUCTS[k].metric_kind not in _LEGACY_KINDS]

    def _mk(ia: int, ib: int, kind: str) -> PairPlan:
        plan = PairPlan(ia=ia, ib=ib, kind=kind)
        ra, rb = runs[ia], runs[ib]
        for fam in ("fire", "fuel", "plume", "wind"):
            if fam not in sel.legacy_families:
                continue
            key = _LEGACY_UNIT_KEY[fam]
            spec = PRODUCTS[key]
            status, detail = evaluate_missing(spec, ra.stamps(key), rb.stamps(key),
                                              ra.dims, rb.dims)
            if status != "ok":
                plan.missing[key] = {"status": status, **detail}
            mv = missing_verdict_for(status, spec, sel.policies.get(key),
                                     sel.missing_policy)
            plan.missing_verdict = worst([plan.missing_verdict, mv])
            common = sorted(set(ra.stamps(key)) & set(rb.stamps(key)))
            plan.legacy_stamps[fam] = tuple(filter_stamps(common, sel.timesteps, th))
        for key in generic_keys:
            spec = PRODUCTS[key]
            try:
                summ, stamps = product_shell(ra, rb, spec, sel, th)
            except Exception as exc:
                LOGGER.warning("%s vs %s: product %s failed (%s)",
                               ra.rd.path.name, rb.rd.path.name, key, exc)
                summ = ProductSummary(key=key, kind=spec.metric_kind, status="error")
                summ.data_errors.append(str(exc))
                stamps = []
            if summ is None:
                continue
            plan.summaries[key] = summ
            if stamps:
                plan.product_stamps[key] = tuple(stamps)
        return plan

    for ia, ib in combinations(range(n_a), 2):
        pplan.pair_plans.append(_mk(ia, ib, "intra-A"))
    for ia, ib in combinations(range(n_a, len(runs)), 2):
        pplan.pair_plans.append(_mk(ia, ib, "intra-B"))
    for ia in range(n_a):
        for ib in range(n_a, len(runs)):
            pplan.pair_plans.append(_mk(ia, ib, "cross"))
    return pplan


@dataclass(frozen=True)
class Task:
    idx: int
    project: str
    unit: str                                  # "legacy:<fam>" | "product:<key>"
    stamps: tuple[int, ...]                    # this chunk's stamps (ascending)
    run_paths: tuple[str, ...]                 # all project runs, a-side first
    pair_ids: tuple[tuple[int, int], ...]
    pair_stamp_sets: tuple[tuple[int, ...], ...]   # full unit stamps per pair
    dx: float
    dy: float
    th: Thresholds


@dataclass
class TaskOutput:
    idx: int
    pair_metrics: dict = field(default_factory=dict)   # pid -> [metric, ...]
    pair_frames: dict = field(default_factory=dict)    # pid -> [(stamp, eq), ...]
    pair_sets: dict = field(default_factory=dict)      # pid -> (sets_a, sets_b)
    pair_notes: dict = field(default_factory=dict)     # pid -> [str, ...]
    pair_errors: dict = field(default_factory=dict)    # pid -> [str, ...]


# Per-worker-process run cache (fork-safe module globals). A task touches at
# most the runs of one project; FireIndex payloads are the heavy part, so keep
# a small LRU.
_WORKER_RUNS: dict[str, Run] = {}
_WORKER_LRU: list[str] = []


def _get_run(path_s: str) -> Run:
    run = _WORKER_RUNS.get(path_s)
    if run is None:
        p = Path(path_s)
        rd = RunDir.from_path(p) or RunDir(p, "", p.name, 0)
        run = Run.open(rd)
        _WORKER_RUNS[path_s] = run
        _WORKER_LRU.append(path_s)
        while len(_WORKER_LRU) > 8:
            old = _WORKER_LRU.pop(0)
            if old != path_s:
                _WORKER_RUNS.pop(old, None)
    return run


def _file_digest(path: Path) -> str:
    h = hashlib.blake2b(digest_size=16)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _content_groups(paths: dict[int, Path]) -> dict[int, int]:
    """Map run index -> representative run index of its file-content group.

    Same inode → same content (symlink farms, self-compares) without reading;
    otherwise group by size, then BLAKE2b digest within same-size sets. The
    representative is the smallest member index — deterministic regardless of
    completion order.
    """
    by_inode: dict[tuple, list[int]] = {}
    for i in sorted(paths):
        st = os.stat(paths[i])
        by_inode.setdefault((st.st_dev, st.st_ino, st.st_size), []).append(i)
    inodes = list(by_inode.items())
    if len(inodes) == 1:
        members = inodes[0][1]
        return {m: members[0] for m in members}
    by_size: dict[int, list[tuple]] = {}
    for (dev, ino, size), members in inodes:
        by_size.setdefault(size, []).append((dev, ino, members))
    group_of: dict[int, int] = {}
    for size, inode_list in by_size.items():
        if len(inode_list) == 1:
            members = inode_list[0][2]
            rep = min(members)
            for m in members:
                group_of[m] = rep
            continue
        by_digest: dict[str, list[int]] = {}
        for _dev, _ino, members in inode_list:
            d = _file_digest(paths[members[0]])
            by_digest.setdefault(d, []).extend(members)
        for members in by_digest.values():
            rep = min(members)
            for m in members:
                group_of[m] = rep
    return group_of


def _firespread_from_cache(a: np.ndarray, b: np.ndarray, t: int, dx: float, dy: float,
                           th: Thresholds, mask_a: np.ndarray, mask_b: np.ndarray,
                           edt_a: np.ndarray | None, edt_b: np.ndarray | None
                           ) -> FirespreadMetrics:
    """compute_firespread with the masks/EDT planes supplied from the per-stamp
    cache. Identical arithmetic and operation order — the EDT of a mask is a
    pure function of the mask, so reusing the plane across pairs cannot change
    any value."""
    diff = a.astype(np.float64) - b.astype(np.float64)
    rmse = float(np.sqrt(np.mean(diff * diff)))
    max_abs = float(np.max(np.abs(diff)))
    mass_a = float(a.astype(np.float64).sum())
    mass_b = float(b.astype(np.float64).sum())
    inter = int(np.logical_and(mask_a, mask_b).sum())
    union = int(np.logical_or(mask_a, mask_b).sum())
    iou = 1.0 if union == 0 else inter / union
    a_empty = not mask_a.any()
    b_empty = not mask_b.any()
    if a_empty and b_empty:
        haus = 0.0
    elif a_empty or b_empty:
        haus = math.inf
    elif not _HAVE_SCIPY or edt_a is None or edt_b is None:
        haus = _hausdorff_brute(mask_a, mask_b, dx, dy)
    else:
        haus = max(float(edt_b[mask_a].max()), float(edt_a[mask_b].max()))
    return FirespreadMetrics(
        timestep=t, burned_mass_a=mass_a, burned_mass_b=mass_b,
        burned_mass_rel_diff=_safe_rel_diff(mass_a, mass_b),
        rmse=rmse, max_abs_diff=max_abs, fire_iou=iou, hausdorff_m=haus,
        n_cells_a=int(mask_a.sum()), n_cells_b=int(mask_b.sum()),
    )


def _legacy_stamp(fam: str, runs: dict[int, Run], t: int, task: Task,
                  pair_sets: list[set[int]], out: TaskOutput) -> None:
    """Compute one legacy family at one stamp for every pair that planned it.
    A planned (pair, stamp) that ends without a metric is recorded in
    pair_errors with the reasons seen (a skipped frame is never silent: the
    verdict windows read the last timesteps of the series)."""
    reasons: list[str] = []
    _legacy_stamp_compute(fam, runs, t, task, pair_sets, out, reasons)
    for pid, sset in zip(task.pair_ids, pair_sets):
        if t not in sset:
            continue
        ms = out.pair_metrics.get(pid)
        if ms and ms[-1].timestep == t:
            continue
        why = "; ".join(reasons) if reasons else "no result"
        out.pair_errors.setdefault(pid, []).append(f"t={t}: {why}")


def _legacy_stamp_compute(fam: str, runs: dict[int, Run], t: int, task: Task,
                          pair_sets: list[set[int]], out: TaskOutput,
                          reasons: list[str]) -> None:
    key = _LEGACY_UNIT_KEY[fam]
    present = {i: r for i, r in runs.items() if t in r.scan.stamps.get(key, {})}
    if len(present) < 2:
        return

    if fam == "wind":
        comp_group: dict[str, dict[int, int]] = {}
        comp_arr: dict[tuple[str, int], np.ndarray] = {}
        failed: set[int] = set()
        for c in ("u", "v", "w"):
            ckey = f"qu_wind{c}_ave"
            cpresent = {i: r for i, r in present.items()
                        if t in r.scan.stamps.get(ckey, {})}
            paths = {i: r.product_path(ckey, t) for i, r in cpresent.items()}
            try:
                comp_group[c] = _content_groups(paths) if paths else {}
            except OSError as exc:
                LOGGER.warning("wind t=%d: stat failed (%s)", t, exc)
                reasons.append(f"qu_wind{c}_ave: stat failed ({exc})")
                comp_group[c] = {}
            for rep in set(comp_group[c].values()):
                try:
                    comp_arr[(c, rep)] = runs[rep].load_qu_wind_ave(c, t)
                except Exception as exc:
                    LOGGER.warning("%s: qu_wind%s_ave t=%d skipped (%s)",
                                   runs[rep].rd.path.name, c, t, exc)
                    reasons.append(f"{runs[rep].rd.path.name}: qu_wind{c}_ave unreadable ({exc})")
                    failed.update(i for i, g in comp_group[c].items() if g == rep)
        rms_cache: dict[tuple[str, int, int], float] = {}

        def _rms_c(c: str, ga: int, gb: int) -> float:
            if ga == gb:
                return 0.0
            k = (c, ga, gb) if ga < gb else (c, gb, ga)
            v = rms_cache.get(k)
            if v is None:
                x = comp_arr[(c, ga)].astype(np.float64) - comp_arr[(c, gb)].astype(np.float64)
                v = float(np.sqrt(np.mean(x * x)))
                rms_cache[k] = v
            return v

        for pid, sset in zip(task.pair_ids, pair_sets):
            ia, ib = pid
            if t not in sset or ia not in present or ib not in present:
                continue
            if ia in failed or ib in failed:
                continue
            try:
                m = WindMetrics(
                    timestep=t,
                    rmse_u=_rms_c("u", comp_group["u"][ia], comp_group["u"][ib]),
                    rmse_v=_rms_c("v", comp_group["v"][ia], comp_group["v"][ib]),
                    rmse_w=_rms_c("w", comp_group["w"][ia], comp_group["w"][ib]),
                )
            except KeyError as exc:
                reasons.append(f"wind component file missing ({exc})")
                continue
            out.pair_metrics.setdefault(pid, []).append(m)
        return

    paths = {i: r.product_path(key, t) for i, r in present.items()}
    try:
        group_of = _content_groups(paths)
    except OSError as exc:
        LOGGER.warning("%s t=%d: stat failed (%s)", key, t, exc)
        reasons.append(f"{key}: stat failed ({exc})")
        return
    arr_cache: dict[int, np.ndarray] = {}
    bad_groups: set[int] = set()

    def _arr(rep: int) -> np.ndarray | None:
        if rep in bad_groups:
            return None
        a = arr_cache.get(rep)
        if a is None:
            try:
                if fam == "fire":
                    a = runs[rep].load_mburnt(t)
                elif fam == "fuel":
                    a = runs[rep].load_fuels_dens(t)
                else:
                    a = runs[rep].load_qu_wplume(t)
            except Exception as exc:
                LOGGER.warning("%s: %s t=%d skipped (%s)",
                               runs[rep].rd.path.name, key, t, exc)
                reasons.append(f"{runs[rep].rd.path.name}: {key} unreadable ({exc})")
                bad_groups.add(rep)
                return None
            arr_cache[rep] = a
        return a

    if fam == "fire":
        same_cache: dict[int, FirespreadMetrics] = {}
        mask_cache: dict[int, np.ndarray] = {}
        edt_cache: dict[int, np.ndarray | None] = {}

        def _mask_edt(g: int, dx: float, dy: float):
            if g not in mask_cache:
                mask_cache[g] = _fire_mask(arr_cache[g], task.th.fire_threshold_pct)
            if g not in edt_cache:
                if _HAVE_SCIPY and mask_cache[g].any():
                    edt_cache[g] = distance_transform_edt(~mask_cache[g], sampling=(dx, dy))
                else:
                    edt_cache[g] = None
            return mask_cache[g], edt_cache[g]

        for pid, sset in zip(task.pair_ids, pair_sets):
            ia, ib = pid
            if t not in sset or ia not in group_of or ib not in group_of:
                continue
            ga, gb = group_of[ia], group_of[ib]
            if ga == gb:
                m = same_cache.get(ga)
                if m is None:
                    a = _arr(ga)
                    if a is None:
                        continue
                    m = compute_firespread(a, a, t, task.dx, task.dy, task.th)
                    same_cache[ga] = m
            else:
                a, b = _arr(ga), _arr(gb)
                if a is None or b is None:
                    continue
                ma, ea = _mask_edt(ga, task.dx, task.dy)
                mb, eb = _mask_edt(gb, task.dx, task.dy)
                m = _firespread_from_cache(a, b, t, task.dx, task.dy, task.th,
                                           ma, mb, ea, eb)
            out.pair_metrics.setdefault(pid, []).append(m)

    elif fam == "fuel":
        dense_cache: dict[int, np.ndarray | None] = {}
        idx_digest: dict[int, str | None] = {}
        same_cache: dict[tuple[int, str], FuelMetrics] = {}

        def _dense(i: int) -> np.ndarray | None:
            if i not in dense_cache:
                a = _arr(group_of[i])
                if a is None:
                    dense_cache[i] = None
                else:
                    try:
                        dense_cache[i] = runs[i].fireidx.expand_1d_to_3d(
                            a, runs[i].nx, runs[i].ny, fill=0.0)
                    except Exception as exc:
                        LOGGER.warning("%s: fuels_dens t=%d skipped (%s)",
                                       runs[i].rd.path.name, t, exc)
                        reasons.append(f"{runs[i].rd.path.name}: fuels_dens expand failed ({exc})")
                        dense_cache[i] = None
            return dense_cache[i]

        def _idx_digest(i: int) -> str | None:
            if i not in idx_digest:
                try:
                    idx_digest[i] = runs[i].fireidx_digest
                except OSError:
                    idx_digest[i] = None
            return idx_digest[i]

        for pid, sset in zip(task.pair_ids, pair_sets):
            ia, ib = pid
            if t not in sset or ia not in group_of or ib not in group_of:
                continue
            ga, gb = group_of[ia], group_of[ib]
            da, db = _idx_digest(ia), _idx_digest(ib)
            if ga == gb and da is not None and da == db:
                ck = (ga, da)
                m = same_cache.get(ck)
                if m is None:
                    a = _arr(ga)
                    d3 = _dense(ia)
                    if a is None or d3 is None:
                        continue
                    m = compute_fuel(a, a, d3, d3, t)
                    same_cache[ck] = m
            else:
                a, b = _arr(ga), _arr(gb)
                d3a, d3b = _dense(ia), _dense(ib)
                if a is None or b is None or d3a is None or d3b is None:
                    continue
                m = compute_fuel(a, b, d3a, d3b, t)
            out.pair_metrics.setdefault(pid, []).append(m)

    else:  # plume
        same_cache_p: dict[int, PlumeMetrics] = {}
        for pid, sset in zip(task.pair_ids, pair_sets):
            ia, ib = pid
            if t not in sset or ia not in group_of or ib not in group_of:
                continue
            ga, gb = group_of[ia], group_of[ib]
            if ga == gb:
                m = same_cache_p.get(ga)
                if m is None:
                    a = _arr(ga)
                    if a is None:
                        continue
                    m = compute_plume(a, a, t)
                    same_cache_p[ga] = m
            else:
                a, b = _arr(ga), _arr(gb)
                if a is None or b is None:
                    continue
                m = compute_plume(a, b, t)
            out.pair_metrics.setdefault(pid, []).append(m)


def _product_stamp(spec: ProductSpec, runs: dict[int, Run], t: int, task: Task,
                   pair_sets: list[set[int]], out: TaskOutput) -> None:
    key = spec.key
    present = {i: r for i, r in runs.items() if t in r.scan.stamps.get(key, {})}
    if len(present) < 2:
        return
    paths = {i: r.product_path(key, t) for i, r in present.items()}
    try:
        group_of = _content_groups(paths)
    except OSError as exc:
        for pid, sset in zip(task.pair_ids, pair_sets):
            if t in sset:
                out.pair_errors.setdefault(pid, []).append(f"t={t}: {exc}")
        return
    sets_cache: dict[int, RecordSets] = {}
    load_error: dict[int, str] = {}

    def _sets(rep: int) -> RecordSets | None:
        if rep in load_error:
            return None
        s = sets_cache.get(rep)
        if s is None:
            try:
                s = load_product(runs[rep], spec, t)
            except Exception as exc:
                load_error[rep] = str(exc)
                return None
            sets_cache[rep] = s
        return s

    def _pair_metrics(sa: RecordSets, sb: RecordSets) -> tuple[list, bool]:
        metrics: list = []
        frame_eq = True
        nsets = min(len(sa), len(sb))
        for si in range(nsets):
            for (comp_a, arr_a), (_comp_b, arr_b) in zip(sa[si], sb[si]):
                comp = comp_a if nsets == 1 else (
                    f"s{si}:{comp_a}" if comp_a else f"s{si}")
                if spec.metric_kind == "int_field":
                    m: FieldMetrics | IntFieldMetrics = compute_int_field(
                        arr_a, arr_b, t, comp)
                else:
                    m = compute_field(arr_a, arr_b, t, comp)
                metrics.append(m)
                frame_eq = frame_eq and m.byte_equal
        return metrics, frame_eq

    same_cache: dict[int, tuple[list, bool]] = {}
    for pid, sset in zip(task.pair_ids, pair_sets):
        ia, ib = pid
        if t not in sset or ia not in group_of or ib not in group_of:
            continue
        ga, gb = group_of[ia], group_of[ib]
        sa = _sets(ga)
        sb = sa if ga == gb else _sets(gb)
        if sa is None or sb is None:
            msg = load_error.get(ga) or load_error.get(gb) or "load failed"
            out.pair_errors.setdefault(pid, []).append(f"t={t}: {msg}")
            continue
        if ga == gb:
            cached = same_cache.get(ga)
            if cached is None:
                cached = _pair_metrics(sa, sa)
                same_cache[ga] = cached
            metrics, frame_eq = cached
        else:
            metrics, frame_eq = _pair_metrics(sa, sb)
        nsa, nsb = len(sa), len(sb)
        if nsa != nsb:
            out.pair_notes.setdefault(pid, []).append(
                f"t={t}: record sets a={nsa} b={nsb}"
                + (" (known CUDA one-shot)" if spec.tolerate_extra else "")
            )
        prev = out.pair_sets.get(pid, (0, 0))
        out.pair_sets[pid] = (max(prev[0], nsa), max(prev[1], nsb))
        out.pair_metrics.setdefault(pid, []).extend(metrics)
        out.pair_frames.setdefault(pid, []).append((t, frame_eq))


def _run_task(task: Task) -> TaskOutput:
    out = TaskOutput(idx=task.idx)
    runs = {i: _get_run(p) for i, p in enumerate(task.run_paths)}
    pair_sets = [set(s) for s in task.pair_stamp_sets]
    if task.unit.startswith("legacy:"):
        fam = task.unit.split(":", 1)[1]
        for t in task.stamps:
            _legacy_stamp(fam, runs, t, task, pair_sets, out)
    else:
        spec = PRODUCTS[task.unit.split(":", 1)[1]]
        for t in task.stamps:
            _product_stamp(spec, runs, t, task, pair_sets, out)
    return out


def _unit_stamp_bytes(unit: str, d: DimsContext, nruns: int) -> int:
    """Rough per-stamp working-set estimate for chunk sizing."""
    plane = d.deck_nx * d.deck_ny
    qu_vol = plane * (d.deck_nz + 1)
    if unit == "legacy:fire":
        per = plane * 48                       # f4 + f8 temps + 2 EDT f8 planes
    elif unit == "legacy:fuel":
        per = (d.nfc or plane) * 8 + plane * max(1, d.max_k or 1) * 20
    elif unit == "legacy:plume":
        per = qu_vol * 20
    elif unit == "legacy:wind":
        per = qu_vol * 20 * 3
    else:
        spec = PRODUCTS[unit.split(":", 1)[1]]
        shape = resolve_shape(spec, d)
        n = int(np.prod(shape)) if shape else (d.nfc or plane)
        mult = {RecordRule.APPEND_PACKED3: 3, RecordRule.TWO_MU_SIGMA: 2,
                RecordRule.APPEND_VEG: 2, RecordRule.APPEND_SETS: 2}.get(spec.records, 1)
        per = n * 20 * mult
    return per * max(2, nruns)


def build_project_tasks(pplan: ProjectPlan, sel: Selection, th: Thresholds,
                        start_idx: int) -> list[Task]:
    runs = pplan.runs
    run_paths = tuple(str(r.rd.path) for r in runs)
    dx = runs[0].dx
    dy = runs[0].dy
    d = runs[0].dims
    tasks: list[Task] = []
    idx = start_idx

    units: list[tuple[str, dict[int, tuple[int, ...]]]] = []
    for fam in ("fire", "fuel", "plume", "wind"):
        per_pair = {pi: plan.legacy_stamps.get(fam, ())
                    for pi, plan in enumerate(pplan.pair_plans)}
        if any(per_pair.values()):
            units.append((f"legacy:{fam}", per_pair))
    for key in sel.product_keys:
        if PRODUCTS[key].metric_kind in _LEGACY_KINDS:
            continue
        per_pair = {pi: plan.product_stamps.get(key, ())
                    for pi, plan in enumerate(pplan.pair_plans)}
        if any(per_pair.values()):
            units.append((f"product:{key}", per_pair))

    for unit, per_pair in units:
        involved = [pi for pi, st in per_pair.items() if st]
        pair_ids = tuple((pplan.pair_plans[pi].ia, pplan.pair_plans[pi].ib)
                         for pi in involved)
        pair_stamp_sets = tuple(per_pair[pi] for pi in involved)
        union = sorted(set().union(*(set(s) for s in pair_stamp_sets)))
        est = _unit_stamp_bytes(unit, d, len(runs))
        if est > sel.max_task_bytes:
            LOGGER.warning("%s/%s: single-stamp working set ~%d MiB exceeds "
                           "--max-task-bytes; forcing chunk=1",
                           pplan.project, unit, est >> 20)
        chunk_len = max(1, min(16, _TASK_TARGET_BYTES // max(1, est)))
        for lo in range(0, len(union), chunk_len):
            chunk = tuple(union[lo:lo + chunk_len])
            tasks.append(Task(
                idx=idx, project=pplan.project, unit=unit, stamps=chunk,
                run_paths=run_paths, pair_ids=pair_ids,
                pair_stamp_sets=pair_stamp_sets, dx=dx, dy=dy, th=th,
            ))
            idx += 1
    return tasks


def execute_tasks(tasks: list[Task], jobs: int, progress: bool) -> dict[int, TaskOutput]:
    outputs: dict[int, TaskOutput] = {}
    total = len(tasks)
    done = 0
    last_tick = 0.0

    def _tick(t: Task) -> None:
        nonlocal done, last_tick
        done += 1
        if not progress:
            return
        now = time.monotonic()
        if now - last_tick < 0.5 and done < total:
            return
        last_tick = now
        sys.stderr.write(f"\r[{done}/{total}] {t.project}/{t.unit}" + " " * 12)
        sys.stderr.flush()
        if done >= total:
            sys.stderr.write("\n")

    def _failed(t: Task, exc: Exception) -> TaskOutput:
        LOGGER.error("task %s/%s failed (%s)", t.project, t.unit, exc)
        out = TaskOutput(idx=t.idx)
        for pid in t.pair_ids:
            out.pair_errors.setdefault(pid, []).append(f"task failed: {exc}")
        return out

    if jobs <= 1 or len(tasks) <= 1:
        for t in tasks:
            try:
                outputs[t.idx] = _run_task(t)
            except Exception as exc:
                outputs[t.idx] = _failed(t, exc)
            _tick(t)
        return outputs

    ctx = get_context("fork")
    with ProcessPoolExecutor(max_workers=min(jobs, len(tasks)), mp_context=ctx) as ex:
        futs = {ex.submit(_run_task, t): t for t in tasks}
        for fut in as_completed(futs):
            t = futs[fut]
            try:
                outputs[t.idx] = fut.result()
            except Exception as exc:
                LOGGER.warning("task %s/%s failed in worker (%s); retrying serially",
                               t.project, t.unit, exc)
                try:
                    outputs[t.idx] = _run_task(t)
                except Exception as exc2:
                    outputs[t.idx] = _failed(t, exc2)
            _tick(t)
    return outputs


def assemble_project(pplan: ProjectPlan, proj_tasks: list[Task],
                     outputs: dict[int, TaskOutput], sel: Selection,
                     th: Thresholds) -> ProjectResult:
    runs = pplan.runs
    n_a = pplan.n_a
    result = ProjectResult(
        project=pplan.project,
        runs_a=[r.rd.path.name for r in runs[:n_a]],
        runs_b=[r.rd.path.name for r in runs[n_a:]],
    )
    pair_by_id: dict[tuple[int, int], PairResult] = {}
    for plan in pplan.pair_plans:
        pr = PairResult(
            project=pplan.project,
            run_a=runs[plan.ia].rd.path.name,
            run_b=runs[plan.ib].rd.path.name,
            pair_kind=plan.kind,
        )
        pr.missing = dict(plan.missing)
        pr.missing_verdict = plan.missing_verdict
        pr.products = plan.summaries
        result.pairs.append(pr)
        pair_by_id[(plan.ia, plan.ib)] = pr

    for task in sorted(proj_tasks, key=lambda t: t.idx):
        outp = outputs.get(task.idx)
        if outp is None:
            continue
        for pid in task.pair_ids:
            pr = pair_by_id[pid]
            metrics = outp.pair_metrics.get(pid, [])
            if task.unit.startswith("legacy:"):
                fam = task.unit.split(":", 1)[1]
                getattr(pr, _LEGACY_ATTR[fam]).extend(metrics)
                if outp.pair_errors.get(pid):
                    pr.errors.setdefault(fam, []).extend(outp.pair_errors[pid])
            else:
                key = task.unit.split(":", 1)[1]
                summ = pr.products.get(key)
                if summ is None:
                    continue
                summ.series.extend(metrics)
                for _stamp, eq in outp.pair_frames.get(pid, []):
                    summ.frames_compared += 1
                    if eq:
                        summ.frames_byte_equal += 1
                sets = outp.pair_sets.get(pid)
                if sets is not None:
                    summ.sets_a = max(summ.sets_a or 0, sets[0])
                    summ.sets_b = max(summ.sets_b or 0, sets[1])
                for note in outp.pair_notes.get(pid, []):
                    if note not in summ.notes:
                        summ.notes.append(note)
                summ.data_errors.extend(outp.pair_errors.get(pid, []))

    for plan in pplan.pair_plans:
        pr = pair_by_id[(plan.ia, plan.ib)]
        # Every planned timestep must have produced a result: a series with
        # holes would put the verdict windows on the wrong frames.
        for fam, planned in plan.legacy_stamps.items():
            got = {m.timestep for m in getattr(pr, _LEGACY_ATTR[fam])}
            lost = [t for t in planned if t not in got]
            if lost:
                pr.errors.setdefault(fam, []).append(
                    f"{len(lost)} of {len(planned)} planned timesteps have no result "
                    f"(t={','.join(str(t) for t in lost)})")
        for key, summ in pr.products.items():
            spec = PRODUCTS[key]
            if summ.kind in ("field", "int_field"):
                planned = plan.product_stamps.get(key, ())
                if planned and summ.frames_compared == 0:
                    summ.status = "unreadable"
                elif planned and summ.frames_compared < len(planned):
                    summ.data_errors.append(
                        f"{len(planned) - summ.frames_compared} of {len(planned)} "
                        f"planned frames not compared")
            pol = sel.policies.get(key) or ProductPolicy(role=spec.verdict_role)
            summ.verdict = product_verdict(summ, pol)
            if summ.status != "ok":
                pr.missing.setdefault(key, {"status": summ.status, **summ.presence})
            mv = missing_verdict_for(summ.status, spec, sel.policies.get(key),
                                     sel.missing_policy)
            pr.missing_verdict = worst([pr.missing_verdict, mv])
            if pol.role == "gate":
                pr.product_gate_verdict = worst([pr.product_gate_verdict, summ.verdict])
        pr.finalize(runs[plan.ia].dx, th)
    # Census: files in Output/ that matched no registry product and are not
    # known text/CSV — a writer nobody taught the tool about.
    for r in runs:
        if r.scan.unknown:
            result.unknown_files[r.rd.path.name] = list(r.scan.unknown)
    result.finalize()
    return result


# ─────────────────────────────────────────────────────────────────────────────
#  Project-level aggregation
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ProjectResult:
    project: str
    runs_a: list[str]
    runs_b: list[str]
    pairs: list[PairResult] = field(default_factory=list)
    project_verdict: str = SKIP
    intra_a_verdict: str = SKIP
    intra_b_verdict: str = SKIP
    cross_verdict: str = SKIP
    product_verdicts: dict[str, str] = field(default_factory=dict)
    unknown_files: dict[str, list[str]] = field(default_factory=dict)  # run -> files
    # Why the project could not be compared at all (runs that would not open,
    # planning or assembly that raised). Non-empty -> verdict ERROR, no pairs.
    errors: list[str] = field(default_factory=list)

    @classmethod
    def failed(cls, project: str, runs_a: list[str], runs_b: list[str],
               errors: list[str]) -> "ProjectResult":
        r = cls(project=project, runs_a=list(runs_a), runs_b=list(runs_b),
                errors=list(errors))
        r.finalize()
        return r

    def finalize(self) -> None:
        intra_a = [p.pair_verdict for p in self.pairs if p.pair_kind == "intra-A"]
        intra_b = [p.pair_verdict for p in self.pairs if p.pair_kind == "intra-B"]
        cross   = [p.pair_verdict for p in self.pairs if p.pair_kind == "cross"]
        self.intra_a_verdict = worst(intra_a) if intra_a else SKIP
        self.intra_b_verdict = worst(intra_b) if intra_b else SKIP
        self.cross_verdict   = worst(cross) if cross else SKIP
        # Project verdict: the cross verdict carries the "is A different from B?"
        # signal. Intra verdicts are reported separately as variability baselines.
        self.project_verdict = self.cross_verdict
        # ...but a comparison that could not be computed, on any pair, leaves
        # the project without a verdict.
        if self.errors or any(p.pair_verdict == ERROR for p in self.pairs):
            self.project_verdict = ERROR
        # Worst per-product verdict across cross pairs (INFO products stay INFO).
        for p in self.pairs:
            if p.pair_kind != "cross":
                continue
            for k, s in p.products.items():
                self.product_verdicts[k] = worst(
                    [self.product_verdicts.get(k, SKIP), s.verdict])


def compare_projects(opened: list[tuple[str, list[Run], list[Run]]],
                     sel: Selection, th: Thresholds,
                     progress: bool) -> list[ProjectResult]:
    """Plan every project (parent), execute all stamp-major tasks (one shared
    worker pool), then assemble ProjectResults in deterministic order. A
    project whose planning or assembly raises is an ERROR row in its place."""
    planned: list[tuple[ProjectPlan, list[Task]] | ProjectResult] = []
    all_tasks: list[Task] = []
    idx = 0
    for project, runs_a, runs_b in opened:
        try:
            pplan = plan_project(project, runs_a, runs_b, sel, th)
            ptasks = build_project_tasks(pplan, sel, th, start_idx=idx)
        except Exception as exc:
            LOGGER.exception("project %s: planning failed", project)
            planned.append(ProjectResult.failed(
                project, [r.rd.path.name for r in runs_a], [r.rd.path.name for r in runs_b],
                [f"planning failed: {exc}"]))
            continue
        idx += len(ptasks)
        planned.append((pplan, ptasks))
        all_tasks.extend(ptasks)
    n_ok = sum(1 for p in planned if not isinstance(p, ProjectResult))
    LOGGER.info("executing %d tasks across %d project(s) with %d job(s)",
                len(all_tasks), n_ok, sel.jobs)
    outputs = execute_tasks(all_tasks, sel.jobs, progress)
    results: list[ProjectResult] = []
    for item in planned:
        if isinstance(item, ProjectResult):
            results.append(item)
            continue
        pplan, ptasks = item
        try:
            results.append(assemble_project(pplan, ptasks, outputs, sel, th))
        except Exception as exc:
            LOGGER.exception("project %s: comparison failed", pplan.project)
            n_a = pplan.n_a
            results.append(ProjectResult.failed(
                pplan.project, [r.rd.path.name for r in pplan.runs[:n_a]],
                [r.rd.path.name for r in pplan.runs[n_a:]], [f"comparison failed: {exc}"]))
    return results


# ─────────────────────────────────────────────────────────────────────────────
#  Reports
# ─────────────────────────────────────────────────────────────────────────────

_VERDICT_COLORS = {PASS: "\033[32m", WARN: "\033[33m", FAIL: "\033[31m",
                   INFO: "\033[36m", SKIP: "\033[90m", ERROR: "\033[1;35m"}
_RESET = "\033[0m"


def _colorize(verdict: str, use_color: bool) -> str:
    if not use_color:
        return verdict
    return f"{_VERDICT_COLORS.get(verdict, '')}{verdict}{_RESET}"


def _worst_metric_pair(pair: PairResult, attr: str) -> tuple[float, int]:
    """Return (worst rel_diff, timestep)."""
    if attr == "burned_mass":
        ms = [(m.burned_mass_rel_diff, m.timestep) for m in pair.firespread]
    elif attr == "fuel_mass":
        ms = [(m.fuel_mass_rel_diff, m.timestep) for m in pair.fuel]
    elif attr == "fire_iou":
        ms = [(1.0 - m.fire_iou, m.timestep) for m in pair.firespread]
    elif attr == "hausdorff":
        ms = [(m.hausdorff_m, m.timestep) for m in pair.firespread]
    else:
        return (0.0, -1)
    if not ms:
        return (0.0, -1)
    return max(ms)


def _final_metric_pair(pair: PairResult, attr: str) -> tuple[float, int]:
    """Return (rel_diff at final timestep, timestep)."""
    if attr == "burned_mass":
        ms = pair.firespread
        val = lambda m: m.burned_mass_rel_diff
    elif attr == "fuel_mass":
        ms = pair.fuel
        val = lambda m: m.fuel_mass_rel_diff
    elif attr == "fire_iou":
        ms = pair.firespread
        val = lambda m: 1.0 - m.fire_iou
    elif attr == "hausdorff":
        ms = pair.firespread
        val = lambda m: m.hausdorff_m
    else:
        return (0.0, -1)
    if not ms:
        return (0.0, -1)
    last = ms[-1]
    return (val(last), last.timestep)


def _verdict_driver_pair(pair: PairResult, attr: str, th: Thresholds
                         ) -> tuple[float, int, str]:
    """Return (rel_diff, timestep, label) of the value that drove the verdict.

    Mirrors the logic in PairResult.finalize: under default cross-mode policy
    (final_timestep_only=True), burned-mass uses worst-of-last-N-timesteps
    while fuel-mass uses the final timestep alone. Under --tight (False),
    both metrics use worst-over-all-timesteps. The returned label tells the
    reader which slice triggered the verdict so a label like "@ t=500s
    [FAIL]" isn't paired with the (different) final-timestep value.
    """
    if attr == "burned_mass":
        ms = pair.firespread
        val = lambda m: m.burned_mass_rel_diff
        if th.final_timestep_only:
            window = max(1, th.burned_mass_late_window)
            ms = ms[-window:]
            label = f"late-{window} worst" if window > 1 else "final"
        else:
            label = "worst"
    elif attr == "fuel_mass":
        ms = pair.fuel
        val = lambda m: m.fuel_mass_rel_diff
        if th.final_timestep_only:
            if not ms:
                return (0.0, -1, "final")
            last = ms[-1]
            return (val(last), last.timestep, "final")
        label = "worst"
    else:
        return (0.0, -1, "")
    if not ms:
        return (0.0, -1, label)
    pairs = [(val(m), m.timestep) for m in ms]
    v, t = max(pairs)
    return (v, t, label)


def _pair_error_lines(r: ProjectResult, use_color: bool, limit: int = 12) -> list[str]:
    """Every pair whose comparison is incomplete, with its reasons (capped)."""
    out: list[str] = []
    for p in r.pairs:
        msgs = [f"{fam}: {m}" for fam, ms in p.errors.items() for m in ms]
        msgs += [f"{key}: {m}" for key, summ in p.products.items()
                 for m in summ.data_errors]
        if not msgs:
            continue
        tag = _colorize(ERROR if p.pair_verdict == ERROR else INFO, use_color)
        out.append(f"   {tag} {p.pair_kind} {p.run_a} ↔ {p.run_b}:")
        for m in msgs[:4]:
            out.append(f"       {m}")
        if len(msgs) > 4:
            out.append(f"       … {len(msgs) - 4} more (see the JSON report)")
        if len(out) >= limit:
            out.append("   … (further pairs with errors in the JSON report)")
            break
    return out


def _product_line(key: str, s: ProductSummary, use_color: bool) -> str:
    """One compact report row for a non-legacy product on the worst cross-pair."""
    shown = s.verdict if s.verdict != SKIP else INFO
    label = f"     {key:<24}"
    if s.kind == "int_field" and s.series:
        w = max(s.series, key=lambda m: m.n_diff_cells)
        tlab = "(once)" if w.timestep == -1 else f"@ t={w.timestep}s"
        body = (f"diff cells {w.n_diff_cells}/{w.n_cells} {tlab}   "
                f"{s.frames_compared} frames ({s.frames_byte_equal} eq)")
    elif s.kind in ("field", "int_field") and s.series:
        last_t = s.series[-1].timestep
        fin = max(float(getattr(m, "rel_diff", 0.0))
                  for m in s.series if m.timestep == last_t)
        wmax = max(s.series, key=lambda m: float(getattr(m, "max_abs_diff", 0.0)))
        tlab = "(once)" if wmax.timestep == -1 else f"@ t={wmax.timestep}s"
        flab = "(once)" if last_t == -1 else "(final)"
        body = (f"relΣ {fin * 100:6.2f}% {flab}  max|Δ| "
                f"{float(wmax.max_abs_diff):.3g} {tlab}   "
                f"{s.frames_compared} frames ({s.frames_byte_equal} eq)")
    elif s.kind == "static" and s.static is not None:
        st = s.static
        body = f"records {st.n_records_a}/{st.n_records_b}  " + (
            "byte-equal" if st.byte_equal
            else f"{st.n_diff_records} differ  max|Δ| {st.max_abs_diff:.3g}")
    elif s.kind == "event_list" and s.events is not None:
        ev = s.events
        body = f"records {ev.n_records_a}/{ev.n_records_b}  " + (
            "byte-equal" if ev.byte_equal
            else f"first diff @ record {ev.first_diff_record}")
    elif s.kind == "census":
        body = f"census {s.frames_compared} file(s)"
        if s.notes:
            body += f", {len(s.notes)} note(s)"
    else:
        body = f"status={s.status}"
    if s.data_errors:
        body += f"  errors={len(s.data_errors)}"
    return f"{label} {body}   [{_colorize(shown, use_color)}]"


def render_terminal(results: list[ProjectResult], dx_by_project: dict[str, float],
                    use_color: bool = True,
                    th: Thresholds | None = None) -> str:
    if th is None:
        th = Thresholds()
    lines: list[str] = []
    lines.append("")
    lines.append("=" * 96)
    lines.append("  qf-bin-compare — binary-field comparison summary")
    lines.append("=" * 96)
    # Verdict-policy header. The literal "policy=<name>" token is a stable
    # grep target for downstream tooling.
    policy = "final-timestep" if th.final_timestep_only else "worst-of-all-timesteps"
    lines.append(
        f"  policy={policy}   "
        f"burned-mass PASS≤{th.burned_mass_rel_pass * 100:.2f}%/WARN≤{th.burned_mass_rel_warn * 100:.2f}%   "
        f"fuel-mass PASS≤{th.fuel_mass_rel_pass * 100:.2f}%/WARN≤{th.fuel_mass_rel_warn * 100:.2f}%   "
        f"spatial-promotes={'on' if th.spatial_promotes_verdict else 'off'}"
    )
    if not results:
        lines.append("  (no projects compared)")
        return "\n".join(lines)
    # Per-project block
    for r in results:
        dx = dx_by_project.get(r.project, 1.0)
        lines.append("")
        lines.append(f"▌ {r.project}  →  {_colorize(r.project_verdict, use_color)}")
        lines.append(
            f"   Runs A: {', '.join(r.runs_a)}    Runs B: {', '.join(r.runs_b)}    dx={dx:g} m"
        )
        lines.append(
            f"   Intra-A: {_colorize(r.intra_a_verdict, use_color)}   "
            f"Intra-B: {_colorize(r.intra_b_verdict, use_color)}   "
            f"Cross:   {_colorize(r.cross_verdict, use_color)}"
        )
        for e in r.errors:
            lines.append(f"   {_colorize(ERROR, use_color)}: {e}")
        lines.extend(_pair_error_lines(r, use_color))
        # Worst cross-pair details. The verdict-bearing numbers are at the
        # final timestep (default cross-mode policy); worst-over-time is shown
        # alongside as INFO context.
        cross_pairs = [p for p in r.pairs if p.pair_kind == "cross"]
        if cross_pairs:
            worst_cross = max(cross_pairs, key=lambda p: _VERDICT_RANK.get(p.pair_verdict, 0))
            lines.append(f"   Worst cross-pair: {worst_cross.run_a} ↔ {worst_cross.run_b}")
            if worst_cross.firespread:
                bm_d, bm_dt, bm_dl = _verdict_driver_pair(worst_cross, "burned_mass", th)
                bm_w, bm_wt = _worst_metric_pair(worst_cross, "burned_mass")
                lines.append(
                    f"     burned-mass rel diff:  {bm_d * 100:6.2f}%  @ t={bm_dt}s "
                    f"({bm_dl})  [{_colorize(worst_cross.burned_mass_verdict, use_color)}]   "
                    f"worst {bm_w * 100:6.2f}% @ t={bm_wt}s [INFO]"
                )
            if worst_cross.fuel:
                fm_d, fm_dt, fm_dl = _verdict_driver_pair(worst_cross, "fuel_mass", th)
                fm_w, fm_wt = _worst_metric_pair(worst_cross, "fuel_mass")
                lines.append(
                    f"     fuel-mass rel diff:    {fm_d * 100:6.2f}%  @ t={fm_dt}s "
                    f"({fm_dl})  [{_colorize(worst_cross.fuel_mass_verdict, use_color)}]   "
                    f"worst {fm_w * 100:6.2f}% @ t={fm_wt}s [INFO]"
                )
            if worst_cross.firespread:
                iou_w, iou_t = _worst_metric_pair(worst_cross, "fire_iou")
                haus_w, h_t = _worst_metric_pair(worst_cross, "hausdorff")
                lines.append(
                    f"     fire IoU (1 − iou):    {iou_w:6.4f}   @ t={iou_t}s   "
                    f"[INFO]"
                )
                haus_str = "inf" if not math.isfinite(haus_w) else f"{haus_w:6.2f}"
                lines.append(
                    f"     Hausdorff:             {haus_str:>6} m @ t={h_t}s   "
                    f"[INFO]"
                )
            if not (worst_cross.firespread or worst_cross.fuel):
                lines.append("     (no firespread or fuel data — project may not write mburnt_integ)")
            # Informational families
            if worst_cross.plume:
                worst_plume = max(worst_cross.plume, key=lambda m: m.rmse)
                lines.append(
                    f"     plume w RMSE (max):    {worst_plume.rmse:.4g} m/s @ t={worst_plume.timestep}s   [INFO]"
                )
            if worst_cross.wind:
                wd = max(worst_cross.wind, key=lambda m: max(m.rmse_u, m.rmse_v, m.rmse_w))
                lines.append(
                    f"     wind RMSE u/v/w (max): "
                    f"{wd.rmse_u:.3g}/{wd.rmse_v:.3g}/{wd.rmse_w:.3g} m/s @ t={wd.timestep}s   [INFO]"
                )
            # Non-legacy products (registry-driven; INFO unless config-promoted)
            for key in worst_cross.products:
                lines.append(_product_line(key, worst_cross.products[key], use_color))
            # Presence anomalies
            if worst_cross.missing:
                for k in sorted(worst_cross.missing):
                    info = worst_cross.missing[k]
                    lines.append(
                        f"     presence: {k} — {info.get('status', '?')} "
                        f"(a={info.get('a_frames', '?')} frames, "
                        f"b={info.get('b_frames', '?')})"
                    )
                if worst_cross.missing_verdict != SKIP:
                    lines.append(
                        f"     missing-policy verdict: "
                        f"{_colorize(worst_cross.missing_verdict, use_color)}"
                    )
        if r.unknown_files:
            for run_name in sorted(r.unknown_files):
                files = r.unknown_files[run_name]
                shown = ", ".join(files[:4]) + ("…" if len(files) > 4 else "")
                lines.append(f"   census: {run_name} has {len(files)} unknown "
                             f"binary file(s): {shown}")
    # Final summary line
    lines.append("")
    lines.append("─" * 96)
    overall = worst(r.project_verdict for r in results)
    counts = {v: 0 for v in (PASS, WARN, FAIL, SKIP, ERROR)}
    for r in results:
        counts[r.project_verdict] = counts.get(r.project_verdict, 0) + 1
    lines.append(
        f"  Overall: {_colorize(overall, use_color)}   "
        f"PASS={counts[PASS]}  WARN={counts[WARN]}  FAIL={counts[FAIL]}  SKIP={counts[SKIP]}"
        + (f"  ERROR={counts[ERROR]}" if counts[ERROR] else "")
    )
    lines.append("─" * 96)
    return "\n".join(lines)


def _series_summary(series: list) -> dict | None:
    """Compact final/worst digest of a Field/IntField metric series (the
    JSON-bloat control: full per-frame series only under --json-detail full)."""
    if not series:
        return None

    def gv(m, attr: str) -> float:
        return float(getattr(m, attr, 0.0))

    last_t = series[-1].timestep
    finals = [m for m in series if m.timestep == last_t]
    out: dict = {"final": {"timestep": last_t}}
    for attr in ("rel_diff", "max_abs_diff", "rmse", "n_diff_cells"):
        if any(hasattr(m, attr) for m in series):
            out["final"][attr] = max(gv(m, attr) for m in finals)
            v, t = max(((gv(m, attr), m.timestep) for m in series))
            out.setdefault("worst", {})[attr] = {"value": v, "timestep": t}
    return out


def render_json(results: list[ProjectResult], dx_by_project: dict[str, float],
                sel: Selection | None = None, th: Thresholds | None = None) -> str:
    detail = sel.json_detail if sel is not None else "summary"

    def _serialize(obj):
        if isinstance(obj, (FirespreadMetrics, FuelMetrics, PlumeMetrics, WindMetrics,
                            FieldMetrics, IntFieldMetrics, StaticMetrics,
                            EventListMetrics)):
            return asdict(obj)
        if isinstance(obj, ProductSummary):
            d = {
                "kind": obj.kind,
                "status": obj.status,
                "verdict": obj.verdict,
                "frames_compared": obj.frames_compared,
                "frames_byte_equal": obj.frames_byte_equal,
            }
            if obj.sets_a is not None or obj.sets_b is not None:
                d["sets_a"] = obj.sets_a
                d["sets_b"] = obj.sets_b
            summary = _series_summary(obj.series)
            if summary is not None:
                d["summary"] = summary
            if detail == "full" and obj.series:
                d["series"] = [_serialize(m) for m in obj.series]
            if obj.static is not None:
                d["static"] = _serialize(obj.static)
            if obj.events is not None:
                d["events"] = _serialize(obj.events)
            if obj.data_errors:
                d["data_errors"] = obj.data_errors
            if obj.notes:
                d["notes"] = obj.notes
            return d
        if isinstance(obj, PairResult):
            d = {k: getattr(obj, k) for k in (
                "project", "run_a", "run_b", "pair_kind",
                "burned_mass_verdict", "fuel_mass_verdict",
                "fire_iou_verdict", "hausdorff_verdict", "pair_verdict",
            )}
            d["firespread"] = [_serialize(m) for m in obj.firespread]
            d["fuel"]       = [_serialize(m) for m in obj.fuel]
            d["plume"]      = [_serialize(m) for m in obj.plume]
            d["wind"]       = [_serialize(m) for m in obj.wind]
            # Additive keys, omitted when empty so legacy-only runs keep the
            # exact v0 payload shape.
            if obj.missing:
                d["missing"] = obj.missing
                d["missing_verdict"] = obj.missing_verdict
            if obj.products:
                d["products"] = {k: _serialize(s) for k, s in obj.products.items()}
                if obj.product_gate_verdict != SKIP:
                    d["product_gate_verdict"] = obj.product_gate_verdict
            if any(obj.errors.values()):
                d["errors"] = {k: v for k, v in obj.errors.items() if v}
            return d
        if isinstance(obj, ProjectResult):
            d = {
                "project": obj.project,
                "runs_a": obj.runs_a,
                "runs_b": obj.runs_b,
                "verdict": obj.project_verdict,
                "intra_a_verdict": obj.intra_a_verdict,
                "intra_b_verdict": obj.intra_b_verdict,
                "cross_verdict": obj.cross_verdict,
                "dx": dx_by_project.get(obj.project, None),
                "pairs": [_serialize(p) for p in obj.pairs],
            }
            if obj.product_verdicts:
                d["product_verdicts"] = obj.product_verdicts
            if obj.unknown_files:
                d["census"] = {"unknown_files": obj.unknown_files}
            if obj.errors:
                d["errors"] = obj.errors
            return d
        if isinstance(obj, float) and not math.isfinite(obj):
            return None  # JSON cannot represent inf / nan
        if hasattr(obj, "__dict__"):
            return obj.__dict__
        raise TypeError(f"Not JSON serializable: {type(obj)}")

    payload = {
        "tool": "qf-bin-compare",
        "version": VERSION,
        "overall_verdict": worst(r.project_verdict for r in results),
        "projects": [_serialize(r) for r in results],
    }
    # Additive metadata (schema v1). No timestamp on purpose: two invocations
    # over the same inputs must stay byte-identical (A/B verdict diffs, the
    # jobs-determinism gate).
    payload["schema"] = 1
    if th is not None:
        payload["policy"] = ("final-timestep" if th.final_timestep_only
                             else "worst-of-all-timesteps")
        payload["thresholds"] = asdict(th)
    if sel is not None:
        # Selection describes WHAT was compared. Runtime knobs (--jobs) are
        # deliberately excluded: the same inputs must yield byte-identical
        # JSON regardless of worker count.
        payload["selection"] = {
            "families": sorted(sel.families),
            "products": list(sel.product_keys),
            "timesteps": sel.timesteps,
            "missing_policy": sel.missing_policy,
        }
    return json.dumps(payload, indent=2, default=_serialize)


def write_csv(results: list[ProjectResult], out_dir: Path) -> int:
    """Per-product CSV export: one file per legacy family / product key with a
    row per (pair, frame, component). Returns the number of files written."""
    import csv
    out_dir.mkdir(parents=True, exist_ok=True)
    handles: dict[str, tuple] = {}

    def _writer(name: str, fieldnames: list[str]):
        if name not in handles:
            fh = open(out_dir / f"{name}.csv", "w", newline="", encoding="utf-8")
            w = csv.writer(fh)
            w.writerow(["project", "run_a", "run_b", "pair_kind", *fieldnames])
            handles[name] = (fh, w)
        return handles[name][1]

    legacy_attrs = {"firespread": FirespreadMetrics, "fuel": FuelMetrics,
                    "plume": PlumeMetrics, "wind": WindMetrics}
    try:
        for r in results:
            for p in r.pairs:
                for name, cls in legacy_attrs.items():
                    ms = getattr(p, name)
                    if not ms:
                        continue
                    fn = [f.name for f in fields(cls)]
                    w = _writer(name, fn)
                    for m in ms:
                        w.writerow([r.project, p.run_a, p.run_b, p.pair_kind,
                                    *[getattr(m, x) for x in fn]])
                for key, s in p.products.items():
                    if not s.series:
                        continue
                    fn = [f.name for f in fields(type(s.series[0]))]
                    w = _writer(key, fn)
                    for m in s.series:
                        w.writerow([r.project, p.run_a, p.run_b, p.pair_kind,
                                    *[getattr(m, x, "") for x in fn]])
        # errors.csv: one row per reason a comparison is incomplete (written
        # only when there is one; the verdict of the row's scope is ERROR when
        # the reason touches a verdict-bearing family or gate product)
        for r in results:
            for e in r.errors:
                _writer("errors", ["unit", "message"]).writerow(
                    [r.project, "", "", "project", "", e])
            for p in r.pairs:
                for fam, msgs in p.errors.items():
                    for e in msgs:
                        _writer("errors", ["unit", "message"]).writerow(
                            [r.project, p.run_a, p.run_b, p.pair_kind, fam, e])
                for key, s in p.products.items():
                    for e in s.data_errors:
                        _writer("errors", ["unit", "message"]).writerow(
                            [r.project, p.run_a, p.run_b, p.pair_kind, key, e])
    finally:
        for fh, _w in handles.values():
            fh.close()
    return len(handles)


# ─────────────────────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────────────────────

def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="qf-bin-compare",
        description="Binary-field comparison tool for QUIC-Fire simulation outputs.",
    )
    p.add_argument("group_a", type=Path, nargs="?", default=None,
                   help="Group directory of tag-project-run subdirs, or a single "
                        "run directory (one containing Output/) for direct "
                        "run-vs-run comparison (side A)")
    p.add_argument("group_b", type=Path, nargs="?", default=None,
                   help="Group directory of tag-project-run subdirs, or a single "
                        "run directory (side B)")
    p.add_argument("--list-products", action="store_true",
                   help="Print the product registry (key, family, shape, gating) and exit.")
    p.add_argument(
        "--families", default=None,
        help="Comma list of families to compare. Legacy: fire,fuel,plume,wind "
             "(the default). Extended: fuelstate,energy,emissions,thermal,"
             "firewinds,quwinds,quvolume,static,events,census, plus 'all' and "
             "'none'. See --list-products.",
    )
    p.add_argument(
        "--projects", default=None,
        help="Comma list of project names to restrict to (default: all common projects).",
    )
    p.add_argument(
        "--products", default=None,
        help="Comma list of product-key globs to ADD to the selection "
             "(fnmatch over registry keys and filename prefixes, e.g. "
             "'qu_wind*_ave,co_emissions'). Combine with --families none to "
             "compare only these.",
    )
    p.add_argument(
        "--exclude", default=None,
        help="Comma list of product-key globs to REMOVE from the selection.",
    )
    p.add_argument(
        "--preset", default=None,
        help=f"Named selection preset: {', '.join(sorted(PRESETS))}.",
    )
    p.add_argument(
        "--config", type=Path, default=None,
        help="Control file (TOML, or JSON by extension/content): [selection] "
             "families/products/exclude/projects, [run] jobs/missing_policy/"
             "json_detail/progress/timesteps/csv_out, [thresholds], and "
             "[product.<key>] per-product role/metric/pass/warn/missing_policy. "
             "Precedence: defaults < preset < config < explicit CLI flags.",
    )
    p.add_argument(
        "--jobs", type=int, default=None,
        help=f"Worker processes (default: min(32, cpu) = {default_jobs()}; 1 = serial).",
    )
    p.add_argument(
        "--missing-policy", choices=("fail", "warn", "ignore"), default=None,
        help="Verdict when an expected verdict-bearing product is absent or "
             "one-sided (crashed-run partial output). Default: fail.",
    )
    p.add_argument(
        "--timesteps", default=None,
        help="Restrict compared frames: all (default), final, verdict, "
             "last:N, every:N (final frame always kept).",
    )
    p.add_argument(
        "--json-detail", choices=("summary", "full"), default=None,
        help="JSON payload for non-legacy products: summary (default) or "
             "full per-frame series.",
    )
    p.add_argument(
        "--csv-out", type=Path, default=None,
        help="Directory to write per-product CSV metric tables into.",
    )
    p.add_argument(
        "--progress", choices=("auto", "none"), default=None,
        help="Progress ticker on stderr (auto = only when stderr is a TTY).",
    )
    p.add_argument(
        "--max-task-bytes", type=int, default=None,
        help="Advanced: per-task working-set budget used by the chunker "
             "(default 8 GiB).",
    )
    p.add_argument(
        "--report", choices=("md", "json", "both"), default="md",
        help="Output format. md = terminal markdown, json = machine-readable, both = print md + write json.",
    )
    p.add_argument(
        "--out", type=Path, default=None,
        help="Output file. If --report json, writes JSON. If --report both, writes JSON to this path.",
    )
    p.add_argument("--no-color", action="store_true", help="Disable ANSI color in terminal output.")
    p.add_argument(
        "--tight", action="store_true",
        help="Strict thresholds for deterministic CUDA-vs-CUDA same-seed comparisons.",
    )
    p.add_argument("--burned-mass-pass", type=float, default=None, help="Override burned-mass PASS threshold (relative).")
    p.add_argument("--burned-mass-warn", type=float, default=None, help="Override burned-mass WARN threshold (relative).")
    p.add_argument("--fuel-mass-pass", type=float, default=None, help="Override fuel-mass PASS threshold (relative).")
    p.add_argument("--fuel-mass-warn", type=float, default=None, help="Override fuel-mass WARN threshold (relative).")
    p.add_argument("-v", "--verbose", action="store_true", help="Verbose logging.")
    p.add_argument("--version", action="version", version=f"qf-bin-compare {VERSION}")
    return p


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def list_products_table() -> str:
    """Human-readable dump of the product registry."""
    lines = [
        f"{'key':<26} {'family':<10} {'shape':<10} {'dt':<3} {'records':<14} "
        f"{'stamp':<7} {'cadence':<15} {'gate':<12} {'role':<6} filename",
        "-" * 132,
    ]
    for s in PRODUCTS.values():
        stamp_demo = {"i5": "NNNNN", "i12": "N" * 12, "thread1": "N"}.get(s.stamp, "")
        fname = f"{s.subdir}/{s.prefix}{stamp_demo}{s.suffix}"
        lines.append(
            f"{s.key:<26} {s.family:<10} {s.shape.value:<10} {s.dtype:<3} "
            f"{s.records.value:<14} {s.stamp:<7} {s.cadence:<15} "
            f"{s.expected_when:<12} {s.verdict_role:<6} {fname}"
        )
    lines.append("-" * 132)
    lines.append(f"{len(PRODUCTS)} products")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    _setup_logging(args.verbose)

    if args.list_products:
        print(list_products_table())
        return 0
    if args.group_a is None or args.group_b is None:
        parser.error("the following arguments are required: group_a, group_b")

    if not _HAVE_SCIPY:
        LOGGER.warning("scipy not available — Hausdorff fallback is O(N^2) and slow")

    sel = resolve_selection(args, parser)
    LOGGER.info("selection: %d products (%s), jobs=%d, missing-policy=%s, timesteps=%s",
                len(sel.product_keys), ",".join(sorted(sel.families)) or "none",
                sel.jobs, sel.missing_policy, sel.timesteps)

    runs_by_proj_a, bare_a = discover_side(args.group_a)
    runs_by_proj_b, bare_b = discover_side(args.group_b)
    if bare_a and bare_b:
        # Direct run-vs-run mode: two bare run dirs always pair with each
        # other. Unify onto one project label: the parsed project when both
        # names agree, else the shared basename, else the literal "run".
        pa = next(iter(runs_by_proj_a))
        pb = next(iter(runs_by_proj_b))
        if pa != pb:
            proj = args.group_a.name if args.group_a.name == args.group_b.name else "run"
            runs_by_proj_a = {proj: [replace(rd, project=proj)
                                     for rd in runs_by_proj_a[pa]]}
            runs_by_proj_b = {proj: [replace(rd, project=proj)
                                     for rd in runs_by_proj_b[pb]]}
        LOGGER.info("direct run-vs-run mode: %s vs %s", args.group_a, args.group_b)
    elif bare_a or bare_b:
        LOGGER.info("bare run dir on side %s — pairing by its project name",
                    "A" if bare_a else "B")
    common_projects = sorted(set(runs_by_proj_a) & set(runs_by_proj_b))
    if sel.projects:
        wanted = set(sel.projects)
        common_projects = [p for p in common_projects if p in wanted]
    if not common_projects:
        LOGGER.error(
            "no common projects between %s and %s (groups need "
            "<tag>-<project>-<index> run subdirs; a bare run dir — one that "
            "itself contains Output/ — is compared directly)",
            args.group_a, args.group_b)
        return 2
    LOGGER.info("comparing %d projects: %s", len(common_projects), ", ".join(common_projects))

    th = Thresholds.tight() if args.tight else Thresholds()
    _CFG_TH_FIELDS = {
        "burned_mass_pass": "burned_mass_rel_pass",
        "burned_mass_warn": "burned_mass_rel_warn",
        "fuel_mass_pass": "fuel_mass_rel_pass",
        "fuel_mass_warn": "fuel_mass_rel_warn",
    }
    for cfg_key, attr in _CFG_TH_FIELDS.items():
        if cfg_key in sel.config_thresholds:
            try:
                setattr(th, attr, float(sel.config_thresholds[cfg_key]))
            except (TypeError, ValueError):
                parser.error(f"--config [thresholds] {cfg_key} must be a number")
    unknown_th = set(sel.config_thresholds) - set(_CFG_TH_FIELDS)
    if unknown_th:
        parser.error(f"--config [thresholds]: unknown keys {sorted(unknown_th)}")
    if args.burned_mass_pass is not None:
        th.burned_mass_rel_pass = args.burned_mass_pass
    if args.burned_mass_warn is not None:
        th.burned_mass_rel_warn = args.burned_mass_warn
    if args.fuel_mass_pass is not None:
        th.fuel_mass_rel_pass = args.fuel_mass_pass
    if args.fuel_mass_warn is not None:
        th.fuel_mass_rel_warn = args.fuel_mass_warn
    policy = (
        "final-timestep" if th.final_timestep_only
        else "worst-of-all-timesteps"
    )
    LOGGER.info(
        "thresholds: burned-mass PASS≤%.2f%%/WARN≤%.2f%%  "
        "fuel-mass PASS≤%.2f%%/WARN≤%.2f%%  policy=%s  "
        "spatial-promotes=%s",
        th.burned_mass_rel_pass * 100, th.burned_mass_rel_warn * 100,
        th.fuel_mass_rel_pass * 100, th.fuel_mass_rel_warn * 100,
        policy, th.spatial_promotes_verdict,
    )

    dx_by_project: dict[str, float] = {}
    opened: list[tuple[str, list[Run], list[Run]]] = []
    unopened: dict[str, ProjectResult] = {}

    for project in common_projects:
        rds_a = runs_by_proj_a[project]
        rds_b = runs_by_proj_b[project]
        open_errors: list[str] = []

        def _open(rd: RunDir) -> Run | None:
            try:
                return Run.open(rd)
            except Exception as exc:
                open_errors.append(f"{rd.path.name}: cannot open run ({exc})")
                return None

        runs_a = [_open(rd) for rd in rds_a]
        runs_b = [_open(rd) for rd in rds_b]
        if open_errors:
            for e in open_errors:
                LOGGER.error("project %s: %s", project, e)
            unopened[project] = ProjectResult.failed(
                project, [rd.path.name for rd in rds_a], [rd.path.name for rd in rds_b],
                open_errors)
            continue
        # All runs for a project should agree on dx; record from first.
        dx_by_project[project] = runs_a[0].dx
        LOGGER.info(
            "project %s: A=%d run(s), B=%d run(s), nx=%d ny=%d dx=%g",
            project, len(runs_a), len(runs_b), runs_a[0].nx, runs_a[0].ny, runs_a[0].dx,
        )
        opened.append((project, runs_a, runs_b))

    progress_on = sel.progress == "auto" and sys.stderr.isatty()
    results = compare_projects(opened, sel, th, progress_on)
    if unopened:
        by_name = {r.project: r for r in results}
        by_name.update(unopened)
        results = [by_name[p] for p in common_projects if p in by_name]

    use_color = (not args.no_color) and sys.stdout.isatty()

    if args.report in ("md", "both"):
        print(render_terminal(results, dx_by_project, use_color=use_color, th=th))
    if args.report in ("json", "both"):
        payload = render_json(results, dx_by_project, sel, th)
        if args.out is not None:
            args.out.write_text(payload)
            LOGGER.info("wrote JSON to %s", args.out)
        elif args.report == "json":
            print(payload)
        else:
            LOGGER.warning("--report both without --out: JSON report discarded "
                           "(pass --out FILE to keep it)")
    if sel.csv_out is not None:
        try:
            n = write_csv(results, sel.csv_out)
            LOGGER.info("wrote %d CSV file(s) to %s", n, sel.csv_out)
        except Exception:
            LOGGER.exception("CSV export failed")

    overall = worst(r.project_verdict for r in results) if results else SKIP
    errored = [r for r in results if r.project_verdict == ERROR]
    if errored:
        LOGGER.error("%d project(s) could not be compared (verdict ERROR, exit %d): %s",
                     len(errored), EXIT_ERROR, "; ".join(
                         f"{r.project}: {_first_error(r)}" for r in errored))
        return EXIT_ERROR
    if overall == FAIL:
        return 1
    return 0


def _first_error(r: ProjectResult) -> str:
    if r.errors:
        return r.errors[0]
    for p in r.pairs:
        for fam, msgs in p.errors.items():
            if msgs:
                return f"{p.run_a} vs {p.run_b} {fam}: {msgs[0]}"
        for key, summ in p.products.items():
            if summ.verdict == ERROR and summ.data_errors:
                return f"{p.run_a} vs {p.run_b} {key}: {summ.data_errors[0]}"
    return "see the report"


if __name__ == "__main__":
    sys.exit(main())
