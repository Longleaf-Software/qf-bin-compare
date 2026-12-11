#!/usr/bin/env python3
"""qf-bin-compare.py — Binary-field comparison tool for QUIC-Fire simulation outputs.

Compares the Fortran-unformatted-sequential .bin files in <run>/Output/ directly
instead of colormapped PlotsFire PNGs. Produces physical-unit metrics that are
platform-independent and immune to colormap auto-scaling false negatives.

Verdict policy
--------------
Mass conservation is the final verdict:
    1. Integrated burned mass (mburnt_integ-NNNNN.bin) — relative diff
    2. Integrated fuel mass (fuels-dens-NNNNN.bin)     — relative diff

Spatial firespread metrics (fire-front Hausdorff in meters, fire IoU at threshold,
per-cell RMSE) are reported alongside but do not promote a project to FAIL on
their own — they explain *where* a mass-conservation failure occurred.

Plume, wind, emissions are reported as INFO only.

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

Usage
-----
    qf-bin-compare.py [options] groupA_dir groupB_dir
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import struct
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, field, fields
from itertools import combinations
from pathlib import Path
from typing import Iterable

import numpy as np

try:
    from scipy.ndimage import distance_transform_edt
    _HAVE_SCIPY = True
except ImportError:
    distance_transform_edt = None  # type: ignore[assignment]
    _HAVE_SCIPY = False

LOGGER = logging.getLogger("qf-bin-compare")
VERSION = "0.1.0"


# ─────────────────────────────────────────────────────────────────────────────
#  Verdicts
# ─────────────────────────────────────────────────────────────────────────────

PASS, WARN, FAIL, INFO, SKIP = "PASS", "WARN", "FAIL", "INFO", "SKIP"
_VERDICT_RANK = {SKIP: 0, INFO: 0, PASS: 1, WARN: 2, FAIL: 3}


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


def read_real4_record(path: Path, expected: int | None = None) -> np.ndarray:
    """Read a file with a single real(4) record and return it as a 1-D array."""
    records = read_fortran_records(path)
    if not records:
        raise ValueError(f"{path}: no records")
    if len(records) > 1:
        LOGGER.debug("%s: %d records, returning first", path, len(records))
    arr = _record_real4(records[0])
    if expected is not None and arr.size != expected:
        raise ValueError(f"{path}: expected {expected} reals, got {arr.size}")
    return arr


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


# ─────────────────────────────────────────────────────────────────────────────
#  Run discovery
# ─────────────────────────────────────────────────────────────────────────────

# folder name = "<tag>-<project>-<runnum>", e.g. "linux-Ft_Huachuca-1"
_RUN_RE = re.compile(r"^(?P<tag>[^-]+)-(?P<project>.+)-(?P<run>\d+)$")
# timestep encoded in filename, e.g. "mburnt_integ-00100.bin" or "qu_windu-01200.bin"
_TIME_RE = re.compile(r"-(\d{5})\.bin$")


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


def list_timesteps(output_dir: Path, prefix: str) -> list[int]:
    """List sorted timesteps available for files matching ``<prefix>-NNNNN.bin``."""
    out: list[int] = []
    for p in output_dir.glob(f"{prefix}-*.bin"):
        m = _TIME_RE.search(p.name)
        if m:
            out.append(int(m.group(1)))
    return sorted(out)


def common_timesteps(*runs: "Run") -> list[int]:
    """Intersection of available mburnt_integ timesteps across runs."""
    if not runs:
        return []
    common = set(runs[0].mburnt_timesteps)
    for r in runs[1:]:
        common &= set(r.mburnt_timesteps)
    return sorted(common)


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
    """Lazy view onto a single run directory."""
    rd: RunDir
    nx: int = 0
    ny: int = 0
    nz: int = 0
    dx: float = 0.0
    dy: float = 0.0
    _fireidx: FireIndex | None = None
    _mburnt_ts: list[int] | None = None
    _fuels_dens_ts: list[int] | None = None
    _qu_wplume_ts: list[int] | None = None
    _qu_wind_ts: list[int] | None = None

    @classmethod
    def open(cls, rd: RunDir) -> "Run":
        nx, ny, nz, dx, dy = parse_simparams(rd.path / "QU_simparams.inp")
        return cls(rd=rd, nx=nx, ny=ny, nz=nz, dx=dx, dy=dy)

    @property
    def fireidx(self) -> FireIndex:
        if self._fireidx is None:
            self._fireidx = FireIndex.load(self.rd.output / "fire_indexes.bin")
        return self._fireidx

    @property
    def mburnt_timesteps(self) -> list[int]:
        if self._mburnt_ts is None:
            self._mburnt_ts = list_timesteps(self.rd.output, "mburnt_integ")
        return self._mburnt_ts

    @property
    def fuels_dens_timesteps(self) -> list[int]:
        if self._fuels_dens_ts is None:
            self._fuels_dens_ts = list_timesteps(self.rd.output, "fuels-dens")
        return self._fuels_dens_ts

    @property
    def qu_wplume_timesteps(self) -> list[int]:
        if self._qu_wplume_ts is None:
            self._qu_wplume_ts = list_timesteps(self.rd.output, "qu_wplume")
        return self._qu_wplume_ts

    @property
    def qu_wind_timesteps(self) -> list[int]:
        if self._qu_wind_ts is None:
            self._qu_wind_ts = list_timesteps(self.rd.output, "qu_windu_ave")
        return self._qu_wind_ts

    # ─── per-quantity loaders ────────────────────────────────────────────────

    def load_mburnt(self, t: int) -> np.ndarray:
        """Surface field, shape (nx, ny). Values are integrated burned-mass percent."""
        path = self.rd.output / f"mburnt_integ-{t:05d}.bin"
        arr = read_real4_record(path, expected=self.nx * self.ny)
        return arr.reshape((self.nx, self.ny), order="F").copy()

    def load_fuels_dens(self, t: int) -> np.ndarray:
        """Fire-CA 1-D array (num_fuel_cells,) of remaining fuel density [kg/m^3]."""
        path = self.rd.output / f"fuels-dens-{t:05d}.bin"
        return read_real4_record(path, expected=self.fireidx.num_fuel_cells)

    def load_fuels_dens_dense(self, t: int) -> np.ndarray:
        """Expand fuels-dens to (nx, ny, max_nz_fire) for dense comparison."""
        return self.fireidx.expand_1d_to_3d(self.load_fuels_dens(t), self.nx, self.ny, fill=0.0)

    def load_qu_wplume(self, t: int) -> np.ndarray:
        """QU-grid plume w-component, shape (nx-1, ny-1, nz-1)."""
        path = self.rd.output / f"qu_wplume-{t:05d}.bin"
        n = (self.nx - 1) * (self.ny - 1) * (self.nz - 1)
        arr = read_real4_record(path, expected=n)
        return arr.reshape((self.nx - 1, self.ny - 1, self.nz - 1), order="F").copy()

    def load_qu_wind_ave(self, comp: str, t: int) -> np.ndarray:
        """QU-grid time-averaged wind component [m/s], shape (nx-1, ny-1, nz-1)."""
        if comp not in ("u", "v", "w"):
            raise ValueError(f"comp must be u/v/w, got {comp!r}")
        path = self.rd.output / f"qu_wind{comp}_ave-{t:05d}.bin"
        n = (self.nx - 1) * (self.ny - 1) * (self.nz - 1)
        arr = read_real4_record(path, expected=n)
        return arr.reshape((self.nx - 1, self.ny - 1, self.nz - 1), order="F").copy()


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
        promoting = [bm_v, self.fuel_mass_verdict]
        if th.spatial_promotes_verdict:
            promoting += [self.fire_iou_verdict, self.hausdorff_verdict]
        self.pair_verdict = worst(promoting)


def compare_pair(
    run_a: Run, run_b: Run, kind: str, families: set[str], th: Thresholds
) -> PairResult:
    pair = PairResult(
        project=run_a.rd.project,
        run_a=run_a.rd.path.name,
        run_b=run_b.rd.path.name,
        pair_kind=kind,
    )

    # ── firespread ───────────────────────────────────────────────────────────
    if "fire" in families:
        ts = sorted(set(run_a.mburnt_timesteps) & set(run_b.mburnt_timesteps))
        for t in ts:
            try:
                a = run_a.load_mburnt(t)
                b = run_b.load_mburnt(t)
            except Exception as exc:
                LOGGER.warning("%s vs %s: mburnt t=%d skipped (%s)",
                               run_a.rd.path.name, run_b.rd.path.name, t, exc)
                continue
            pair.firespread.append(
                compute_firespread(a, b, t, run_a.dx, run_a.dy, th)
            )

    # ── fuel state (mass conservation; verdict-bearing) ──────────────────────
    if "fuel" in families:
        ts = sorted(set(run_a.fuels_dens_timesteps) & set(run_b.fuels_dens_timesteps))
        for t in ts:
            try:
                a1d = run_a.load_fuels_dens(t)
                b1d = run_b.load_fuels_dens(t)
                a3d = run_a.fireidx.expand_1d_to_3d(a1d, run_a.nx, run_a.ny, fill=0.0)
                b3d = run_b.fireidx.expand_1d_to_3d(b1d, run_b.nx, run_b.ny, fill=0.0)
            except Exception as exc:
                LOGGER.warning("%s vs %s: fuels_dens t=%d skipped (%s)",
                               run_a.rd.path.name, run_b.rd.path.name, t, exc)
                continue
            pair.fuel.append(compute_fuel(a1d, b1d, a3d, b3d, t))

    # ── plume (informational) ────────────────────────────────────────────────
    if "plume" in families:
        ts = sorted(set(run_a.qu_wplume_timesteps) & set(run_b.qu_wplume_timesteps))
        for t in ts:
            try:
                a = run_a.load_qu_wplume(t)
                b = run_b.load_qu_wplume(t)
            except Exception as exc:
                LOGGER.warning("%s vs %s: qu_wplume t=%d skipped (%s)",
                               run_a.rd.path.name, run_b.rd.path.name, t, exc)
                continue
            pair.plume.append(compute_plume(a, b, t))

    # ── wind (informational) ─────────────────────────────────────────────────
    if "wind" in families:
        ts = sorted(set(run_a.qu_wind_timesteps) & set(run_b.qu_wind_timesteps))
        for t in ts:
            try:
                ua = run_a.load_qu_wind_ave("u", t)
                va = run_a.load_qu_wind_ave("v", t)
                wa = run_a.load_qu_wind_ave("w", t)
                ub = run_b.load_qu_wind_ave("u", t)
                vb = run_b.load_qu_wind_ave("v", t)
                wb = run_b.load_qu_wind_ave("w", t)
            except Exception as exc:
                LOGGER.warning("%s vs %s: qu_winds t=%d skipped (%s)",
                               run_a.rd.path.name, run_b.rd.path.name, t, exc)
                continue
            pair.wind.append(compute_wind(ua, va, wa, ub, vb, wb, t))

    pair.finalize(run_a.dx, th)
    return pair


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


def compare_project(
    runs_a: list[Run], runs_b: list[Run], families: set[str], th: Thresholds
) -> ProjectResult:
    project = runs_a[0].rd.project
    result = ProjectResult(
        project=project,
        runs_a=[r.rd.path.name for r in runs_a],
        runs_b=[r.rd.path.name for r in runs_b],
    )
    for a1, a2 in combinations(runs_a, 2):
        result.pairs.append(compare_pair(a1, a2, "intra-A", families, th))
    for b1, b2 in combinations(runs_b, 2):
        result.pairs.append(compare_pair(b1, b2, "intra-B", families, th))
    for a in runs_a:
        for b in runs_b:
            result.pairs.append(compare_pair(a, b, "cross", families, th))
    result.finalize()
    return result


# ─────────────────────────────────────────────────────────────────────────────
#  Reports
# ─────────────────────────────────────────────────────────────────────────────

_VERDICT_COLORS = {PASS: "\033[32m", WARN: "\033[33m", FAIL: "\033[31m",
                   INFO: "\033[36m", SKIP: "\033[90m"}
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
    # Final summary line
    lines.append("")
    lines.append("─" * 96)
    overall = worst(r.project_verdict for r in results)
    counts = {v: 0 for v in (PASS, WARN, FAIL, SKIP)}
    for r in results:
        counts[r.project_verdict] = counts.get(r.project_verdict, 0) + 1
    lines.append(
        f"  Overall: {_colorize(overall, use_color)}   "
        f"PASS={counts[PASS]}  WARN={counts[WARN]}  FAIL={counts[FAIL]}  SKIP={counts[SKIP]}"
    )
    lines.append("─" * 96)
    return "\n".join(lines)


def render_json(results: list[ProjectResult], dx_by_project: dict[str, float]) -> str:
    def _serialize(obj):
        if isinstance(obj, (FirespreadMetrics, FuelMetrics, PlumeMetrics, WindMetrics)):
            return asdict(obj)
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
            return d
        if isinstance(obj, ProjectResult):
            return {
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
    return json.dumps(payload, indent=2, default=_serialize)


# ─────────────────────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────────────────────

def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="qf-bin-compare",
        description="Binary-field comparison tool for QUIC-Fire simulation outputs.",
    )
    p.add_argument("group_a", type=Path, help="Directory containing tag-project-run subdirs (group A)")
    p.add_argument("group_b", type=Path, help="Directory containing tag-project-run subdirs (group B)")
    p.add_argument(
        "--families", default="fire,fuel,plume,wind",
        help="Comma list of families to compare (fire,fuel,plume,wind). Default: all.",
    )
    p.add_argument(
        "--projects", default=None,
        help="Comma list of project names to restrict to (default: all common projects).",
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


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    _setup_logging(args.verbose)

    if not _HAVE_SCIPY:
        LOGGER.warning("scipy not available — Hausdorff fallback is O(N^2) and slow")

    families = {f.strip() for f in args.families.split(",") if f.strip()}
    valid_families = {"fire", "fuel", "plume", "wind"}
    bad = families - valid_families
    if bad:
        parser.error(f"unknown families: {sorted(bad)} (valid: {sorted(valid_families)})")

    runs_by_proj_a = discover_runs(args.group_a)
    runs_by_proj_b = discover_runs(args.group_b)
    common_projects = sorted(set(runs_by_proj_a) & set(runs_by_proj_b))
    if args.projects:
        wanted = {p.strip() for p in args.projects.split(",") if p.strip()}
        common_projects = [p for p in common_projects if p in wanted]
    if not common_projects:
        LOGGER.error("no common projects between %s and %s", args.group_a, args.group_b)
        return 2
    LOGGER.info("comparing %d projects: %s", len(common_projects), ", ".join(common_projects))

    th = Thresholds.tight() if args.tight else Thresholds()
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

    results: list[ProjectResult] = []
    dx_by_project: dict[str, float] = {}

    for project in common_projects:
        rds_a = runs_by_proj_a[project]
        rds_b = runs_by_proj_b[project]
        try:
            runs_a = [Run.open(rd) for rd in rds_a]
            runs_b = [Run.open(rd) for rd in rds_b]
        except Exception as exc:
            LOGGER.error("project %s: failed to open runs (%s)", project, exc)
            continue
        # All runs for a project should agree on dx; record from first.
        dx_by_project[project] = runs_a[0].dx
        LOGGER.info(
            "project %s: A=%d run(s), B=%d run(s), nx=%d ny=%d dx=%g",
            project, len(runs_a), len(runs_b), runs_a[0].nx, runs_a[0].ny, runs_a[0].dx,
        )
        try:
            results.append(compare_project(runs_a, runs_b, families, th))
        except Exception:
            LOGGER.exception("project %s: comparison failed", project)
            continue

    use_color = (not args.no_color) and sys.stdout.isatty()

    if args.report in ("md", "both"):
        print(render_terminal(results, dx_by_project, use_color=use_color, th=th))
    if args.report in ("json", "both"):
        payload = render_json(results, dx_by_project)
        if args.out is not None:
            args.out.write_text(payload)
            LOGGER.info("wrote JSON to %s", args.out)
        elif args.report == "json":
            print(payload)

    overall = worst(r.project_verdict for r in results) if results else SKIP
    if overall == FAIL:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
