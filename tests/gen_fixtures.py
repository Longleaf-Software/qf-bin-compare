"""Synthetic tiny-domain fixture generator for qf-bin-compare tests.

Writes a complete, valid QUIC-Fire run directory on a 6x5x4 deck grid covering
EVERY registry record rule: sparse (NF,) singles, the two-record
emissions_distribution, gridded fire 2-D/3-D, QU 3-D, multi-set packed-3
QU_velocity, appended int QU_celltype, QU_vegetation pairs, statics (grid.bin
flat 5-record, QF_elevation 4-record, fire_indexes 4xint), homogeneous and
paired event lists, an access='stream' startup file, and the zero-byte
contract files. Content is a deterministic function of (product, stamp), so
two generated runs are byte-identical unless perturbed.

Formats follow the QUIC-Fire output byte format; hyphen rule preserved
verbatim (windu00010.bin vs fuels-dens-00010.bin vs surfEnergy00010.bin).
"""
from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np

DECK_NX, DECK_NY, DECK_NZ = 6, 5, 4
DX = DY = 2.0
NXI, NYI, NZI = DECK_NX + 1, DECK_NY + 1, DECK_NZ + 2   # internal grid
QU_SHAPE = (DECK_NX, DECK_NY, DECK_NZ + 1)              # QU output extent
NE = 3                                                  # nz_en2atmos
NW = 1                                                  # nz_winds
STAMPS = (0, 10, 20)
SURF_STAMPS = (0, 1, 2, 3)

# Sparse fire-CA layout: full 6x5 surface at k=1 plus 4 cells at k=2 -> NF=34
_SURF = [(i, j, 1) for j in range(1, DECK_NY + 1) for i in range(1, DECK_NX + 1)]
_UPPER = [(1, 1, 2), (2, 1, 2), (1, 2, 2), (3, 4, 2)]
IJK = _SURF + _UPPER
NF = len(IJK)
MAX_K = 2


def _rec(f, payload: bytes) -> None:
    f.write(struct.pack("<i", len(payload)))
    f.write(payload)
    f.write(struct.pack("<i", len(payload)))


def _f4(vals) -> bytes:
    return np.asarray(vals, dtype="<f4").tobytes()


def _i4(vals) -> bytes:
    return np.asarray(vals, dtype="<i4").tobytes()


def _field(key: str, stamp: int, n: int) -> np.ndarray:
    """Deterministic, product- and stamp-distinct synthetic values."""
    seed = zlib.crc32(f"{key}:{stamp}".encode()) % 1000
    base = np.arange(n, dtype="<f4")
    return (base * 0.25 + seed * 0.01 + stamp).astype("<f4")


def write_inputs(run_dir: Path, *, flag7: int = 2, flag9: int = 1,
                 flag3: int = 1) -> None:
    (run_dir / "QU_simparams.inp").write_text(
        f"{DECK_NX}\t\t! nx\n{DECK_NY}\t\t! ny\n{DECK_NZ}\t\t! nz\n"
        f"{DX}\t\t! dx\n{DY}\t\t! dy\n1\t\t! vertical stretching\n"
    )
    flags = [1, 1, flag3, 1, 1, 1, flag7, 1, flag9, 0, 3, 1, 1]
    flag_lines = "\n".join(f"{v}\t\t! flag {i + 1}" for i, v in enumerate(flags))
    (run_dir / "QUIC_fire.inp").write_text(
        "1\t\t! fire flag\n"
        "222\t\t! rng seed\n"
        "! FIRE TIMES\n"
        "1653321600\t! ignition unix time\n"
        "3\t\t! sim time\n"
        "1\t\t! fire dt\n"
        "1\t\t! fire steps per qu update\n"
        "1\t\t! line 8 fire vars\n"
        "1\t\t! line 9 inst winds\n"
        "1\t\t! line 10 emissions\n"
        "1\t\t! line 11 ave winds\n"
        "! FIRE GRID\n"
        "2\t\t! vertical layers of fire grid cells\n"
        "0\t\t! stretching\n"
        "! OUTPUT FILES\n"
        f"{flag_lines}\n"
        "! AUTOKILL\n"
        "0\t\t! autokill\n"
    )
    (run_dir / "QU_fileoptions.inp").write_text(
        "\n2   !output data file format flag (1=ascii, 2=binary, 3=both)\n"
        "0   !uofield\n0   !uosensorfield\n0   !staggered\n1   !gen startup\n"
    )


def write_run(run_dir: Path, *, perturb: dict[str, float] | None = None,
              drop: set[str] | None = None, **input_kw) -> None:
    """Write a full synthetic run. perturb={key: delta} adds delta to the first
    payload value of that product's LAST frame; drop={key,...} omits products.
    Keys match the qf-bin-compare registry."""
    perturb = perturb or {}
    drop = drop or set()
    out = run_dir / "Output"
    out.mkdir(parents=True, exist_ok=True)
    write_inputs(run_dir, **input_kw)

    def _delta(key: str, stamp: int, arr: np.ndarray) -> np.ndarray:
        if key in perturb and stamp in (STAMPS[-1], -1):
            arr = arr.copy()
            arr.flat[0] += np.float32(perturb[key])
        return arr

    def sparse(name_prefix: str, key: str, stamps=STAMPS, sep=True) -> None:
        if key in drop:
            return
        for t in stamps:
            with open(out / f"{name_prefix}{t:05d}.bin", "wb") as f:
                _rec(f, _f4(_delta(key, t, _field(key, t, NF))))

    def fixed_sparse(name: str, key: str) -> None:
        if key in drop:
            return
        with open(out / name, "wb") as f:
            _rec(f, _f4(_delta(key, -1, _field(key, 0, NF))))

    # Group A — sparse products
    sparse("fuels-dens-", "fuels_dens")
    sparse("fuels-moist-", "fuels_moist")
    sparse("fire-reaction_rate-", "fire_reaction_rate")
    sparse("fire-avg_en_to_fuels-", "fire_avg_en_to_fuels")
    fixed_sparse("fire-max_en_to_fuels.bin", "fire_max_en_to_fuels")
    sparse("thermalradiation-", "thermalradiation")
    sparse("thermaldose-", "thermaldose")
    sparse("airtemperature-", "airtemperature")
    sparse("flamelength-", "flamelength")
    sparse("pm_emissions-", "pm_emissions")
    sparse("co_emissions-", "co_emissions")
    sparse("water_emissions-", "water_emissions")
    if "emissions_distribution" not in drop:
        for t in STAMPS:
            with open(out / f"emissions_distribution-{t:05d}.bin", "wb") as f:
                _rec(f, _f4(_delta("emissions_distribution", t,
                                   _field("mu", t, NF))))
                _rec(f, _f4(_field("sigma", t, NF)))
    fixed_sparse("fuels_SAV.bin", "fuels_sav")
    fixed_sparse("fuels_patch.bin", "fuels_patch")
    fixed_sparse("fuels_gap.bin", "fuels_gap")

    # Group B — fire-grid 2-D
    plane_n = DECK_NX * DECK_NY
    if "mburnt_integ" not in drop:
        for t in STAMPS:
            # ramp up burned % over time so fire masks are non-trivial
            base = _field("mburnt_integ", t, plane_n) % 4.0
            base[: 4 + t // 10] = 50.0
            with open(out / f"mburnt_integ-{t:05d}.bin", "wb") as f:
                _rec(f, _f4(_delta("mburnt_integ", t, base)))
    if "surf_energy" not in drop:
        for t in SURF_STAMPS:
            with open(out / f"surfEnergy{t:05d}.bin", "wb") as f:
                _rec(f, _f4(_field("surf_energy", t, plane_n)))
    for name, key in (("groundfuelheight.bin", "groundfuelheight"),
                      ("totalinitialfuelheight.bin", "totalinitialfuelheight")):
        if key not in drop:
            with open(out / name, "wb") as f:
                _rec(f, _f4(_delta(key, -1, _field(key, 0, plane_n))))

    # Group C — fire-grid 3-D
    for prefix, key, z in (("fire-energy_to_atmos-", "fire_energy_to_atmos", NE),
                           ("fire-avg_en_to_atmos-", "fire_avg_en_to_atmos", NE)):
        if key not in drop:
            for t in STAMPS:
                with open(out / f"{prefix}{t:05d}.bin", "wb") as f:
                    _rec(f, _f4(_delta(key, t, _field(key, t, plane_n * z))))
    for comp in "uvw":
        key = f"wind{comp}"
        if key not in drop:
            for t in STAMPS:
                with open(out / f"wind{comp}{t:05d}.bin", "wb") as f:
                    _rec(f, _f4(_delta(key, t, _field(key, t, plane_n * (NW + 1)))))

    # Group D — QU-grid 3-D (no separator)
    qu_n = int(np.prod(QU_SHAPE))
    for prefix, key in (("qu_windu", "qu_windu"), ("qu_windv", "qu_windv"),
                        ("qu_windw", "qu_windw"), ("qu_wplume", "qu_wplume"),
                        ("qu_windu_ave", "qu_windu_ave"),
                        ("qu_windv_ave", "qu_windv_ave"),
                        ("qu_windw_ave", "qu_windw_ave"),
                        ("undisturbed_", "undisturbed")):
        if key in drop:
            continue
        for t in STAMPS:
            with open(out / f"{prefix}{t:05d}.bin", "wb") as f:
                _rec(f, _f4(_delta(key, t, _field(key, t, qu_n))))
    if "qu_velocity" not in drop:            # TWO packed-3 record sets
        with open(out / "QU_velocity.bin", "wb") as f:
            for s in range(2):
                u = _field("qu_velocity_u", s, qu_n)
                if s == 1:
                    u = _delta("qu_velocity", -1, u)
                _rec(f, _f4(np.concatenate([u, _field("qu_velocity_v", s, qu_n),
                                            _field("qu_velocity_w", s, qu_n)])))
    if "qu_celltype" not in drop:            # TWO int record sets
        with open(out / "QU_celltype.bin", "wb") as f:
            for s in range(2):
                vals = (np.arange(qu_n, dtype="<i4") % 3) + s
                if s == 1 and "qu_celltype" in perturb:
                    vals = vals.copy()
                    vals.flat[0] += int(perturb["qu_celltype"])
                _rec(f, _i4(vals))
    if "qu_vegetation" not in drop:          # ustar/atten pairs, 2 sets
        with open(out / "QU_vegetation.bin", "wb") as f:
            for s in range(2):
                _rec(f, _f4(_field("qu_veg_ustar", s, plane_n)))
                _rec(f, _f4(_field("qu_veg_atten", s, qu_n)))
    if "qu_undisturbed" not in drop:
        (out / "QU_undisturbed.bin").write_bytes(b"")
    if "qu_startup_wind" not in drop:        # access='stream', no markers
        sf = run_dir / "StartupFiles"
        sf.mkdir(exist_ok=True)
        n_int = NXI * NYI * NZI
        (sf / "qu_StartupWind000000000042.bin").write_bytes(
            _f4(_field("qu_startup", 0, 3 * n_int)))

    # Group E — statics
    if "grid" not in drop:                   # flat fire variant: 5 records
        with open(out / "grid.bin", "wb") as f:
            _rec(f, _f4(np.linspace(0.0, 5.0, NZI)))          # z
            _rec(f, _f4(np.linspace(0.5, 5.5, NZI)))          # zm
            _rec(f, _i4([NE]))                                # nz_en2atmos
            _rec(f, _f4(np.linspace(0.0, 3.0, NE + 1)))       # z_en2atmos
            _rec(f, _i4([NW]))                                # nz_winds
    if "qf_elevation" not in drop:           # 4 records, (deck+2)^2 planes
        hn = (DECK_NX + 2) * (DECK_NY + 2)
        with open(out / "QF_elevation.bin", "wb") as f:
            _rec(f, _f4([0.0]))
            _rec(f, _f4(_delta("qf_elevation", -1, _field("elev_h", 0, hn))))
            _rec(f, _f4(_field("elev_dhdx", 0, hn)))
            _rec(f, _f4(_field("elev_dhdy", 0, hn)))
    if "fire_indexes" not in drop:           # 4 int records, ijk column-major
        ijk = np.asarray(IJK, dtype="<i4")
        cell_index = np.arange(1, NF + 1, dtype="<i4")
        with open(out / "fire_indexes.bin", "wb") as f:
            _rec(f, _i4([NF]))
            _rec(f, _i4([MAX_K]))
            _rec(f, _i4(cell_index))
            _rec(f, ijk.flatten(order="F").tobytes())

    # Group F — event lists
    if "ignite_selected" not in drop:        # 4xi4 per record
        with open(out / "ignite_selected.dat", "wb") as f:
            for k, (i, j, kz) in enumerate(IJK[:5]):
                _rec(f, _i4([i, j, kz, k]))
    if "plume_trajectory" not in drop:       # 72-byte records
        with open(out / "plume_trajectory.bin", "wb") as f:
            for pid in range(4):
                _rec(f, _i4([pid, 1]) + _f4(_field("ptraj", pid, 15)) + _i4([2]))
    for name, key in (("plume_mergetrajectory.bin", "plume_mergetrajectory"),
                      ("plume_removed.bin", "plume_removed")):
        if key not in drop:
            with open(out / name, "wb") as f:
                for k in range(2):
                    _rec(f, _i4([k, k + 1, 7]))
    if "plumes_to_outer" not in drop:        # alternating i4 / 41xf4 pairs
        with open(out / "plumes_to_outer.bin", "wb") as f:
            for pid in range(2):
                _rec(f, _i4([10 + pid]))
                _rec(f, _f4(_field("pouter", pid, 41)))

    # Census stubs + known text files
    if "firebrands_traj_stub" not in drop:
        (out / "firebrabrands_traj_1.bin").write_bytes(b"")
    (out / "output_times.txt").write_text("0 10 20\n0 10 20\n0 10 20\n0 10 20\n")
    (out / "total_mass_burnt.csv").write_text("t,mass\n0,0.0\n")


def build_group(root: Path, tag: str, project: str, n_runs: int,
                **run_kw) -> Path:
    """Create <root>/<tag>-<project>-<n> run dirs (identical unless run_kw)."""
    root.mkdir(parents=True, exist_ok=True)
    for n in range(1, n_runs + 1):
        write_run(root / f"{tag}-{project}-{n}", **run_kw)
    return root


if __name__ == "__main__":
    import sys
    build_group(Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/qfsynth"),
                "linux", "Synth", 2)
    print("wrote synthetic group")
