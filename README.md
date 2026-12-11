# qf-bin-compare

Binary-field regression-comparison tool for QUIC-Fire simulation outputs
(v1.1.0). This file is the reference; for a task-oriented walkthrough
(naming contract, symlink recipes, cookbook invocations, report anatomy,
troubleshooting) see [USAGE.md](USAGE.md).

`qf-bin-compare.py` reads the Fortran-unformatted `.bin` files in
`<run>/Output/` directly, instead of looking at colormap-rendered PlotsFire
PNGs. This produces physical-unit metrics that are platform-independent and
immune to colormap auto-scaling false negatives that plagued the legacy
`qf-compare.py`.

Since v1.0.0 the tool covers the **entire QUIC-Fire binary output surface**
(~50 products — sparse fire-CA arrays, gridded fire/QU fields, multi-record
statics, appended per-QU-step volumes, event lists; see `--list-products`),
driven by a declarative registry whose byte formats follow the QUIC-Fire
binary output layouts. ASCII/CSV/log outputs are out of scope.

## When to use

Run it any time you want to compare two groups of QUIC-Fire runs against
each other — e.g.:

- CPU baselines vs CUDA results (cross-mode regression).
- Two CUDA builds (e.g. before/after a fix).
- Two CUDA runs of the same build (intra-build determinism check).
- Hardware-A vs hardware-B reproducibility.

The default thresholds are calibrated for cross-mode CPU↔CUDA comparison
where per-thread RNG ordering differs by construction. Use `--tight` for
deterministic same-mode comparisons.

## Install

Requires Python 3.11+ (3.12 venv at `testing/.venv` is the project standard):

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`numpy` is required. `scipy` is optional but recommended — without it, the
fire-front Hausdorff metric falls back to a slower pure-numpy implementation.

## Input layout

Each top-level group directory contains one or more run subdirectories named
`<tag>-<project>-<run>`:

```
Baselines/
    linux-Canyon-1/
        QU_simparams.inp     (required — grid dims)
        QUIC_fire.inp        (optional — output flags drive expectedness)
        QU_fileoptions.inp   (optional — QU_velocity/celltype gating)
        Output/ {grid.bin, fire_indexes.bin, mburnt_integ-NNNNN.bin, ...}
    linux-Canyon-2/
CudaRuns/
    cuda-Canyon-1/
    ...
```

Project name and run number are inferred from the directory name. The script
pairs same-project runs across the two groups (all intra-A, intra-B, and
cross pairs). Symlinked run dirs and symlinked `Output/` trees are followed.
Either positional argument may also be a **bare run directory** (one that
itself contains `Output/`): two bare run dirs are compared directly
regardless of their names; a bare run dir against a group pairs by its
parsed project name.
Grid sizing is never guessed: deck dims come from `QU_simparams.inp`, the
sparse-array length and fire-column height from `fire_indexes.bin`, and the
energy/wind vertical extents from `grid.bin`.

## Usage

```sh
# The calibrated CPU-vs-CUDA gate (what the eval harness runs)
python3 qf-bin-compare.py Baselines CudaRuns --families fire,fuel \
    --report both --out report.json --no-color > report.md

# Everything the runs produced, in parallel
python3 qf-bin-compare.py Baselines CudaRuns --families all --jobs 32

# Only specific products
python3 qf-bin-compare.py Baselines CudaRuns --families none \
    --products 'qu_wind*_ave,co_emissions'

# Deterministic same-seed comparison (byte-level expectations)
python3 qf-bin-compare.py CudaRunsA CudaRunsB --tight

# What exists / what would be compared
python3 qf-bin-compare.py --list-products
```

## Selecting what to compare

Three composable controls (precedence: defaults < `--preset` < `--config`
< explicit CLI flags):

- **`--families`** — comma list of product groups. Legacy: `fire` (mburnt),
  `fuel` (fuels-dens), `plume` (qu_wplume), `wind` (qu_wind*_ave) — the
  default, behavior-identical to v0.x. Extended: `fuelstate, energy,
  emissions, thermal, firewinds, quwinds, quvolume, static, events, census`,
  plus `all` and `none`.
- **`--products` / `--exclude`** — fnmatch globs over registry keys and
  filename prefixes, added to / removed from the family selection.
- **`--preset`** — named bundles: `gate` (fire,fuel), `legacy`, `full`,
  `winds`, `emissions`, `statics`.
- **`--timesteps`** — restrict compared frames: `all` (default), `final`,
  `verdict` (exactly the frames the verdict reads), `last:N`, `every:N`.

### The control file (`--config compare.toml`)

TOML (or JSON) with four sections; every CLI flag beats its config
counterpart:

```toml
[selection]
families = ["fire", "fuel", "emissions", "thermal"]
products = ["qu_wind*_ave"]
exclude  = ["airtemperature*"]
projects = ["Canyon", "LineFire"]

[run]
jobs = 64
missing_policy = "warn"          # fail | warn | ignore
json_detail = "summary"          # summary | full
timesteps = "all"

[thresholds]
burned_mass_pass = 0.15
fuel_mass_pass   = 0.05

[product.fuels_moist]            # promote a product to verdict-bearing
role = "gate"
metric = "rel_sum_final"         # rel_sum_final | rel_sum_worst |
pass = 0.05                      # max_abs_diff_worst | rmse_worst | byte_equal
warn = 0.10
```

## Verdict policy

Mass conservation is the final verdict (unchanged since calibration):

1. **Burned-mass relative diff** — worst over the last 3 timesteps. PASS ≤
   15%, WARN ≤ 30%, FAIL otherwise.
2. **Fuel-mass relative diff** — at the **final timestep** only. PASS ≤ 5%,
   WARN ≤ 10%, FAIL otherwise.

Spatial metrics (fire-front Hausdorff, IoU, per-cell RMSE) are reported
alongside but do not promote a verdict on their own (promotable in
`--tight`). **Every non-legacy product is INFO-only by default** — the
calibrated gate cannot shift by adding products — unless a
`[product.<key>]` config table promotes it to `role = "gate"`.

**Missing-output policy (new in 1.0.0):** when the deck's OUTPUT FILES flags
say a verdict-bearing product should exist but it is absent on one side, or
its frame set is a strict subset of the other side's (a crashed run's
partial output), the pair FAILs by default (`--missing-policy
fail|warn|ignore`). Flag-off decks still SKIP; the CUDA port's known
supersets (ungated `fuels-dens`, one-shot `QU_velocity`/`QU_celltype`
record sets, header-only plume merge/removed lineage) are census notes, not
errors. Files in `Output/` that match no known product are reported in a
per-project census line.

## Default vs `--tight`

| Metric | Default (cross-mode) | `--tight` (deterministic) |
|---|---|---|
| burned-mass PASS | ≤ 15% | ≤ 0.1% |
| burned-mass WARN | ≤ 30% | ≤ 1.0% |
| fuel-mass PASS | ≤ 5%  | ≤ 0.1% |
| fuel-mass WARN | ≤ 10% | ≤ 1.0% |
| Verdict timestep | final only | worst-over-all |
| Spatial promotes verdict | no | yes |

## Parallelism

`--jobs N` (default `min(32, cpu)`; `--jobs 1` = serial). Execution is
stamp-major: each task loads every run's file once, groups runs by file
content (same-inode short-circuit, then size + BLAKE2b), parses one
representative per distinct content, and reuses fire-front EDT planes across
pairs. **Output is byte-identical for any `--jobs` value** (tested), and the
JSON deliberately contains no timestamp or worker count, so repeat
invocations over the same inputs are byte-identical too.

Indicative timings (128-thread Threadripper, full-output 300 s reference run,
2×2 runs): legacy gate 0.24 s (v0: 0.50 s wall / 11 s CPU); all ~50 products
1.6 s serial / 0.56 s at `--jobs 32`.

## Output files

- **Markdown** (default, stdout): per-project verdict blocks (byte-compatible
  with v0.x plus one `policy=...` header line, per-product one-liners, and
  presence/census lines).
- **JSON** (`--report json|both`, `--out FILE`): schema v1 — all v0.x keys
  preserved (`projects[].project/verdict`, `overall_verdict`, legacy
  per-frame series), plus additive `products` summaries per pair,
  `missing`/`census` blocks, and top-level `schema/policy/thresholds/
  selection`. Per-frame series for non-legacy products only with
  `--json-detail full`.
- **CSV** (`--csv-out DIR`): one file per product with a row per
  (pair, frame, component).

Exit codes: `0` = no FAIL, `1` = at least one project FAIL, `2` = no common
projects, `3` = at least one project ERROR (checked first: an ERROR exits 3
even when another project FAILs).

**ERROR (new in 1.1.0)** means a verdict-bearing comparison could not be
computed: a task raised, a frame listed in `Output/` could not be read, a
planned timestep produced no result, or a run could not be opened. ERROR
outranks FAIL; it is never a verdict on the data. Where it appears:

- pair: `burned_mass_verdict`/`fire_iou_verdict`/`hausdorff_verdict` ERROR when
  the fire family is incomplete, `fuel_mass_verdict` ERROR when the fuel family
  is; a `--config` gate product with `data_errors` is ERROR; JSON
  `pairs[].errors` = `{family: [reasons]}`;
- project: ERROR when any of its pairs is ERROR, or when its runs could not
  be opened / planned / assembled (then it has no pairs and JSON
  `projects[].errors` lists the reasons; before 1.1.0 such a project was left
  out of the report);
- reports: per-pair reason lines and `ERROR=n` in the summary line (only when
  n > 0, so error-free reports are unchanged), `errors.csv` with `--csv-out`,
  and one log line at level ERROR naming each project and its first reason.

Errors on the INFO-only families (plume, wind) and INFO products are reported
the same way but do not change a verdict, since no verdict reads them.

## Tests

```sh
testing/.venv/bin/python -m unittest discover -s tests -v
```

`tests/gen_fixtures.py` synthesizes a complete tiny-domain run (every record
rule, including the two-record `emissions_distribution`, multi-set packed-3
`QU_velocity`, stream-mode startup winds, and zero-byte contract files).
`tests/golden/qf_bin_compare_v0.py` is the pristine pre-1.0 tool; the
identity tests assert the calibrated gate output is unchanged on equal AND
differing data. Registry tests prove every real full-output filename maps to
exactly one product.

## Changed behaviors vs v0.x (deliberate)

1. The `wind`/`plume` families actually load now — v0.x required a hyphen
   before the stamp, but the real files are hyphenless
   (`qu_windu_ave00100.bin`), so those families silently compared nothing
   (defect T1); QU-grid sizing also used the wrong extent formula (T2:
   correct is `deck_nx × deck_ny × (deck_nz+1)`).
2. Expected-but-missing gate output FAILs by default (T3) — a crashed run
   with partial output can no longer PASS silently.
3. One `policy=...` header line in the report; additive JSON keys; version
   1.0.0.
4. (1.1.0) An error is never a verdict. Before 1.1.0 a task that raised twice
   left its family's series empty or short and the errors were dropped for
   the fire/fuel families: an empty fire series gave burned-mass SKIP, which
   ranks below PASS, so a pair whose fire tasks failed and whose fuel passed
   was **PASS**; a frame that could not be read was skipped with a warning
   and the late-3 window moved to earlier timesteps; a project whose runs
   could not be opened was dropped; all of these exited 0. This happens on
   a FIPS host, where a RHEL Python's OpenSSL-backed `hashlib.blake2b`
   refuses `digest_size` (every task raised; every project SKIP; exit 0).
   Now: ERROR, exit 3, the reasons in every report form. On error-free data
   1.1.0's output equals 1.0.0's apart from the version string (golden tests;
   Baseline-6.1.9 rep groups).

## Limitations

- Only inspects binary outputs (plus presence census). CSV/ASCII/log outputs
  and PNG renderings are out of scope.
- Same-project pairing is by directory name only; the comparison assumes
  both sides ran the same deck (dims mismatches surface as data errors, not
  interpolation).
- Event-list products (`plume_trajectory`, `ignite_selected`, ...) are
  order- and RNG-sensitive; cross-mode they get counts + prefix equality
  only. Numeric equality is meaningful only under `--tight` same-seed runs.
