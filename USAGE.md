# qf-bin-compare — usage guide

A task-oriented walkthrough for `qf-bin-compare.py` (v1.1.0). Reference
material (product registry, thresholds, JSON schema, changed behaviors) lives
in [README.md](README.md); this guide is about *doing things*.

```sh
# from the repository root, with the requirements.txt packages installed
V=python3
QFC=testing/qf-compare/qf-bin-compare.py
```

---

## 1. Input layout — the naming contract

The two positional arguments are **group directories**. A group contains one
or more **run directories**, and a run directory must be named:

```
<tag>-<project>-<index>
```

| Part | Rules | Examples |
|---|---|---|
| `tag` | **Any label with no hyphen in it.** It is *not* restricted to `linux`/`mac` — those are just the historical baseline tags. Tags do **not** need to match between the two groups. | `linux`, `mac`, `cuda`, `cpu`, `gpu0`, `nvfhost` |
| `project` | The deck name. May contain hyphens and underscores. Pairing across the two groups is **by project name only**. | `Canyon`, `Ft_Huachuca`, `flat_soak_heavy_tall_fast_wild_tr1` |
| `index` | **Required.** A run/replicate number. Leading zeros are fine (`-01` ≡ `-1`). | `1`, `2`, `3` |

The tag prefix and the trailing index are required **for run dirs inside a
group**. All three parts must be present: a group member named just
`Canyon-1` or `Canyon` is silently ignored. A hyphen inside the tag shifts
the split (`my-tag-Canyon-1` parses as project `tag-Canyon`), so keep tags
hyphen-free. **Bare run directories passed directly bypass the naming rules
entirely** — see below.

Each run directory must contain:

- `QU_simparams.inp` — **required** (grid dimensions);
- `Output/` with the `.bin` products — **required** (a matching name without
  `Output/` is skipped with a warning);
- `QUIC_fire.inp`, `QU_fileoptions.inp` — optional but recommended: the
  OUTPUT FILES flags drive the missing-output policy. Without them the tool
  falls back to presence-based behavior (absent-on-both-sides = SKIP);
- `Output/fire_indexes.bin` (for the sparse fuel products) and
  `Output/grid.bin` (for energy / fire-grid wind extents) — written by every
  normal run.

Symlinks are followed everywhere — both symlinked run dirs and a symlinked
`Output/`.

### Comparing runs that aren't named like that

**Bare run dirs are accepted directly.** If a path you pass itself contains
an `Output/` tree, it is treated as a single run rather than a group — no
naming rules apply, any two run directories compare against each other
as-is:

```sh
$V $QFC /path/to/runBefore /path/to/runAfter --tight
```

Mixing works too: a bare run dir against a group pairs by the run dir's
parsed `<tag>-<project>-<index>` name (or its basename), so it must match a
project in the group — otherwise you get the exit-2 "no common projects".

For anything more elaborate (several replicates with arbitrary names), build
a throwaway group of symlinks — exactly what the det-mode harness and the
gate scripts do:

```sh
mkdir -p /tmp/cmp/gA /tmp/cmp/gB
ln -s /path/to/my_reference_run /tmp/cmp/gA/ref-MyCase-1
ln -s /path/to/my_candidate_run /tmp/cmp/gB/cand-MyCase-1
$V $QFC /tmp/cmp/gA /tmp/cmp/gB --families fire,fuel
```

The project name you invent (`MyCase`) just has to match between the two
links.

### How runs pair up

For each project present in both groups the tool compares **every** pair:
all A-vs-A pairs (intra-A variability), all B-vs-B pairs (intra-B), and the
full A×B cross product. The project verdict comes from the **cross** pairs
only; intra verdicts are reported as noise-floor context. One run per side is
fine — you simply get a single cross pair and SKIPped intra rows.

---

## 2. Common tasks

### Gate a CUDA eval against baselines (what the harness runs)

```sh
$V $QFC /path/to/Baseline "$EVALDIR" \
    --families fire,fuel --projects Canyon,LineFire \
    --report both --out "$EVALDIR/qf-bin-compare.json" --no-color \
    | tee "$EVALDIR/qf-bin-compare.txt"
echo "gate_rc=${PIPESTATUS[0]}"      # 0 = no FAIL, 1 = ≥1 FAIL, 2 = no common projects
```

### Prove a change is neutral (deterministic builds)

```sh
$V $QFC groupBefore groupAfter --tight
```

`--tight` expects bit-level agreement: worst-over-all-timesteps, 0.1%/1%
thresholds, spatial metrics promote the verdict. Identical files short-circuit
through the content-digest fastpath, so a fully neutral change verifies in
seconds even with full output enabled.

### Compare everything the runs produced

```sh
$V $QFC groupA groupB --families all --jobs 32
```

Every product found on both sides is compared; products the deck never wrote
are SKIPped. Non-legacy products are **INFO-only** — they never change the
gate verdict unless you promote them (below).

### Compare only what you care about

```sh
# family bundles
$V $QFC gA gB --families emissions,thermal
# preset shorthands: gate | legacy | full | winds | emissions | statics
$V $QFC gA gB --preset winds
# exact products (globs over registry keys / filename prefixes)
$V $QFC gA gB --families none --products 'qu_wind*_ave,co_emissions'
# everything except one noisy product
$V $QFC gA gB --families all --exclude 'airtemperature*'
# what exists, with shapes and gating
$V $QFC --list-products
```

### Restrict the compared frames (big decks, quick checks)

```sh
$V $QFC gA gB --families fire,fuel --timesteps verdict   # only the frames the verdict reads
$V $QFC gA gB --families all --timesteps every:5         # every 5th frame + the final one
```

### Promote a product to verdict-bearing

```toml
# compare.toml
[product.co_emissions]
role = "gate"
metric = "rel_sum_final"     # or rel_sum_worst | max_abs_diff_worst | rmse_worst | byte_equal
pass = 0.05
warn = 0.10
```

```sh
$V $QFC gA gB --families emissions --config compare.toml    # exit 1 if it fails
```

A config file can also carry the selection, thresholds, jobs, and missing
policy — see README §control file. Precedence: defaults < `--preset` <
`--config` < explicit CLI flags.

### Crashed / incomplete runs

If the deck flags say a verdict-bearing product should exist but one side has
none of it — or only a strict subset of the other side's frames (the
signature of a run that died mid-simulation) — the pair **FAILs** by default.
Soften with `--missing-policy warn` or `ignore`. Flag-off decks (e.g.
FtStewart writes no `mburnt_integ`) still SKIP cleanly.

### Export for spreadsheets / notebooks

```sh
$V $QFC gA gB --families all --csv-out ./csv     # one CSV per product
$V $QFC gA gB --families all --report both --out full.json --json-detail full
```

`--json-detail full` includes per-frame series for every product (default is
compact summaries; legacy fire/fuel/plume/wind series are always full).

---

## 3. Reading the report

```
  policy=final-timestep   burned-mass PASS≤15.00%/WARN≤30.00% ...      ← verdict policy in force
▌ Canyon  →  PASS                                                      ← project verdict (= cross verdict)
   Runs A: linux-Canyon-1, ...    Runs B: cuda-Canyon-1, ...    dx=2 m
   Intra-A: PASS   Intra-B: PASS   Cross:   PASS                       ← intra rows = noise-floor context
   Worst cross-pair: linux-Canyon-1 ↔ cuda-Canyon-1
     burned-mass rel diff:    9.60%  @ t=590s (late-3 worst)  [PASS]   ← verdict-bearing
     fuel-mass rel diff:      2.99%  @ t=600s (final)  [PASS]          ← verdict-bearing
     fire IoU (1 − iou):    0.1083   @ t=580s   [INFO]                 ← spatial context
     co_emissions             relΣ   3.60% (final)  max|Δ| 559 ...     ← per-product INFO lines
     presence: fuels_dens — partial (a=31 frames, b=15)                ← missing-output findings
   census: cuda-Canyon-1 has 1 unknown binary file(s): mystery.bin     ← unregistered outputs
  Overall: PASS   PASS=12  WARN=0  FAIL=0  SKIP=0
```

- `(final)` / `(late-3 worst)` labels say which frames drove the verdict;
  `worst ... [INFO]` alongside shows the worst value over the whole run.
- `(once)` marks unstamped products (statics, one-shot volumes).
- `N frames (M eq)` = frames compared (byte-identical). On `--tight`
  self-checks expect `M == N`.
- Exit codes: `0` PASS/WARN/SKIP, `1` any FAIL, `2` no common projects, `3` any
  ERROR (a comparison could not be computed; the reasons are in the report).
  ERROR is checked first. A gate must treat anything but 0/1 as "no verdict".
- The human report goes to **stdout**; logs and the `--progress` ticker go to
  **stderr**, so `| tee report.txt` captures exactly the report.

---

## 4. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| exit 2, `no common projects` | Run dirs inside a group don't match `<tag>-<project>-<index>`, or the project names differ between the two groups. Check with `ls`, or pass the two run dirs directly (bare run-dir mode, §1), or build a symlink group. In mixed bare-vs-group mode the bare dir's name must resolve to a project that exists in the group. |
| `skipping X — no Output/ directory` | The name matched but there's no `Output/` inside. |
| exit 3, a project `ERROR` | A comparison could not be computed. The report lists each affected pair with its reasons (`task failed: ...`, `t=600: <run>: mburnt_integ unreadable (...)`, `N of M planned timesteps have no result`), or the project's `cannot open run` reasons. Typical causes: truncated or unreadable `.bin` frames, an interpreter missing a hash the tool uses (`hashlib.blake2b(digest_size=16)`: a RHEL Python on a FIPS host refuses it; use a standalone CPython such as uv's), a deck the reader rejects. Never read an ERROR as PASS or SKIP. |
| Everything SKIP | The selected families' products aren't in `Output/` (deck flags off), or you selected `--families none` without `--products`. |
| `fuels_dens ... skipped` / fuel SKIP | `Output/fire_indexes.bin` missing or unreadable — it's the sparse decode key. |
| A product shows `indexes-differ` | The two runs' `fire_indexes.bin` differ; sparse positional comparison would be meaningless, so those products are skipped with a note. |
| `expected N values (shape), got M` | Grid mismatch between the deck's `QU_simparams.inp` and the file — the two sides probably ran different decks. |
| `census: ... unknown binary file(s)` | A writer produced a `.bin` the registry doesn't know. Add a `ProductSpec` for it (see the PRODUCTS table in the script). |
| Slow on huge decks | Raise `--jobs` (default `min(32,cpu)`), or narrow with `--timesteps verdict` / `--families`. Output is byte-identical for any `--jobs`. |
