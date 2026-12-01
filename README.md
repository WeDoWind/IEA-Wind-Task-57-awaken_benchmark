# IEA Wind Task 57 — AWAKEN wind farm wake benchmark

Analysis-ready data and interactive notebooks for the **AWAKEN** benchmark of **IEA Wind
Task 57 (JAM — Joint Assessment of Wind Energy Models)**, the successor to WakeBench
(Task 31): the King Plains wind farm in Oklahoma over one diurnal cycle on 24 August 2023,
with a nocturnal low-level jet, a stable night and an unstable afternoon, modelled by 16
research groups in three phases of progressively richer observations.

Two notebooks reproduce the figures of the two AWAKEN papers with Plotly, from tidy tables
rather than from the 52 heterogeneous netCDF files of the three phase archives — so they
read as an argument about wind farm wakes, not as a parsing exercise.

- [`notebooks/awaken_part1_observed_conditions.ipynb`](notebooks/awaken_part1_observed_conditions.ipynb)
  — [Bodini et al. (2026), Part 1](https://doi.org/10.5194/wes-11-4093-2026)
- [`notebooks/awaken_part2_modeling_results.ipynb`](notebooks/awaken_part2_modeling_results.ipynb)
  — [Bodini et al. (2026), Part 2](https://doi.org/10.5194/wes-11-3107-2026)

The observations stay where they were published, in the 52 netCDF files of the
benchmark inputs, [10.5281/zenodo.15623845](https://doi.org/10.5281/zenodo.15623845). This
benchmark's own record, [10.5281/zenodo.24574380](https://doi.org/10.5281/zenodo.24574380),
holds only what is not already there: `croissant.json`, which describes those files and the
tables built from them, and the derived terrain. The code builds each observation table from
its own netCDF files the first time it is read. This repository holds the code. The
notebooks are committed without outputs: run them to see the figures.

Task 57's other benchmarks — RAAW, WINSENT and WiValdi — have their own repositories in the
[IEA-Wind-Task57-JAM](https://github.com/IEA-Wind-Task57-JAM) organization.

## What is and is not here

**Read this first.** It changes what you should expect from the Part 2 notebook.

| | status |
|---|---|
| Benchmark **inputs** — turbine registry, terrain, lidar, sonic, ASSIST, nacelle lidar | **complete** |
| King Plains **SCADA** — 1 min power, wind, yaw, curtailment, Phases 2 and 3 | **complete** |
| Part 1's figures (observed conditions) | **complete**, except Fig. 2 (see below) |
| Part 2's **observational layers** (the observed series in every figure) | **complete** |
| Part 2's **modelled layers** — the 16 groups' results | **not available** |

Every one of Part 2's eighteen result figures plots the participants' model results, and
those are not available. The Part 2 notebook draws every figure's observational layer in
full, and by default **one real model** as the modelled layer — Participant 2's setup,
re-run from public artefacts (below). Every figure names that model in its subtitle, and
one cell swaps in your own.

**What this repository is for instead:** the observational side is complete and open, and
it answers the question most people actually have — *how does my model do on this day?*
[Bring your own model](#bring-your-own-model-privately) is the primary workflow here, not
an appendix. Fill the benchmark's own public netCDF template with your run, point the code
at it, and get bias and MAE from the same functions that produced the published numbers —
locally, with nothing uploaded.

Two other known gaps, both limits of what was published rather than of the mirroring:

- **Part 1 Fig. 2 (power curves)** needs the open-source turbine models — Cp/Ct curves,
  RPM and pitch tables — which the documentation links separately at
  [NREL/openfast-turbine-models](https://github.com/NREL/openfast-turbine-models) rather
  than including in the Zenodo record. `figures_part1.power_curves()` raises and says so;
  it does not digitise the published curves into constants.
- **The turbine pairs of Part 2 Figs. 11 and 12** are shown on a map and never written
  out. `registry.turbine_pairs()` implements the rule the text describes and is documented
  as a reconstruction, not the paper's selection.

### One modelled layer *is* obtainable

**Participant 2's setup is public**, and we have re-run it. Part 2 §3.2 records that the
DTU PyWake + Super Gaussian submission ran through the WInd Farm API and that its exact
configuration is archived in WIFA v0.1.0,
[10.5281/zenodo.17058703](https://doi.org/10.5281/zenodo.17058703), so the model can be
re-run from public artefacts.

The model run lives in its own repository, `awaken-participant2-wifa`, because running
wake models is not this repository's job. What it produces — the benchmark's three
submission templates, filled: turbine response, inflow profiles, and the wake profiles and
planes — **ships here** as the worked example of bringing a model in:
[`examples/awaken/`](examples/awaken/), with a README that records how they were made. This
repository reads them like any other:

```python
import awaken_benchmark as awaken

mine = awaken.contribute.from_template(
    "examples/awaken/p02-pywake-supergaussian_phase1_turbine_response.nc",
    label="DTU PyWake + Super Gaussian (re-run)",
    model_class="Engineering", averaging="average",
    submission_label="start", phase=1,
)
```

Scored through the metrics below it gives a farm-mean bias of **−13.3 %**, MAE **365 kW**,
and a waked-turbine MAE of **387 kW — 14 % of nameplate**, which lands almost exactly on
the paper's Phase 1 statement that waked MAE "averaged over 400 kW (∼14 % of the nameplate
capacity)". Its inflow-row MAE of 184 kW is well *below* the paper's ensemble mean, which
is the expected direction for an engineering model ingesting the A1 lidar directly — and
is the central finding of Part 2 reproduced from one run.

## Run it

### On RenkuLab

1. In a Renku project, add this repository, and a Zenodo data connector for this
   benchmark's record, [10.5281/zenodo.24574379](https://doi.org/10.5281/zenodo.24574379)
   — the concept DOI, which always resolves to the newest version.
2. Add a session launcher with **Create from code**: this repository, environment type
   Python, interface JupyterLab. Renku builds the session image from files at the
   repository root, once: `environment.yml` (the dependencies), `jupyterlab_extensions.txt`
   (Plotly's renderer for JupyterLab) and `init.d/open-notebook.sh` (opens the Part 2
   notebook when a session starts). Rebuild it from the launcher when any of them changes.
3. Launch the session: `notebooks/awaken_part2_modeling_results.ipynb` opens by itself,
   with the Participant 2 re-run loaded as its modelled layer.
4. Run the notebook. Nothing needs installing: the notebooks import the package from
   `src/`, and `awaken_benchmark.paths.data_dir()` finds the record in the connector's
   mount beside the repository. It matches on the terrain table rather than on the mount
   name, so the record title does not matter. The observation tables are built in
   `./data` on first read, from files fetched singly from the inputs record (about 9 MB).
   A second data connector, for the inputs record, makes that local: the code then reads
   the files out of the mounted archives.

Renku builds from code only for public repositories.

### Locally with [uv](https://docs.astral.sh/uv/)

```bash
git clone https://github.com/WeDoWind/IEA-Wind-Task-57-awaken_benchmark.git
cd IEA-Wind-Task-57-awaken_benchmark

uv venv --python 3.12                 # creates .venv
uv pip install -e ".[notebook,build]"

uv run python -c "import awaken_benchmark as a; a.paths.data_dir(download=True)"  # 2.6 MB
uv run jupyter lab notebooks/awaken_part2_modeling_results.ipynb
```

`uv run` uses `.venv` automatically; `source .venv/bin/activate` first if you prefer. The
first run fetches each table's netCDF files from the inputs record as cells read them, about
9 MB in all, and keeps the tables in `./data`. If you already have the three
`Phase*_inputs.zip` archives, drop them in `data/raw/` and the files are read from there.

`uv run python scripts/build_awaken.py --download` rebuilds this benchmark's record itself
from the whole archives (~2.3 GB, once): only needed to publish a new version.

### Locally with pip

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[notebook,build]"
python -c "import awaken_benchmark as a; a.paths.data_dir(download=True)"
jupyter lab notebooks/awaken_part1_observed_conditions.ipynb
```

The tables go to `./data`. Set `AWAKEN_DATA_DIR` if your data lives somewhere else.

### In VS Code

VS Code picks the interpreter up on its own once `.venv` exists in the workspace folder:
open a notebook, click **Select Kernel** (top right) → **Python Environments** → the
`.venv` entry. Register it as a named kernel if you would rather see it under
**Jupyter Kernel**, or if VS Code does not find it:

```bash
uv run python -m ipykernel install --user --name awaken-benchmark \
    --display-name "AWAKEN (.venv)"
```

You need the Microsoft **Python** and **Jupyter** extensions. Nothing else has to be
configured — `awaken_benchmark.paths.data_dir()` finds `./data` relative to the repository,
so no `AWAKEN_DATA_DIR` and no working-directory fiddling. Plotly picks its own renderer for VS
Code; if a figure comes back blank, uncomment `pio.renderers.default = "vscode"` in the
setup cell.

In JupyterLab, `style.use()` gives every figure an HTML copy as well, which loads plotly.js
from its CDN. A JupyterLab without Plotly's own renderer — on RenkuLab it runs in an
environment of its own — draws that instead of nothing.

## Layout

```
notebooks/
  awaken_part1_observed_conditions.ipynb   the observed day
  awaken_part2_modeling_results.ipynb      the benchmark results
templates/awaken/   the three submission templates: schema tables, CDL, the rules
examples/awaken/    filled submission templates: Participant 2's setup, re-run
src/awaken_benchmark/
  registry.py       submissions, participants, phases, sites, turbines, the case day
  data.py           read the tidy tables
  metrics.py        bias, MAE, power ratios, time matching, coordinates
  figures.py        one short recipe per Part 2 figure
  figures_part1.py  one short recipe per Part 1 figure
  templates.py      the three submission templates: schema, writers, validator, CDL
  contribute.py     score your own model through the same metric code, privately
  plots.py          the drawing primitives every figure is made of
  style.py          colour by model class, observations in neutral ink
  paths.py          find the record ($AWAKEN_DATA_DIR, a Renku mount, ./data) and the cache
  coverage.py       what is and is not in the data
  verification.py   computed values against the published claims
  build/            the benchmark inputs -> tables, and this benchmark's record
    inputs.py         fetch a table's netCDF files singly, verify them, build the table
    observations.py   the netCDF files -> awaken.archive.*, every value kept
    source_files.py   source_files: checksum and fate of every file of the archives
    terrain.py        the USGS raster -> awaken.derived.terrain
    croissant.py      the sidecar: files, columns, units, reference tables inline
    semantics.py      QUDT units and Task 32 lidar-ontology terms
scripts/build_awaken.py   the whole archives -> the record and every table (under a minute)
scripts/write_templates.py  awaken_benchmark.templates.TEMPLATES -> templates/awaken/
tests/                    conventions, maths and conversion rules, no data needed
environment.yml           RenkuLab session environment (the dependencies)
jupyterlab_extensions.txt RenkuLab: Plotly's renderer for JupyterLab
init.d/open-notebook.sh   RenkuLab: open the Part 2 notebook when a session starts
```

## The data

Two Zenodo records, both CC BY 4.0:

- **The benchmark inputs**, [10.5281/zenodo.15623845](https://doi.org/10.5281/zenodo.15623845)
  — the observations, as released to the participants: 52 netCDF files in three phase
  archives. Nothing here copies them.
- **This benchmark's record**, [10.5281/zenodo.24574380](https://doi.org/10.5281/zenodo.24574380)
  — two files. `croissant.json` describes the three archives and every file used from them
  (each with its SHA-256), the columns of the tables built from them, and carries the
  reference tables inline. `awaken.derived.terrain.parquet` is the one table calculated
  rather than released: the inputs' USGS terrain, clipped and coarsened.

The observation tables, **`awaken.archive.*`**, hold every value as released, with the
variable names reconciled and nothing averaged, resampled or converted. A file holding a
variable the code does not know stops the build rather than losing it. The code builds each
one from its own files on first read — fetched singly with HTTP range requests, which Zenodo
serves, so a table costs its own files rather than the 2.3 GB of archives — checks every file
against its SHA-256 in `croissant.json`, and keeps the table in `./data`:

| table | rows | what |
|---|---|---|
| `archive.scada` | 253 440 | King Plains SCADA at 1 min: power, nacelle wind speed and direction, yaw, yaw misalignment, curtailment, for Phases 2 and 3 separately |
| `archive.lidar_profiles` | 734 164 | profiling and scanning lidar profiles at the averaged cadences (10 min, 2 min, 20 s), with the scanning lidars' own averaging windows |
| `archive.lidar_highrate` | 61 544 217 | the 1 s and 4 s lidar streams — 99 % of the volume, needed only to match a sub-minute submission |
| `archive.nacelle_lidar` | 280 902 | E06 nacelle-lidar volumetric wake scans, 20 min averages |
| `archive.assist` | 61 696 | ASSIST-II temperature profiles |
| `archive.sonic` | 864 | sonic anemometers at 4 m, including the Obukhov length every stability split uses |
| `archive.air_density` | 1 440 | Site A1 moist-air density, released in Phase 3 |

Fetched from the inputs record, the tables cost **9.2 MB** of netCDF for everything but
`archive.lidar_highrate`, and **155 MB** more for that one, which only a sub-minute
submission needs. Built locally, the Parquet tables come out byte-identical to those of
`scripts/build_awaken.py`.

| in this benchmark's record | what |
|---|---|
| `croissant.json` | mlcroissant JSON-LD: the archives and their files with checksums, the columns of every table annotated with QUDT units and the IEA Wind Task 32 lidar ontology, the reference tables and `source_files` inline |
| `awaken.derived.terrain.parquet` | 426 720 rows: USGS 1/3 arc-second terrain, clipped to the domain and coarsened to 50 m |

The small reference tables travel inline in `croissant.json`: `turbines` (209, both
farms, with local-frame coordinates and terrain elevation), `sites` (9, documented and
instrument-reported positions), `participants` (16), `submissions` (41 submission-phase
records, with each one's resolution and averaging) and `source_files` (all 148 files of the
archives: SHA-256, netCDF header, which table their values go to, every correction
applied). `awaken_benchmark.data` reads them like the tables: `data.turbines()`,
`data.sites()`, `data.submissions()`, and `data.source_files("archive.sonic")` lists the
files behind one table. The three archives hold 148 files but only 69 distinct ones; the
rest repeat between phases, `duplicate_of` says so, and a repeated file is fetched once.

Each observation table has its own reader. The first call builds the table if its Parquet
file is in neither the record's folder nor `./data`; the download counts each file once:

| function | builds | netCDF files | download | Parquet |
|---|---|---|---|---|
| `data.scada()` | `awaken.archive.scada.parquet` | 2 | 2.3 MB | 2.5 MB |
| `data.lidar_profiles()` | `awaken.archive.lidar_profiles.parquet` | 12 | 2.3 MB | 2.8 MB |
| `data.lidar_profiles(high_rate=True)` | `awaken.archive.lidar_highrate.parquet` | 5 | 154.8 MB | 224.5 MB |
| `data.sonic()` | `awaken.archive.sonic.parquet` | 6 | <0.1 MB | <0.1 MB |
| `data.assist()` | `awaken.archive.assist.parquet` | 6 | 0.2 MB | 0.3 MB |
| `data.air_density()` | `awaken.archive.air_density.parquet` | 1 | <0.1 MB | <0.1 MB |
| `data.nacelle_lidar()` | `awaken.archive.nacelle_lidar.parquet` | 3 | 4.3 MB | 4.8 MB |

The filter arguments (`site=`, `phase=`, …) do not change what is built: the whole table
is built, once. A table read in a running session stays in memory, so a deleted Parquet
file is rebuilt only after a kernel restart. Nothing else in `awaken_benchmark.data` builds
anything: the reference tables come from `croissant.json`, `data.terrain()` reads the
record, and `data.modelled_power()` raises, since the submissions are not available. The
notebooks need only `scada`, `lidar_profiles` and, for Part 1, `sonic`.

**What Croissant tooling can and cannot do with it.** mlcroissant validates the sidecar and
loads the reference tables and the terrain. It does not read netCDF, so for an observation
table it downloads the whole archive and then stops; the record set describes that table
— every column, its unit and meaning, and the netCDF variable it comes from where every file
agrees — and this package builds it.

### Semantic annotation

The Croissant sidecar is not just a column list. Every numeric field carries its physical
unit as a **QUDT** IRI, and the lidar fields carry concepts from the **IEA Wind Task 32
Wind Lidar Ontology** — the same TCP's vocabulary, which is the point. A machine can tell
that our `cnr_db` and someone else's `CNR` are the same quantity without reading either
description.

The relation asserted is the one that is actually true, which is why there are three:

| field | relation | concept |
|---|---|---|
| `cnr_db` | `skos:exactMatch` | `ontolidar:CarrierToNoiseRatio` |
| `ti_pct` | `skos:exactMatch` | `ontolidar:TurbulenceIntensity` |
| `height_m` *(lidar tables only)* | `skos:exactMatch` | `ontolidar:MeasurementHeight` |
| `wind_speed_ms`, `wind_direction_deg`, `u/v/w_ms` | `skos:broadMatch` | `ontolidar:WindVelocity` |
| `resolution` | `skos:closeMatch` | `ontolidar:DataAveragingPeriod` |

`cr:equivalentProperty` is emitted **only** for exact matches, so Croissant tooling gets a
machine-actionable alignment without the file ever overstating one. `wind_speed_ms` is not
the wind velocity vector; it is its magnitude, and the metadata says so.

Two deliberate gaps. The ontology has **no wind-direction concept** — it defines
`WindVelocity` as the vector "consist[ing] of wind speed and wind direction" — so direction
gets a broad match rather than a fabricated IRI. And TKE, Obukhov length, heat flux and
friction velocity are micrometeorology, not lidar; they carry units only.
`height_m` is scoped per table: it is a lidar `MeasurementHeight` in the lidar tables, a
4 m mast in the sonic table, and a retrieval level in the ASSIST table.

`tests/test_semantics.py` checks every referenced IRI against a pinned copy of the
ontology, so an annotation can never point at a concept that does not exist.

Built from the benchmark inputs,
[10.5281/zenodo.15623845](https://doi.org/10.5281/zenodo.15623845) (concept
[10.5281/zenodo.15623844](https://doi.org/10.5281/zenodo.15623844)), CC-BY-4.0.

### What the build step absorbs

The 52 netCDF files of the three phase archives use conventions that do not agree.
Normalising them once, when a table is built, is what lets the notebooks stay readable.
Each of these is also a note on the file's row in `source_files`:

- **Three spellings of wind speed** — `U` in the profiling lidars and the A1 4 s scanning
  lidar, `WS` in the 10 min scanning lidars and the Site B profiling lidar, `ws` in the
  Site H 4 s scanning lidar. Wind direction is `WD` or `wd`. Height is `int64`, `float64`
  or `float32` depending on the file.
- **A non-monotonic time axis.** `G_sonic.nc` runs 24 August 00:15 → 23:45 and then jumps
  *backwards* to 23 August: two days concatenated in the wrong order, where every other
  sonic file runs 23 then 24 August. Left alone it silently corrupts any time join. The
  build sorts it and prints a warning naming the file.
- **A stale instrument position.** The Site B profiling lidar reports itself at
  36.401412 N, 97.477791 W — inside the King Plains farm, about 20 km from where the
  documentation puts Site B. The scanning lidars at A1, A2, C1a and H agree with the
  documentation to within 60 m. The documented coordinates are treated as authoritative
  and the disagreement is carried as a column, not averaged away.
- **An xarray artefact.** `KP_SCADA_phase3.nc` carries `Yaw` and `Wind Direction` on a
  dimension literally named `__resample_dim__` alongside the real `time`. The build
  asserts the two carry identical stamps before merging them.
- **435 MB of terrain, three times.** The USGS raster is byte-identical in all three
  archives. It is clipped and coarsened to a 2 MB table; turbine base elevations are
  sampled separately at the raster's native ~10 m resolution. The WRF preprocessing copy
  of the same terrain and the example reader scripts are listed but not converted.

## Bring your own model, privately

The primary workflow. The participants' submissions are not available, so what this
repository gives you is a rigorous, well-documented scoring of **your** model against a
well-characterised real wind farm.

Two entry points. From the benchmark's own netCDF templates — the form participants
submitted in. **[`templates/awaken/`](templates/awaken/) is the place to start**: every
variable of the three templates with its units and meaning, the rules that decide whether
your numbers come out right, and the templates as CDL, which `ncgen` turns into a blank file
in any toolchain — Fortran, C, MATLAB, Julia — not only Python. Check a filled file before
scoring it:

```bash
awaken-template check mymodel_phase3_turbine_response.nc
```

[`examples/awaken/`](examples/awaken/) holds all three filled by a real model (Participant
2's setup, re-run), and the Part 2 notebook walks through them step by step:

```python
import awaken_benchmark as awaken
from awaken_benchmark import templates

templates.write_turbine_response("my_run.nc", resolution_s=600)   # blank, to fill

mine = awaken.contribute.from_template(
    "my_run.nc", label="MyModel",
    model_class="Engineering",     # or "RANS", "Mesoscale", "LES"
    averaging="average",           # or "instantaneous" / "steady-state"
)
mine.turbine_metrics               # per-turbine bias, MAE, correlation
```

or straight from arrays:

```python
mine = awaken.contribute.submission(
    label="MyModel", model_class="Engineering",
    resolution_s=600,              # your NATIVE resolution; do not pre-resample
    averaging="average",
    time=t, turbine=ids, power_kw=power,
)

awaken.figures.turbine_bias_map(mine.turbine_metrics)
awaken.figures.farm_power_timeseries(mine.power, phase=3)
```

Either way your numbers come from **the same functions** that produced the published ones:
the observations are resampled to *your* resolution and averaging convention, exactly as
Part 2 Sect. 4 describes, and your farm totals are taken over only the turbines you
modelled. Your bias and MAE are therefore on the same footing as the 16 participants' even
though you cannot see theirs.

**Your results stay yours.** Nothing here uploads anything — no telemetry, no network call
in the scoring path, and `data/` is gitignored, so a submission dropped in the data
directory does not become a commit by accident (nor does any `*.parquet` or `*.zip`).

### Testing the pipeline without a model

The benchmark team's own suggestion, implemented:

```python
templates.random_turbine_response("test.nc", seed=0)   # valid, clearly synthetic
```

It writes a real template filled with a plausible diurnal shape plus noise. It scores
badly — about +50 % bias, 888 kW MAE, correlation ≈ −0.2 — which is the point: if random
data scored well, the scoring would be broken.

### Writing your own figure

Figures are built from `awaken_benchmark.plots` — `turbine_map`, `grid`, `lines`, `observed`,
`profile`, `scatter`, `histogram`, `bars`, `correlation_matrix` — so a variant is a few
lines rather than a wall of Plotly. Both notebooks have a worked example.

## Things that are easy to get wrong

These are the places where an error is silent — the figure still draws, it is just wrong —
and they are why `tests/` exists.

- **Timestamp labelling.** The observation files are centre-labelled: the A1 scanning lidar
  carries explicit `time_start`/`time_end` bounds, and a stamp of 00:05 covers
  [00:00, 00:10). The submission template is a plain `00:00 + resolution × i` vector, which
  for a 10 min submission cannot be a window centre. **Whether participants filled it with
  start- or centre-labelled values is not documented anywhere we could find.** For one
  participant it is now known: Participant 2's archived WIFA case carries the Phase 1 A1
  profiling lidar value for value, every stamp moved 5 min earlier — window starts (see
  [`examples/awaken/`](examples/awaken/)). `metrics.match` takes an explicit
  `submission_label` and does not guess; the default is what the template literally is. On
  the observations alone the choice is worth up to
  **33.6 MW — 40 % of mean farm power** — at the low-level-jet collapse. This is the first
  thing to confirm with the benchmark team.
- **Resolution and averaging.** Part 2 Sect. 4: "the native model resolution (and whether
  average or instantaneous data were used) for each submission is applied to the
  observations". So observations are re-derived per submission, never the other way round.
  A snapshot compared against a window mean is penalised for variability the comparison has
  already removed — the "double penalty" the paper describes for the LES submissions.
- **Submissions, not participants.** Table 2 records "Yes ×2", "×3" and "×4". Sixteen
  participants produced **41 submission-phase records**. Keying on `participant` averages
  those variants together.
- **Partial farms.** LLNL/UCB modelled 50 King Plains turbines, DTU's WRF-LES 32. Observed
  and modelled totals are taken over only the corresponding turbines, via
  `metrics.farm_total`.
- **Curtailment.** `metrics.filter_scada` sets curtailed samples to NaN rather than
  dropping the rows, so a mean over turbines is not quietly taken over a different
  population at each time step.
- **Coordinates.** Turbine and site positions are WGS84; the USGS raster is **EPSG:4269
  (NAD83)**. The two differ by of order a metre in Oklahoma — inside one native raster
  cell — so the build samples directly and records the assumption.
  `metrics.to_local_frame` puts everything on one local tangent plane in metres about a
  frozen origin (36.394987 N, 97.450566 W, the mean of the 85 operating King Plains
  turbines).
- **Documented anomalies, not bugs.** Sandia's Phase 2 submission modelled an *unstable*
  window where its Phases 1 and 3 modelled stable ones, which is why it is excluded from
  Fig. 19. Meteodyn WT is excluded from Figs. 3 and 4 because it produces long-term means,
  not instantaneous snapshots. Both live in `registry.exclusions()` with their reasons
  attached, not hard-coded in a figure.

## Verification

Both notebooks end with a table comparing computed values against numbers read from the
published text. At the time of writing: **5 match, 4 close, 3 blocked** on the missing
submissions. The four `close` rows are all places where the paper states a result
qualitatively and the reconstruction has to pick a convention; the notebooks say which.

## Contributing

Run `uv run ruff check src tests scripts` and `uv run pytest` before a pull request, and
commit the notebooks without outputs:

```bash
uv run jupyter nbconvert --clear-output --inplace notebooks/*.ipynb
```

## Documents

- Bodini, N. *et al.* (2026). *The AWAKEN wind farm benchmark — Part 2: Modeling results.*
  Wind Energy Science **11**, 3107–3135. <https://doi.org/10.5194/wes-11-3107-2026>
- Bodini, N. *et al.* (2026). *The AWAKEN wind farm benchmark — Part 1: Observed
  conditions.* Wind Energy Science **11**, 4093–4110. <https://doi.org/10.5194/wes-11-4093-2026>
- Bodini, N. *et al.* (2024). *An international benchmark for wind plant wakes from the
  American WAKE ExperimeNt.* J. Phys. Conf. Ser. **2767**, 092034.
  <https://doi.org/10.1088/1742-6596/2767/9/092034>
- Benchmark documentation: <https://awaken-benchmark.readthedocs.io/>
- AWAKEN campaign: <https://wdh.energy.gov/ds/awaken>,
  <https://doi.org/10.21947/AWAKEN/1914202>
- JAM Zenodo community: <https://zenodo.org/communities/jam>

## Licence

Code MIT (see [LICENSE](LICENSE)). The AWAKEN benchmark inputs are **CC BY 4.0** and the
tables built from them inherit it — cite Bodini et al. if you use them. The King Plains SCADA was
released for this benchmark by ENGIE and GE; please respect the terms of the upstream
Zenodo record.
