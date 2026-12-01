# Bringing a model in: Participant 2, re-run

All three AWAKEN submission templates, filled from one run of a real wake model. They show what
this repository expects you to bring: your model's output for 24 August 2023, written into
the benchmark's own templates. Nothing else.

- `p02-pywake-supergaussian_phase1_turbine_response.nc` — turbine power and hub-height wind
  speed, the turbine-response template;
- `p02-pywake-supergaussian_phase1_inflow.nc` — wind speed, direction and TI profiles at
  Sites A1, A2, B and E36, the inflow template;
- `p02-pywake-supergaussian_phase1_wake.nc` — the same profiles at C1a, H and Golf Course,
  and wind speed and direction on the eight planes over the E06 grid, the wake template.

```python
import pandas as pd
import awaken_benchmark as awaken

mine = awaken.contribute.from_template(
    "examples/awaken/p02-pywake-supergaussian_phase1_turbine_response.nc",
    label="DTU PyWake + Super Gaussian (re-run)",
    model_class="Engineering",
    averaging="average",          # PyWake ran on 10 min mean inflow
    submission_label="start",     # window starts - verified from the case's own inflow
    phase=1,                      # the Phase 1 (blind) setup
)
mine.turbine_metrics

identity = dict(label="DTU PyWake + Super Gaussian (re-run)", model_class="Engineering",
                averaging="average", submission_label="start", phase=1)
profiles = pd.concat([               # Site A1 is in the inflow file, Site H in the wake one
    awaken.contribute.inflow_from_template(
        "examples/awaken/p02-pywake-supergaussian_phase1_inflow.nc", **identity),
    awaken.contribute.inflow_from_template(
        "examples/awaken/p02-pywake-supergaussian_phase1_wake.nc", **identity),
], ignore_index=True)
```

**`submission_label="start"` is verified here, not assumed.** The case's inflow is the
Phase 1 A1 profiling lidar, value for value, with every stamp moved 5 min earlier: the
lidar's 00:05, the centre of [00:00, 00:10), is the case's 00:00. Participant 2 relabelled
window centres to window starts on the way in, so the output stamps are window starts too.
For your own model, `submission_label` is whatever your time axis means; the template does
not say.

The Part 2 notebook loads all three **by default**, in one cell near the top, and hands
them to every figure that can draw a modelled layer (Figs. 2–12); each names the model in
its subtitle. Point that cell's `MODEL_FILE`, `INFLOW_FILE` and `WAKE_FILE` at your own
filled templates and every figure redraws with yours. *Bring your own model, privately*
explains each argument and checks the re-run against the paper.

## What it is

**A re-run of Participant 2's archived setup, not the submitted prediction.** The
participants' submissions are not available. Part 2 §3.2 records that Participant 2 (DTU, PyWake
with the Super Gaussian wake deficit) ran through the WInd Farm API, and that *"the exact
setup used in the submitted prediction was archived on Zenodo in the WIFA 0.1.0 release"*.
The configuration is public, so the model can be run again. Each file's own global
attributes say it is a re-run, so it cannot pass for the submission if it travels without
this README.

| | |
|---|---|
| model | PyWake 2.6.20, `BlondelSuperGaussianDeficit2020`, linear superposition |
| setup | WIFA tag `0.1` (commit `cd8f9f7`), [10.5281/zenodo.17058703](https://doi.org/10.5281/zenodo.17058703), `examples/cases/AWAKEN/` |
| inflow given | the Site A1 profiling lidar, 10 min, 40–240 m: wind speed and direction identical to the Phase 1 release at all 1 584 points, relabelled to window starts |
| turbine response | 144 steps at 600 s; 214 template turbines, 206 filled; power in W. Empty: 8 turbines with no registry position, 3 King Plains shut down all day and 5 Armadillo Flats |
| inflow | 144 steps at 600 s; WS, WD and TI (per cent) at A1, A2, B and E36, 40–340 m — 31 of the template's 37 heights; u, v, w, TKE, temperature and near-surface values not modelled |
| wake | 144 steps at 600 s; the same at C1a, H and Golf Course; WS and WD on all eight planes, 32 × 40 points each, x true north of E06 and y east; temperature and near-surface values not modelled |
| sha256 | turbine response `698a38cd4b204334993599e708e255d67bf38ae6ff9a14b326399ac81e9f55d4`; inflow `3ec0539630f2286238095dc340834d9332f36511ef92f5703f6e505a6d387ff7`; wake `039ce4274f3b3f03216f2390ebd3774e9616b28c6c75bf04763781c94c2cafac` |

## How it was made

The model run lives in a separate repository, `awaken-participant2-wifa`, because running
wake models is not this repository's job. Its `reproduce.py` clones WIFA at tag `0.1`,
runs PyWake over the archived case, matches WIFA's unnamed turbine index to the template's
214 names *by position* (median 0.00 m, max 0.03 m), converts kW to W, and writes the
turbine-response file. From the same simulation it then asks PyWake for the flow at the
templates' sites and heights, and writes the inflow and wake files.

The wake template's planes are sampled from that simulation too, on the grid the benchmark
documents: centred on turbine E06, x from 0 to 3.9 km north of it, y from 2.5 km west to
2.4 km east, every 127 m, with x along true north (UTM grid north is 0.9° off here). They
are at the case's own flow-output heights, 27 to 344 m, which are the template's plane
names. WIFA's own flow output is not used: it holds only the hub heights, on the site's
bounding box, which stops 1.9 km north of E06, short of most of the grid and of Site H.

The archived setup does not run unaided any more. Three fixes, none of which touches the
model:

1. WIFA 0.1 pins `windIO@master`; that branch no longer exists. Repointed to `main`.
2. With current windIO, `validate()` takes a schema type where WIFA 0.1 passes a path, so
   `run_api` raises. PyWake is called through `wifa.pywake_api.run_pywake` directly.
3. WIFA takes its output folder from the case's `system.yaml`, relative to the working
   directory, ahead of the `output_dir` argument. PyWake is run from the case directory.

And one deliberate configuration change: the archived `system.yaml` names `wayve` as the
flow model and runs a 3-step debugging subset. It is set to `pywake` — Participant 2's
model, with the case's `SuperGaussian` deficit unchanged — over all 144 steps.

**Reproduced from clean checkouts on 27 October and 26 November 2026**: power and wind
speed are bit-identical to the first run of 21 September 2026. Environment: Python 3.11, numpy
1.26.4, xarray 2024.11.0, windIO `main` at `61e9da8`.

## What the inflow profile shows

PyWake does not run on the lidar's levels. WIFA rebuilds its inflow on the turbines' hub
heights and the case's flow-output planes — 27, 59, 80, 88.5, 90, 122, 154, 217, 281 and
344 m — interpolating the 40–240 m lidar profile linearly and **extrapolating** it beyond,
and PyWake interpolates linearly between those heights; it refuses anything outside them,
so the file stops at 340 m. At Site A1, for the 06:00–06:10 window of Part 2 Fig. 3:

- **to 140 m** the profile sits 0.08 m/s (1 %) below the lidar it was given — blockage: A1
  is 300 m, 2.4 rotor diameters, directly upwind of turbine 67 at that hour;
- **at 160–210 m** it is up to 0.8 m/s low: the planes jump from 154 to 217 m, and the
  low-level jet's nose at 180–200 m falls in the gap;
- **above 240 m** it is a straight-line extrapolation, still rising while the observed jet
  falls away — 1.6 m/s high at 340 m.

Over the whole day, at the lidar's own levels, it is a median 0.11 m/s below its input.

## What the wake file shows

**Part 2 Fig. 4**, Site H minus Site A1 at 06:00–06:10, is the paper's case that terrain
and the low-level jet, not the wake alone, set the flow 22 rotor diameters downwind. The
re-run cannot show that, by construction: its inflow is the A1 profile applied over the
whole site, so the only thing that differs between H and A1 is the farm's wake. It draws a
wake — about −0.8 m/s from 40 to 160 m, fading to nothing by 280 m — where the
observations have +1.0 to +1.5 m/s below 100 m and −2.1 m/s on average at 160–240 m.

**`awaken-template check` reports one problem in this file, and it is real.** On the
27 m plane, just above the rotors' 25 m bottom tip, PyWake's wind speed falls below zero
at 51 of 184 320 values, down to −0.5 m/s, all within 900 m of a turbine and most within
400 m, in 10 of the 144 time steps between 08:20 and 12:20, the most sheared hours of
the night. Then the 27 m inflow is under 3 m/s, a third of the 8 m/s at hub height, and is
itself the lidar's 40 and 60 m levels extrapolated downwards. A wake deficit scaled on the
hub-height wind and subtracted linearly from it overshoots. The file keeps what the model
produced; reading it warns, as it should.
Nothing else in the file is flagged, and the other two files pass the check.

## Scored

Against the King Plains SCADA, through the same metric code as everything else here:

| | re-run | paper, Phase 1 mean over 21 submissions |
|---|---|---|
| farm-mean bias | −13.3 % | — |
| farm-mean MAE | 365 kW | — |
| waked-turbine MAE | 387 kW, 13.7 % of nameplate | "over 400 kW (∼14 %)" |
| inflow-row MAE (turbines 63–71) | 184 kW, 6.5 % | "> 300 kW (∼11 %)" |

The inflow error is *below* the ensemble mean, which is the expected direction: the
paper's mean includes the mesoscale and LES models that derived inflow from reanalysis,
while this one ingests the A1 lidar directly. That asymmetry is Part 2's central finding.

## Caveats

- **Not comparable to the submission itself**, which is not available. The archived case
  is the documented setup, but nothing here can be diffed against what DTU submitted.
- **Scored against the Phase 3 SCADA.** Phase 1 was blind and released none; the
  measurements are the same.
- **Armadillo Flats is modelled but not scored.** Its SCADA was not released.

## Licence and citation

CC BY 4.0, as the benchmark inputs it is driven by. Cite the benchmark paper and WIFA:

> Bodini, N., *et al.* (2026). The AWAKEN wind farm benchmark — Part 2: Modeling results.
> *Wind Energy Science* **11**, 3107–3135. <https://doi.org/10.5194/wes-11-3107-2026>

> Quick, J., Mouradi, R.-S., Schulte, J., Devesse, K., van der Laan, P., Mathieu, A.,
> *et al.* (2025). *EUFLOW/WIFA: v0.1.0.* Zenodo.
> <https://doi.org/10.5281/zenodo.17058703>
