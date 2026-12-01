# AWAKEN submission templates

The three netCDF templates the AWAKEN benchmark gave its participants, as schemas. Write
your model's output into them and this repository scores it against the observations with
the benchmark's own metrics, on your machine. Nothing is uploaded, and your file never has
to leave your computer.

| template | file name | holds | drawn in Part 2 |
|---|---|---|---|
| **turbine response** | `<model>_phase<N>_turbine_response.nc` | power and hub-height wind speed of 214 named turbines | Figs. 2, 5–12 (13–19 for Phases 2, 3) |
| **inflow** | `<model>_phase<N>_inflow.nc` | profiles at Sites A1, A2, B, E36; temperature at B, E36; near-surface values and Obukhov length at A1, A2, A5 | Fig. 3 (A1) |
| **wake** | `<model>_phase<N>_wake.nc` | the same at C1a, H, Golf Course (temperature also at G, near-surface at C1a, G, H), plus wind speed and direction on eight planes over a grid north of turbine E06 | Fig. 4 (H, with A1 from the inflow file) |

Only the turbine response is needed for the power figures. Fill what your model computes;
leave the rest NaN.

## 1. Make a file

**From Python** — a blank file at your model's resolution:

```bash
awaken-template blank inflow mymodel_phase3_inflow.nc --resolution 600
```

or write your arrays directly with `awaken_benchmark.templates.write_turbine_response`,
`write_inflow` or `write_wake`.

**From any other toolchain** — Fortran, C, MATLAB, Julia, R: the `.cdl` files here are the
templates in netCDF's own text format.

```bash
ncgen -4 -o mymodel_phase3_inflow.nc template_inflow.cdl
```

builds a blank file, every value NaN, which your netCDF library then fills. Each variable's
units and meaning are written beside it in the CDL. The files are for one value every 600 s;
for another resolution change the `time` dimension and the `time` values at the end.
`awaken-template cdl inflow --resolution 60` prints the same file for 60 s.

## 2. The rules that decide whether your numbers are right

Each of these, broken, still gives a file that reads and plots — just wrongly.

1. **Names and dimensions exactly as the template.** A misspelt variable is read as
   missing.
2. **Turbine order.** The turbine response stores turbine names in the global attribute
   `turbine_names` and the data on a bare index: data column *i* belongs to
   `turbine_names[i]` — 126 Armadillo Flats turbines, then 88 King Plains. Keep the
   attribute as the template has it and put each turbine's values in its column.
3. **Units.** Power in **W**, not kW. TI in **per cent**, not as a fraction. Temperature in
   **K**. Wind speed m/s, wind direction degrees from north (the direction it blows from),
   Obukhov length m, TKE m²/s².
4. **Not modelled is NaN, never zero.** A turbine you did not model is NaN in every row —
   that is how a partial farm declares its turbine set; zeros score as a turbine that
   produced nothing. A profile height your model does not reach is NaN too.
5. **Time.** `seconds since 2023-08-24 00:00:00`, UTC, uniform steps inside the day, any
   step that divides 24 h. Your resolution is read from the time axis.
6. **What a stamp means.** The template's own time axis is window *starts*
   (`00:00 + resolution × i`); the observations are labelled at window *centres*. When you
   score the file, say which yours are (`submission_label="start"` or `"center"`). On this
   day the difference is worth up to 34 MW of farm power at the 05:15 low-level-jet collapse.
7. **Averaging.** Say whether your values are window averages or instantaneous snapshots
   (`averaging=`); the observations are put on your convention, not the other way round.
8. **Which way the wake planes point.** The file labels both grid axes "m a.g.l." and says
   nothing more. The submission instructions: centred on turbine E06
   (`WIT_USKPL_SS001_WT041`), `x_nacelle_lidar` is metres **north** of it, 0 to 3937, and
   `y_nacelle_lidar` metres **east**, −2540 (west) to +2413, every 127 m. Plane values are
   `[time, x, y]`. Laid along easting instead, it covers the 4 × 5 km east of the turbine
   rather than north of it, and misses Site H. The plane names give whole metres; the
   instructions put three of them at 90.5, 217.5 and 344.5 m.

## 3. Check it

```bash
awaken-template check mymodel_phase3_inflow.nc
```

reports what does not match the template — missing or misspelt variables, a reordered
turbine axis, wrong heights, a broken time axis — and values that look like the wrong
units: power that peaks in the thousands (kW?), TI below 1 (a fraction?), temperature below
150 (°C?) — and wind speed or direction outside its physical range. It exits with status 1
if it found anything, so it can run in a script.

## 4. Score it

```python
import awaken_benchmark as awaken

mine = awaken.contribute.from_template(
    "mymodel_phase3_turbine_response.nc", label="MyModel", model_class="Engineering",
    averaging="average", submission_label="start", phase=3,
)
mine.turbine_metrics          # per-turbine bias, MAE, correlation

profiles = awaken.contribute.inflow_from_template(
    "mymodel_phase3_inflow.nc", label="MyModel", model_class="Engineering",
    averaging="average", submission_label="start", phase=3,
)
```

A wake file reads the same way, for the profiles at C1a, H and Golf Course; Fig. 4 takes
Site H from it and Site A1 from the inflow file, so pass it both (`pd.concat` the two).
Or point `MODEL_FILE`, `INFLOW_FILE` and `WAKE_FILE` in the Part 2 notebook's
modelled-layer cell at your files: every figure redraws with your model.
[`examples/awaken/`](../../examples/awaken/) holds all three filled from a real model,
Participant 2's setup re-run, to compare yours against.

## 5. Every variable

Generated from `awaken_benchmark.templates.TEMPLATES`; `python scripts/write_templates.py` rewrites
this section and the `.cdl` files.

<!-- variables:start -->

<details><summary><b>turbine_response</b> - 2 variables, Part 2 Figs. 2, 5-19</summary>

| variable | dimensions | units | meaning |
|---|---|---|---|
| `hub_height_WS` | time, num_turbines | m s-1 | wind speed at hub height, per turbine, in the order of turbine_names |
| `power` | time, num_turbines | W | generator power, per turbine, in the order of turbine_names |

</details>

<details><summary><b>inflow</b> - 54 variables, Part 2 Figs. 3, 4 (Site A1)</summary>

| variable | dimensions | units | meaning |
|---|---|---|---|
| `u_siteA1` | time, height_lidar | m s-1 | wind velocity, west-to-east component, Site A1, profile 40-400 m |
| `u_siteA2` | time, height_lidar | m s-1 | wind velocity, west-to-east component, Site A2, profile 40-400 m |
| `u_siteB` | time, height_lidar | m s-1 | wind velocity, west-to-east component, Site B, profile 40-400 m |
| `u_siteE36` | time, height_lidar | m s-1 | wind velocity, west-to-east component, Site E36, profile 40-400 m |
| `v_siteA1` | time, height_lidar | m s-1 | wind velocity, south-to-north component, Site A1, profile 40-400 m |
| `v_siteA2` | time, height_lidar | m s-1 | wind velocity, south-to-north component, Site A2, profile 40-400 m |
| `v_siteB` | time, height_lidar | m s-1 | wind velocity, south-to-north component, Site B, profile 40-400 m |
| `v_siteE36` | time, height_lidar | m s-1 | wind velocity, south-to-north component, Site E36, profile 40-400 m |
| `WS_siteA1` | time, height_lidar | m s-1 | horizontal wind speed, Site A1, profile 40-400 m |
| `WS_siteA2` | time, height_lidar | m s-1 | horizontal wind speed, Site A2, profile 40-400 m |
| `WS_siteB` | time, height_lidar | m s-1 | horizontal wind speed, Site B, profile 40-400 m |
| `WS_siteE36` | time, height_lidar | m s-1 | horizontal wind speed, Site E36, profile 40-400 m |
| `w_siteA1` | time, height_lidar | m s-1 | vertical wind velocity, positive up, Site A1, profile 40-400 m |
| `w_siteA2` | time, height_lidar | m s-1 | vertical wind velocity, positive up, Site A2, profile 40-400 m |
| `w_siteB` | time, height_lidar | m s-1 | vertical wind velocity, positive up, Site B, profile 40-400 m |
| `w_siteE36` | time, height_lidar | m s-1 | vertical wind velocity, positive up, Site E36, profile 40-400 m |
| `WD_siteA1` | time, height_lidar | degree | wind direction, the direction it blows from, clockwise from north, Site A1, profile 40-400 m |
| `WD_siteA2` | time, height_lidar | degree | wind direction, the direction it blows from, clockwise from north, Site A2, profile 40-400 m |
| `WD_siteB` | time, height_lidar | degree | wind direction, the direction it blows from, clockwise from north, Site B, profile 40-400 m |
| `WD_siteE36` | time, height_lidar | degree | wind direction, the direction it blows from, clockwise from north, Site E36, profile 40-400 m |
| `TI_siteA1` | time, height_lidar | percent | turbulence intensity, Site A1, profile 40-400 m |
| `TI_siteA2` | time, height_lidar | percent | turbulence intensity, Site A2, profile 40-400 m |
| `TI_siteB` | time, height_lidar | percent | turbulence intensity, Site B, profile 40-400 m |
| `TI_siteE36` | time, height_lidar | percent | turbulence intensity, Site E36, profile 40-400 m |
| `TKE_siteA1` | time, height_lidar | m2 s-2 | turbulence kinetic energy, Site A1, profile 40-400 m |
| `TKE_siteA2` | time, height_lidar | m2 s-2 | turbulence kinetic energy, Site A2, profile 40-400 m |
| `TKE_siteB` | time, height_lidar | m2 s-2 | turbulence kinetic energy, Site B, profile 40-400 m |
| `TKE_siteE36` | time, height_lidar | m2 s-2 | turbulence kinetic energy, Site E36, profile 40-400 m |
| `T_siteB` | time, height_assist | K | air temperature, Site B, profile on the ASSIST levels 0-4014 m |
| `T_siteE36` | time, height_assist | K | air temperature, Site E36, profile on the ASSIST levels 0-4014 m |
| `u_sfc_siteA1` | time | m s-1 | wind velocity, west-to-east component, Site A1, near the surface |
| `u_sfc_siteA2` | time | m s-1 | wind velocity, west-to-east component, Site A2, near the surface |
| `u_sfc_siteA5` | time | m s-1 | wind velocity, west-to-east component, Site A5, near the surface |
| `v_sfc_siteA1` | time | m s-1 | wind velocity, south-to-north component, Site A1, near the surface |
| `v_sfc_siteA2` | time | m s-1 | wind velocity, south-to-north component, Site A2, near the surface |
| `v_sfc_siteA5` | time | m s-1 | wind velocity, south-to-north component, Site A5, near the surface |
| `w_sfc_siteA1` | time | m s-1 | vertical wind velocity, positive up, Site A1, near the surface |
| `w_sfc_siteA2` | time | m s-1 | vertical wind velocity, positive up, Site A2, near the surface |
| `w_sfc_siteA5` | time | m s-1 | vertical wind velocity, positive up, Site A5, near the surface |
| `WS_sfc_siteA1` | time | m s-1 | horizontal wind speed, Site A1, near the surface |
| `WS_sfc_siteA2` | time | m s-1 | horizontal wind speed, Site A2, near the surface |
| `WS_sfc_siteA5` | time | m s-1 | horizontal wind speed, Site A5, near the surface |
| `WD_sfc_siteA1` | time | degree | wind direction, the direction it blows from, clockwise from north, Site A1, near the surface |
| `WD_sfc_siteA2` | time | degree | wind direction, the direction it blows from, clockwise from north, Site A2, near the surface |
| `WD_sfc_siteA5` | time | degree | wind direction, the direction it blows from, clockwise from north, Site A5, near the surface |
| `TI_sfc_siteA1` | time | percent | turbulence intensity, Site A1, near the surface |
| `TI_sfc_siteA2` | time | percent | turbulence intensity, Site A2, near the surface |
| `TI_sfc_siteA5` | time | percent | turbulence intensity, Site A5, near the surface |
| `TKE_sfc_siteA1` | time | m2 s-2 | turbulence kinetic energy, Site A1, near the surface |
| `TKE_sfc_siteA2` | time | m2 s-2 | turbulence kinetic energy, Site A2, near the surface |
| `TKE_sfc_siteA5` | time | m2 s-2 | turbulence kinetic energy, Site A5, near the surface |
| `L_sfc_siteA1` | time | m | Obukhov length, Site A1, near the surface |
| `L_sfc_siteA2` | time | m | Obukhov length, Site A2, near the surface |
| `L_sfc_siteA5` | time | m | Obukhov length, Site A5, near the surface |

</details>

<details><summary><b>wake</b> - 65 variables, Part 2 Fig. 4 (Site H)</summary>

| variable | dimensions | units | meaning |
|---|---|---|---|
| `u_siteC1a` | time, height_lidar | m s-1 | wind velocity, west-to-east component, Site C1a, profile 40-400 m |
| `u_siteH` | time, height_lidar | m s-1 | wind velocity, west-to-east component, Site H, profile 40-400 m |
| `u_siteGC` | time, height_lidar | m s-1 | wind velocity, west-to-east component, Golf Course, profile 40-400 m |
| `v_siteC1a` | time, height_lidar | m s-1 | wind velocity, south-to-north component, Site C1a, profile 40-400 m |
| `v_siteH` | time, height_lidar | m s-1 | wind velocity, south-to-north component, Site H, profile 40-400 m |
| `v_siteGC` | time, height_lidar | m s-1 | wind velocity, south-to-north component, Golf Course, profile 40-400 m |
| `WS_siteC1a` | time, height_lidar | m s-1 | horizontal wind speed, Site C1a, profile 40-400 m |
| `WS_siteH` | time, height_lidar | m s-1 | horizontal wind speed, Site H, profile 40-400 m |
| `WS_siteGC` | time, height_lidar | m s-1 | horizontal wind speed, Golf Course, profile 40-400 m |
| `w_siteC1a` | time, height_lidar | m s-1 | vertical wind velocity, positive up, Site C1a, profile 40-400 m |
| `w_siteH` | time, height_lidar | m s-1 | vertical wind velocity, positive up, Site H, profile 40-400 m |
| `w_siteGC` | time, height_lidar | m s-1 | vertical wind velocity, positive up, Golf Course, profile 40-400 m |
| `WD_siteC1a` | time, height_lidar | degree | wind direction, the direction it blows from, clockwise from north, Site C1a, profile 40-400 m |
| `WD_siteH` | time, height_lidar | degree | wind direction, the direction it blows from, clockwise from north, Site H, profile 40-400 m |
| `WD_siteGC` | time, height_lidar | degree | wind direction, the direction it blows from, clockwise from north, Golf Course, profile 40-400 m |
| `TI_siteC1a` | time, height_lidar | percent | turbulence intensity, Site C1a, profile 40-400 m |
| `TI_siteH` | time, height_lidar | percent | turbulence intensity, Site H, profile 40-400 m |
| `TI_siteGC` | time, height_lidar | percent | turbulence intensity, Golf Course, profile 40-400 m |
| `TKE_siteC1a` | time, height_lidar | m2 s-2 | turbulence kinetic energy, Site C1a, profile 40-400 m |
| `TKE_siteH` | time, height_lidar | m2 s-2 | turbulence kinetic energy, Site H, profile 40-400 m |
| `TKE_siteGC` | time, height_lidar | m2 s-2 | turbulence kinetic energy, Golf Course, profile 40-400 m |
| `T_siteH` | time, height_assist | K | air temperature, Site H, profile on the ASSIST levels 0-4014 m |
| `T_siteC1a` | time, height_assist | K | air temperature, Site C1a, profile on the ASSIST levels 0-4014 m |
| `T_siteG` | time, height_assist | K | air temperature, Site G, profile on the ASSIST levels 0-4014 m |
| `T_siteGC` | time, height_assist | K | air temperature, Golf Course, profile on the ASSIST levels 0-4014 m |
| `u_sfc_siteC1a` | time | m s-1 | wind velocity, west-to-east component, Site C1a, near the surface |
| `u_sfc_siteG` | time | m s-1 | wind velocity, west-to-east component, Site G, near the surface |
| `u_sfc_siteH` | time | m s-1 | wind velocity, west-to-east component, Site H, near the surface |
| `v_sfc_siteC1a` | time | m s-1 | wind velocity, south-to-north component, Site C1a, near the surface |
| `v_sfc_siteG` | time | m s-1 | wind velocity, south-to-north component, Site G, near the surface |
| `v_sfc_siteH` | time | m s-1 | wind velocity, south-to-north component, Site H, near the surface |
| `w_sfc_siteC1a` | time | m s-1 | vertical wind velocity, positive up, Site C1a, near the surface |
| `w_sfc_siteG` | time | m s-1 | vertical wind velocity, positive up, Site G, near the surface |
| `w_sfc_siteH` | time | m s-1 | vertical wind velocity, positive up, Site H, near the surface |
| `WS_sfc_siteC1a` | time | m s-1 | horizontal wind speed, Site C1a, near the surface |
| `WS_sfc_siteG` | time | m s-1 | horizontal wind speed, Site G, near the surface |
| `WS_sfc_siteH` | time | m s-1 | horizontal wind speed, Site H, near the surface |
| `WD_sfc_siteC1a` | time | degree | wind direction, the direction it blows from, clockwise from north, Site C1a, near the surface |
| `WD_sfc_siteG` | time | degree | wind direction, the direction it blows from, clockwise from north, Site G, near the surface |
| `WD_sfc_siteH` | time | degree | wind direction, the direction it blows from, clockwise from north, Site H, near the surface |
| `TI_sfc_siteC1a` | time | percent | turbulence intensity, Site C1a, near the surface |
| `TI_sfc_siteG` | time | percent | turbulence intensity, Site G, near the surface |
| `TI_sfc_siteH` | time | percent | turbulence intensity, Site H, near the surface |
| `TKE_sfc_siteC1a` | time | m2 s-2 | turbulence kinetic energy, Site C1a, near the surface |
| `TKE_sfc_siteG` | time | m2 s-2 | turbulence kinetic energy, Site G, near the surface |
| `TKE_sfc_siteH` | time | m2 s-2 | turbulence kinetic energy, Site H, near the surface |
| `L_sfc_siteC1a` | time | m | Obukhov length, Site C1a, near the surface |
| `L_sfc_siteG` | time | m | Obukhov length, Site G, near the surface |
| `L_sfc_siteH` | time | m | Obukhov length, Site H, near the surface |
| `WS_plane27m` | time, x_nacelle_lidar, y_nacelle_lidar | m s-1 | horizontal wind speed, 27 m plane over E06 (x north, y east) |
| `WD_plane27m` | time, x_nacelle_lidar, y_nacelle_lidar | degree | wind direction, the direction it blows from, clockwise from north, 27 m plane over E06 (x north, y east) |
| `WS_plane59m` | time, x_nacelle_lidar, y_nacelle_lidar | m s-1 | horizontal wind speed, 59 m plane over E06 (x north, y east) |
| `WD_plane59m` | time, x_nacelle_lidar, y_nacelle_lidar | degree | wind direction, the direction it blows from, clockwise from north, 59 m plane over E06 (x north, y east) |
| `WS_plane90m` | time, x_nacelle_lidar, y_nacelle_lidar | m s-1 | horizontal wind speed, 90 m plane over E06 (x north, y east) |
| `WD_plane90m` | time, x_nacelle_lidar, y_nacelle_lidar | degree | wind direction, the direction it blows from, clockwise from north, 90 m plane over E06 (x north, y east) |
| `WS_plane122m` | time, x_nacelle_lidar, y_nacelle_lidar | m s-1 | horizontal wind speed, 122 m plane over E06 (x north, y east) |
| `WD_plane122m` | time, x_nacelle_lidar, y_nacelle_lidar | degree | wind direction, the direction it blows from, clockwise from north, 122 m plane over E06 (x north, y east) |
| `WS_plane154m` | time, x_nacelle_lidar, y_nacelle_lidar | m s-1 | horizontal wind speed, 154 m plane over E06 (x north, y east) |
| `WD_plane154m` | time, x_nacelle_lidar, y_nacelle_lidar | degree | wind direction, the direction it blows from, clockwise from north, 154 m plane over E06 (x north, y east) |
| `WS_plane217m` | time, x_nacelle_lidar, y_nacelle_lidar | m s-1 | horizontal wind speed, 217 m plane over E06 (x north, y east) |
| `WD_plane217m` | time, x_nacelle_lidar, y_nacelle_lidar | degree | wind direction, the direction it blows from, clockwise from north, 217 m plane over E06 (x north, y east) |
| `WS_plane281m` | time, x_nacelle_lidar, y_nacelle_lidar | m s-1 | horizontal wind speed, 281 m plane over E06 (x north, y east) |
| `WD_plane281m` | time, x_nacelle_lidar, y_nacelle_lidar | degree | wind direction, the direction it blows from, clockwise from north, 281 m plane over E06 (x north, y east) |
| `WS_plane344m` | time, x_nacelle_lidar, y_nacelle_lidar | m s-1 | horizontal wind speed, 344 m plane over E06 (x north, y east) |
| `WD_plane344m` | time, x_nacelle_lidar, y_nacelle_lidar | degree | wind direction, the direction it blows from, clockwise from north, 344 m plane over E06 (x north, y east) |

</details>

<!-- variables:end -->

## Fidelity to the originals

The schema reproduces the benchmark's own generator scripts — `Create_template_turbine.py`,
`Create_template_inflow.py`, `Create_template_wake.py`, linked from the benchmark
documentation — variable for variable and in the same order, with the same dimensions,
coordinates and global attributes. `tests/data/awaken_templates.json` pins the headers of
the published template files, and the tests hold the schema, the writers and these CDL
files to it. Three quirks of the originals are kept as published: the profile heights stop
at 400 m although the instructions mention 4000 m; the plane grid's `y` stops at 2413 m,
short of +2540 m; and the grid's `x` and `y` are labelled `m a.g.l.` like the heights.
