"""Score your own model against the AWAKEN observations, privately.

This is the **primary** workflow of this repository, not an extra.

The participants' submissions are not available, so there is no reference ensemble to
join. What there *is* - completely and openly - is the observational side: King Plains SCADA at
1 min for all 88 turbines, the lidar profiles, the terrain. That is enough to answer the
question most people actually have, which is **how does my model do on this day**.

Two ways in. From arrays::

    import awaken_benchmark as awaken

    mine = awaken.contribute.submission(
        label="MyModel", model_class="Engineering",
        resolution_s=600, averaging="average",
        time=t, turbine=ids, power_kw=power,
    )
    awaken.figures.turbine_bias_map(mine.turbine_metrics)

Or from the benchmark's own netCDF template, which is the form participants submitted in::

    from awaken_benchmark import templates

    templates.write_turbine_response("my_run.nc", resolution_s=600)   # blank, to fill
    mine = awaken.contribute.from_template("my_run.nc", label="MyModel",
                                           model_class="Engineering",
                                           averaging="average")

Either way ``mine.turbine_metrics`` is produced by **the same functions** that produce the
published numbers - :func:`awaken_benchmark.metrics.match`,
:func:`~awaken_benchmark.metrics.turbine_metrics` and
:func:`~awaken_benchmark.metrics.farm_total`. The observations are resampled to
*your* resolution and averaging convention, exactly as Part 2 Sect. 4 says was done for the
16 participants, and your farm totals are taken over only the turbines you modelled. So
your bias and MAE are on the same footing as the published ones even though you cannot see
them.

Your results stay yours
-----------------------
Nothing here uploads anything. There is no telemetry, no network call in the scoring path,
and ``data/`` is gitignored, so a submission dropped in the data directory does not become
a commit by accident. Scoring happens entirely in your process.

So a modeller can check their tool against a well-characterised real farm without
publishing the result, or telling anyone they ran it.

What you need
-------------
A power time series per King Plains turbine on 24 August 2023 UTC, plus two facts about
it:

``resolution_s``
    Your native time step in seconds. Do not resample to match anything first - say what
    you ran and let :func:`~awaken_benchmark.metrics.match` bring the
    observations to you.

``averaging``
    ``"average"`` if each value is a mean over its window, ``"instantaneous"`` if it is a
    snapshot, ``"steady-state"`` if you ran a steady solution standing in for a period.
    This changes the numbers: a snapshot compared against a window mean is penalised for
    variability the comparison has already removed.

If you modelled only some turbines, pass only those - partial farms are handled, and
nothing has to be padded with NaNs.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

__all__ = [
    "REQUIRED",
    "Submission",
    "check",
    "example_submission",
    "from_template",
    "inflow_from_template",
    "submission",
]

#: Columns a frame needs before the figures will accept it.
REQUIRED = {
    "power": ["submission_id", "label", "participant", "model_class", "phase",
              "time", "turbine", "power_kw"],
    "turbine_metrics": ["submission_id", "label", "participant", "model_class",
                        "turbine", "bias_pct", "mae_kw", "x_m", "y_m"],
}

VALID_AVERAGING = ("average", "instantaneous", "steady-state")


@dataclass
class Submission:
    """One model configuration's results, in the schema every figure expects."""

    power: pd.DataFrame
    turbine_metrics: pd.DataFrame
    farm_power: pd.DataFrame
    matched: pd.DataFrame
    meta: dict = field(default_factory=dict)

    def __repr__(self) -> str:  # pragma: no cover - display only
        n_turbines = self.power.turbine.nunique()
        bias = self.turbine_metrics.bias_pct.mean()
        error = self.turbine_metrics.mae_kw.mean()
        return (f"<Submission {self.meta.get('label')} "
                f"({self.meta.get('model_class')}, {n_turbines} turbines, "
                f"{self.meta.get('resolution_s')} s {self.meta.get('averaging')}): "
                f"farm-mean bias {bias:+.1f} %, MAE {error:.0f} kW>")


def _identifier(label: str) -> str:
    """``"DTU PyWake + Super Gaussian (re-run)"`` -> ``"user-dtu-pywake-super-gaussian-re-run"``."""
    return "user-" + re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-")


def check(frame: pd.DataFrame, kind: str = "turbine_metrics") -> pd.DataFrame:
    """Raise if ``frame`` is missing anything the figures need. Returns it unchanged."""
    missing = [c for c in REQUIRED[kind] if c not in frame.columns]
    if missing:
        raise ValueError(
            f"{kind} frame is missing {missing}. Build one with "
            f"awaken_benchmark.contribute.submission(), or see REQUIRED['{kind}'] for the full "
            "column list."
        )
    return frame


def submission(label: str, *, time, turbine, power_kw, resolution_s: float,
               averaging: str, model_class: str = "Engineering",
               participant: str | None = None, submission_id: str | None = None,
               phase: int = 3, hub_height_wind_speed_ms=None,
               observed: pd.DataFrame | None = None,
               submission_label: str | None = None,
               drop_curtailed: bool = True) -> Submission:
    """Turn your per-turbine power series into the benchmark's schema and metrics.

    Parameters
    ----------
    label:
        How your model should be named in figures, e.g. ``"MyModel"``.
    time, turbine, power_kw:
        The record, as three equal-length sequences: UTC timestamps, King Plains turbine
        identifiers (``"WIT_USKPL_SS001_WT064"``, or plain integers like ``64``), and
        power in kW.
    resolution_s, averaging:
        Your native resolution in seconds, and one of ``"average"``,
        ``"instantaneous"``, ``"steady-state"``. See the module docstring - these two
        determine how the observations are brought to your time base.
    model_class:
        ``"Engineering"``, ``"RANS"``, ``"Mesoscale"`` or ``"LES"``. This is what gives
        your model its colour and marker in every figure.
    phase:
        Which phase's observations to score against. Phase 2 released power for turbines
        63-71 only, so scoring a full-farm model against Phase 2 will legitimately cover
        just those nine.
    observed:
        SCADA to score against. Defaults to the packaged table.
    submission_label:
        Whether your timestamps label the start, centre or end of their window. Defaults
        to the benchmark template's convention, ``"start"``.
    """
    from . import data, metrics
    from .registry import MODEL_CLASS_ORDER, turbine_id

    if averaging not in VALID_AVERAGING:
        raise ValueError(f"averaging must be one of {VALID_AVERAGING}, got {averaging!r}")
    if model_class not in MODEL_CLASS_ORDER:
        raise ValueError(
            f"model_class must be one of {MODEL_CLASS_ORDER}, got {model_class!r}"
        )
    if resolution_s <= 0:
        raise ValueError(f"resolution_s must be positive, got {resolution_s}")

    time = pd.to_datetime(pd.Series(np.atleast_1d(np.asarray(time))))
    turbines = [turbine_id(t) if isinstance(t, int | np.integer) else str(t)
                for t in np.atleast_1d(np.asarray(turbine, dtype=object))]
    power = np.atleast_1d(np.asarray(power_kw, dtype=float))
    if not (len(time) == len(turbines) == len(power)):
        raise ValueError(
            f"time, turbine and power_kw must be the same length; got "
            f"{len(time)}, {len(turbines)}, {len(power)}"
        )

    identifier = submission_id or _identifier(label)
    label_convention = submission_label or metrics.SUBMISSION_LABEL_DEFAULT
    # resolution_s and averaging travel with the frame, not just in this function's
    # arguments: the figures read them back off it, because a contributed submission is
    # not in the packaged registry and there is nowhere else for them to look.
    frame = pd.DataFrame({
        "submission_id": identifier,
        "label": label,
        "participant": participant or label,
        "model_class": model_class,
        "phase": phase,
        "resolution_s": float(resolution_s),
        "averaging": averaging,
        "submission_label": label_convention,
        "time": time.to_numpy(),
        "turbine": turbines,
        "power_kw": power,
    })
    if hub_height_wind_speed_ms is not None:
        frame["hub_height_wind_speed_ms"] = np.asarray(
            hub_height_wind_speed_ms, dtype=float
        )

    unknown = sorted(set(turbines) - set(data.turbines().turbine))
    if unknown:
        raise ValueError(
            f"{len(unknown)} turbine identifier(s) are not in the King Plains registry, "
            f"e.g. {unknown[:3]}. Use the SCADA names (WIT_USKPL_SS001_WT064) or the "
            "paper's short numbers (64)."
        )

    if observed is not None:
        scada = observed
    else:
        # Phase 1 was blind - no SCADA was released - so a Phase 1 submission is scored
        # against the same measurements the other phases use. Only the participants'
        # *access* differed, not the observations, and this is what the paper does too.
        scada = data.scada(phase=3 if phase == 1 else phase)
    scada = metrics.filter_scada(scada, drop_curtailed=drop_curtailed)

    matched = metrics.match(
        scada, frame, resolution_s=resolution_s, averaging=averaging,
        value_observed="power_kw", value_modelled="power_kw", by="turbine",
        submission_label=label_convention,
    )

    per_turbine = metrics.turbine_metrics(matched)
    per_turbine = per_turbine.merge(
        data.turbines()[["turbine", "turbine_number", "alias", "x_m", "y_m",
                         "elevation_m"]],
        on="turbine", how="left",
    )
    stamp = (("submission_id", identifier), ("label", label),
             ("participant", participant or label), ("model_class", model_class),
             ("phase", phase), ("resolution_s", float(resolution_s)),
             ("averaging", averaging), ("submission_label", label_convention))
    for column, value in stamp:
        per_turbine[column] = value

    modelled_turbines = set(frame.turbine)
    observed_total = metrics.farm_total(scada, turbines=modelled_turbines)
    modelled_total = metrics.farm_total(frame, turbines=modelled_turbines)
    farm = metrics.match(
        observed_total, modelled_total, resolution_s=resolution_s, averaging=averaging,
        value_observed="power_kw", value_modelled="power_kw", by=None,
        submission_label=label_convention,
    )
    for column, value in stamp:
        farm[column] = value

    return Submission(
        power=frame, turbine_metrics=per_turbine, farm_power=farm, matched=matched,
        meta=dict(submission_id=identifier, label=label, model_class=model_class,
                  participant=participant or label, phase=phase,
                  resolution_s=resolution_s, averaging=averaging,
                  n_turbines=len(modelled_turbines)),
    )


def example_submission(label: str = "EXAMPLE my-model", phase: int = 3,
                       model_class: str = "Engineering",
                       resolution_s: float = 600.0) -> Submission:
    """A synthetic, clearly-labelled submission, for trying the workflow without data.

    It takes the observed farm power, redistributes it evenly over the turbines and adds
    a deliberate diurnal bias, so it tracks the day's shape but sits visibly away from
    the observations. **Not a real submission, and not anyone's model** - it exists so
    that the "bring your own model" section of the notebook runs end to end.
    """
    from . import data, metrics

    scada = metrics.filter_scada(data.scada(phase=phase))
    scada = metrics.restrict_to_case_day(scada)
    turbines = sorted(scada.turbine.unique())

    coarse = metrics.resample(scada, resolution_s, "average", value="power_kw",
                              by="turbine")
    hours = coarse.time.dt.hour + coarse.time.dt.minute / 60.0
    # A smooth over-prediction at night and under-prediction in the afternoon: the
    # opposite sign to the WRF submissions, so it cannot be mistaken for one of them.
    factor = 1.0 + 0.18 * np.cos(2 * np.pi * (hours - 3.0) / 24.0)
    power = coarse.power_kw.to_numpy() * factor.to_numpy()

    return submission(
        label=label, model_class=model_class, phase=phase,
        resolution_s=resolution_s, averaging="average",
        time=coarse.time.to_numpy(), turbine=coarse.turbine.to_numpy(),
        power_kw=power, participant="EXAMPLE (synthetic)",
        submission_label="center",   # we built it on window centres, so say so
    ) if turbines else Submission(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(),
                                  pd.DataFrame())


def from_template(path, *, label: str, model_class: str = "Engineering",
                  averaging: str = "average", resolution_s: float | None = None,
                  participant: str | None = None, submission_id: str | None = None,
                  phase: int = 3, submission_label: str | None = None,
                  observed: pd.DataFrame | None = None,
                  drop_curtailed: bool = True, validate: bool = True) -> Submission:
    """Score a filled benchmark netCDF template against the observations.

    This is the form the 16 participants submitted in, and
    :func:`awaken_benchmark.templates.write_turbine_response` writes a blank one. Reading it back
    here means a model that was set up for the benchmark can be scored without being
    re-exported into some other shape.

    Parameters
    ----------
    path:
        A filled ``*_turbine_response.nc``. Unmodelled turbines are expected to be NaN;
        they are dropped, which is how a partial-farm submission declares its turbine set.
    resolution_s:
        Left as ``None`` it is **inferred from the file's own time axis**, which is the
        honest default - the template's time vector is the statement of record about the
        submission's cadence. Pass it explicitly to override.
    averaging:
        Not inferable from the file, and it changes the numbers, so it must be stated.
        See the module docstring.
    validate:
        Check the file against the template first - variable names, the 214-turbine axis,
        a uniform time step, stamps inside the benchmark day - and report anything odd.
        A file that quietly deviates would otherwise produce plausible, wrong numbers.

    Raises
    ------
    ValueError
        If the file carries no King Plains turbine with any finite power. Scoring an
        Armadillo-Flats-only file would silently return nothing, since no King Plains
        SCADA would join.
    """
    from pathlib import Path

    from .build import submissions as reader

    path = Path(path)
    identifier = submission_id or _identifier(label)

    if validate:
        for problem in reader.validate_turbine_response(path):
            warnings.warn(f"{path.name}: {problem}", stacklevel=2)

    frame = reader.read_turbine_response(path, identifier, phase)
    if frame.empty or not np.isfinite(frame.power_kw).any():
        raise ValueError(
            f"{path.name} has no King Plains turbine with a finite power value. The "
            "template's turbine axis is 126 Armadillo Flats names followed by 88 King "
            "Plains ones - check the ordering, which awaken_benchmark.templates.turbine_names() "
            "defines."
        )

    if resolution_s is None:
        stamps = pd.to_datetime(frame.time.drop_duplicates().sort_values())
        if len(stamps) < 2:
            raise ValueError(
                f"{path.name} has a single time stamp, so resolution_s cannot be "
                "inferred; pass it explicitly."
            )
        steps = stamps.diff().dropna().dt.total_seconds()
        resolution_s = float(steps.median())
        if steps.nunique() > 1:
            warnings.warn(
                f"{path.name}: time steps are not uniform (min {steps.min():.3f} s, "
                f"max {steps.max():.3f} s); using the median, {resolution_s:.3f} s. "
                "Pass resolution_s explicitly if that is wrong.",
                stacklevel=2,
            )

    return submission(
        label=label, model_class=model_class, resolution_s=resolution_s,
        averaging=averaging, participant=participant, submission_id=identifier,
        phase=phase, submission_label=submission_label, observed=observed,
        drop_curtailed=drop_curtailed,
        time=frame.time.to_numpy(), turbine=frame.turbine.to_numpy(),
        power_kw=frame.power_kw.to_numpy(),
        hub_height_wind_speed_ms=(frame.hub_height_wind_speed_ms.to_numpy()
                                  if "hub_height_wind_speed_ms" in frame else None),
    )


def inflow_from_template(path, *, label: str, model_class: str = "Engineering",
                         averaging: str = "average", resolution_s: float | None = None,
                         participant: str | None = None, submission_id: str | None = None,
                         phase: int = 3, submission_label: str | None = None,
                         validate: bool = True) -> pd.DataFrame:
    """Read a filled ``*_inflow.nc`` or ``*_wake.nc`` into the profile frame Figs. 3, 4 draw.

    One row per (time, site, height), with the same metadata columns a turbine-response
    submission carries, so the figure can match each model's time window to the observed
    one the way the power figures do. Heights the model left NaN are dropped - which is
    how a profile that stops below the template's 400 m declares where it stops.

    The arguments mean what they mean in :func:`from_template`; pass the same
    ``label``, ``submission_id`` and ``submission_label`` for the same model, so its power
    and its profiles carry one identity. Site profiles are read from either template - A1
    is in the inflow one, H in the wake one; the wake template's planes are not.
    """
    from pathlib import Path

    from . import metrics, templates
    from .build import submissions as reader

    if averaging not in VALID_AVERAGING:
        raise ValueError(f"averaging must be one of {VALID_AVERAGING}, got {averaging!r}")
    label_convention = submission_label or metrics.SUBMISSION_LABEL_DEFAULT
    if label_convention not in metrics.LABEL_CONVENTIONS:
        raise ValueError(f"submission_label must be one of {metrics.LABEL_CONVENTIONS}, "
                         f"got {label_convention!r}")

    path = Path(path)
    identifier = submission_id or _identifier(label)
    if validate:
        for problem in templates.validate(path):
            warnings.warn(f"{path.name}: {problem}", stacklevel=2)
    frame = reader.read_inflow(path, identifier, phase)
    if frame.empty:
        raise ValueError(f"{path.name} holds no finite profile or near-surface value")

    if resolution_s is None:
        steps = pd.Series(np.sort(frame.time.unique())).diff().dropna().dt.total_seconds()
        if steps.empty:
            raise ValueError(f"{path.name} has a single time stamp; pass resolution_s")
        resolution_s = float(steps.min())

    return frame.assign(
        label=label, participant=participant or label, model_class=model_class,
        resolution_s=float(resolution_s), averaging=averaging,
        submission_label=label_convention,
    )
