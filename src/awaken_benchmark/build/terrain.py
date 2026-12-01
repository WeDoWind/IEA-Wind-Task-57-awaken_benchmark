"""Derive a small terrain table from the 435 MB USGS raster.

``USGS_13_n37w098_20181130.tif`` is a 10812 x 10812 float32 GeoTIFF - a full
1 degree x 1 degree USGS 1/3 arc-second tile, about 435 MB, and it is byte-identical in
all three phase archives. Shipping it in the derived dataset would triple a 1.3 GB
download to publish terrain that no figure draws at native resolution.

So this step clips it to the benchmark domain and coarsens it, producing two products:

``awaken.derived.terrain.parquet``
    A regular grid at :data:`TERRAIN_RESOLUTION_M` over the turbines and observation
    sites, carrying ``latitude``, ``longitude``, ``x_m``, ``y_m`` and ``elevation_m``.
    This is what the map backdrops draw and what the 1 km upstream sector of the
    relative-elevation metric averages over.

``elevation_m`` on the turbine reference table (inline in ``croissant.json``)
    Sampled at the raster's **native** ~10 m resolution, not from the coarsened grid,
    because a turbine's own base elevation is one number and there is no reason to
    approximate it. ``metrics.relative_elevation`` then differences an exact turbine
    elevation against a coarse-grid sector mean, which is the intended asymmetry.

Coordinate reference systems
----------------------------
The raster is **EPSG:4269 (NAD83)**; the turbine and site coordinates are WGS84
(EPSG:4326). Across Oklahoma the two datums differ by of order one metre horizontally -
well inside one native raster cell - so this build samples directly without a datum
transform, and records the fact rather than hiding it. If you need sub-metre terrain
positioning, reproject before sampling; for a 50 m grid and a 1 km sector mean it does
not move any number in this repository.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..metrics import add_local_frame

__all__ = [
    "TERRAIN_RESOLUTION_M",
    "build_terrain",
    "sample_turbine_elevations",
]

#: Grid spacing of the derived terrain table, metres. 50 m keeps the table around 2 MB
#: while leaving ~150 cells inside the 1 km / 45 deg upstream sector of Part 2 Eq. (3).
TERRAIN_RESOLUTION_M = 50.0

#: Margin around the turbines and sites, metres. Must exceed the upstream sector radius
#: (1 km) or the southern-row turbines would average over a truncated sector.
DOMAIN_MARGIN_M = 3000.0

#: Datum of the USGS raster, recorded so that the assumption is visible in the metadata.
RASTER_CRS = "EPSG:4269"
POSITION_CRS = "EPSG:4326"


def _raster_path(raw: Path) -> Path:
    matches = sorted(raw.rglob("USGS_13_*.tif"))
    if not matches:
        raise FileNotFoundError(
            f"No USGS terrain raster under {raw}. It lives at "
            "INPUTS/USGS_terrain/USGS_13_n37w098_20181130.tif inside each phase archive."
        )
    return matches[0]


def _domain(turbines: pd.DataFrame, sites: pd.DataFrame) -> tuple[float, float, float, float]:
    """Bounding box in degrees covering both farms and every site, plus a margin."""
    lat = pd.concat([turbines.latitude, sites.latitude]).dropna()
    lon = pd.concat([turbines.longitude, sites.longitude]).dropna()
    # Convert the metre margin to degrees at this latitude.
    dlat = DOMAIN_MARGIN_M / 111_320.0
    dlon = DOMAIN_MARGIN_M / (111_320.0 * np.cos(np.radians(lat.mean())))
    return (lon.min() - dlon, lat.min() - dlat, lon.max() + dlon, lat.max() + dlat)


def build_terrain(raw: Path, turbines: pd.DataFrame, sites: pd.DataFrame) -> pd.DataFrame:
    """Clip and coarsen the raster to a tidy grid over the benchmark domain."""
    import rasterio
    from rasterio.windows import from_bounds

    path = _raster_path(raw)
    west, south, east, north = _domain(turbines, sites)

    with rasterio.open(path) as raster:
        window = from_bounds(west, south, east, north, raster.transform)
        # Decimate on read: ask GDAL for a smaller array rather than loading the clip
        # and averaging it ourselves.
        native_m = abs(raster.transform.a) * 111_320.0 * np.cos(np.radians((north + south) / 2))
        factor = max(int(round(TERRAIN_RESOLUTION_M / native_m)), 1)
        out_h = max(int(window.height) // factor, 1)
        out_w = max(int(window.width) // factor, 1)
        data = raster.read(
            1, window=window, out_shape=(out_h, out_w),
            resampling=rasterio.enums.Resampling.average,
        ).astype("float32")
        transform = raster.window_transform(window) * rasterio.Affine.scale(
            int(window.width) / out_w, int(window.height) / out_h
        )
        nodata = raster.nodata

    if nodata is not None:
        data = np.where(data == nodata, np.nan, data)

    rows, cols = np.mgrid[0:out_h, 0:out_w]
    # Cell centres, not corners.
    lon, lat = rasterio.transform.xy(transform, rows.ravel(), cols.ravel(), offset="center")
    frame = pd.DataFrame({
        "latitude": np.asarray(lat, dtype="float64"),
        "longitude": np.asarray(lon, dtype="float64"),
        "elevation_m": data.ravel().astype("float32"),
    }).dropna(subset=["elevation_m"])
    frame = add_local_frame(frame)
    frame["x_m"] = frame.x_m.astype("float32")
    frame["y_m"] = frame.y_m.astype("float32")
    return frame.reset_index(drop=True)


def sample_turbine_elevations(raw: Path, turbines: pd.DataFrame) -> pd.Series:
    """Base elevation of every turbine, at the raster's native ~10 m resolution."""
    import rasterio

    with rasterio.open(_raster_path(raw)) as raster:
        located = turbines.dropna(subset=["latitude", "longitude"])
        samples = list(raster.sample(
            [(lon, lat) for lon, lat in zip(located.longitude, located.latitude,
                                            strict=True)]
        ))
        nodata = raster.nodata

    values = pd.Series(np.nan, index=turbines.index, dtype="float64")
    taken = np.array([s[0] for s in samples], dtype="float64")
    if nodata is not None:
        taken = np.where(taken == nodata, np.nan, taken)
    values.loc[located.index] = taken
    return values
