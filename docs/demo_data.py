"""Write a demo dataset for the README recordings.

    python docs/demo_data.py docs/demo        # -> docs/demo/demo.nc and docs/demo/demo.zarr

Land, sea and elevation are real: the SRTM15+ relief (Tozer et al., 2019,
https://doi.org/10.1029/2019EA000658) as GMT's 15-arc-minute ``earth_relief`` grid, downloaded
once (1.4 MB) and cached next to the output. Everything else is made up: a 1° daily
near-surface temperature for 2023 built from latitude, season, altitude, distance from the sea
and drifting weather, and daily discharge at five fictional river gauges.
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

import netCDF4
import numpy as np

RELIEF_URL = (
    "https://oceania.generic-mapping-tools.org/server/earth/earth_relief/earth_relief_15m_g.grd"
)
RELIEF_SOURCE = "SRTM15+ v2.7 (Tozer et al., 2019) via GMT earth_relief_15m"
RELIEF_DOI = "https://doi.org/10.1029/2019EA000658"
RES = 1.0  # output grid spacing in degrees; a multiple of the relief's 0.25°
DAYS = 365
STATIONS = [  # name, lat, lon, regime
    ("Cedar Creek", 51.2, -115.6, "snowmelt"),
    ("North Fork", 46.8, -121.4, "snowmelt"),
    ("Pine River", 44.1, -79.9, "mixed"),
    ("Mill Brook", 50.6, -3.4, "rain"),
    ("Stony Run", -37.6, 145.3, "rain"),
]


def fetch_relief(cache_dir: Path) -> Path:
    path = cache_dir / RELIEF_URL.rsplit("/", 1)[1]
    if not path.exists():
        print(f"downloading {RELIEF_URL}", file=sys.stderr)
        tmp = path.with_suffix(".part")
        with urllib.request.urlopen(RELIEF_URL, timeout=60) as r, open(tmp, "wb") as f:
            f.write(r.read())
        tmp.rename(path)
    return path


def relief_on_grid(path: Path, res: float):
    """Block-average the 0.25° gridline relief onto cells of `res` degrees.

    Returns (lat, lon, elevation, land_elevation, land_fraction): mean height including
    sea floor, mean height of the land part (0 at sea), and the fraction of points above 0 m.
    """
    k = round(res / 0.25)
    with netCDF4.Dataset(path) as ds:
        z = np.asarray(ds["z"][:-1, :-1], dtype="f8")  # drop the duplicated 90°N row, 180° column
    ny, nx = z.shape[0] // k, z.shape[1] // k
    cells = z[: ny * k, : nx * k].reshape(ny, k, nx, k)
    lat = -90 + res * (np.arange(ny) + 0.5)
    lon = -180 + res * (np.arange(nx) + 0.5)
    return (
        lat,
        lon,
        cells.mean(axis=(1, 3)),
        np.maximum(cells, 0).mean(axis=(1, 3)),
        (cells > 0).mean(axis=(1, 3)),
    )


def blur(field: np.ndarray, radius: int, passes: int = 3) -> np.ndarray:
    """Repeated box blur, wrapping in longitude and clamping at the poles."""
    out = field.astype("f8")
    for _ in range(passes):
        out = sum(np.roll(out, s, axis=1) for s in range(-radius, radius + 1)) / (2 * radius + 1)
        padded = np.pad(out, ((radius, radius), (0, 0)), mode="edge")
        out = sum(
            padded[radius + s : radius + s + out.shape[0]] for s in range(-radius, radius + 1)
        ) / (2 * radius + 1)
    return out


def smooth_noise(rng, shape, scale):
    """Smooth random field: coarse noise, bilinearly upsampled."""
    ny, nx = shape
    coarse = rng.standard_normal((ny // scale + 2, nx // scale + 2))
    y = np.linspace(0, coarse.shape[0] - 1.001, ny)
    x = np.linspace(0, coarse.shape[1] - 1.001, nx)
    y0, x0 = y.astype(int), x.astype(int)
    fy, fx = (y - y0)[:, None], (x - x0)[None, :]
    c = coarse
    return (
        (1 - fy) * (1 - fx) * c[np.ix_(y0, x0)]
        + fy * (1 - fx) * c[np.ix_(y0 + 1, x0)]
        + (1 - fy) * fx * c[np.ix_(y0, x0 + 1)]
        + fy * fx * c[np.ix_(y0 + 1, x0 + 1)]
    )


def weather_noise(rng, shape):
    return smooth_noise(rng, shape, 18) + 0.4 * smooth_noise(rng, shape, 7)


def temperature_model(lat, lon, land_elev, land):
    """Annual mean, seasonal half-amplitude and seasonal lag (days) of near-surface temperature."""
    phi = np.deg2rad(lat)[:, None]
    s2 = np.sin(phi) ** 2
    south = lat[:, None] < 0
    # ~1 deep inside continents, about 0.5 on coasts, 0 over open ocean
    inland = np.clip(0.45 * land + 0.55 * blur(land, 4), 0, 1)
    # zonal annual means close to observed (27 °C at the equator, about 14 °C at 40°, -18 °C at
    # the North Pole); high-latitude seas stay milder than land, Antarctica colder still
    mean = (
        301
        - 22 * s2
        - 33 * s2**2
        + 8 * s2 * (1 - inland)
        - 10 * s2 * south * land
        - 0.0055 * land_elev
    )
    # warm North Atlantic drift (milder Europe) and hot subtropical deserts
    drift = np.exp(-(((lat[:, None] - 55) / 15) ** 2) - (lon[None, :] / 40) ** 2)
    mean = mean + 9 * drift * (1 - 0.4 * inland)
    mean = mean + 5 * inland * np.exp(-(((np.abs(lat[:, None]) - 24) / 9) ** 2))
    amplitude = (
        (1 + 30 * np.abs(np.sin(phi)) ** 1.5)
        * (0.15 + 0.85 * inland)
        * np.where(south, 0.6, 1.0)
        * (1 - 0.5 * drift)
    )
    lag = 18 + 35 * (1 - inland)  # land responds to the sun faster than the sea
    return mean, amplitude, lag


def hydrograph(rng, regime: str) -> np.ndarray:
    doy = np.arange(DAYS)
    base = {"snowmelt": 8.0, "mixed": 15.0, "rain": 4.0}[regime]
    q = np.full(DAYS, base)
    if regime in ("snowmelt", "mixed"):
        peak, width, size = (155, 22, 120.0) if regime == "snowmelt" else (100, 18, 60.0)
        q += size * np.exp(-0.5 * ((doy - peak) / width) ** 2)
    wet = np.where(regime == "rain", 1 + 0.8 * np.cos(2 * np.pi * (doy - 15) / DAYS), 1.0)
    storm_days = np.flatnonzero(rng.random(DAYS) < 0.05 * wet)
    for d in storm_days:  # storms: sharp rise, exponential recession
        size = rng.gamma(2.0, {"snowmelt": 6, "mixed": 12, "rain": 10}[regime])
        q[d:] += size * np.exp(-(doy[d:] - d) / rng.uniform(2, 6))
    return (q * rng.lognormal(0, 0.03, DAYS)).astype("f4")


def make_demo(outdir: str | Path) -> Path:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / "demo.nc"
    rng = np.random.default_rng(42)
    lat, lon, elevation, land_elev, land = relief_on_grid(fetch_relief(outdir), RES)
    shape = (lat.size, lon.size)
    mean, amplitude, lag = temperature_model(lat, lon, land_elev, land)
    sign = np.sign(lat)[:, None]
    storminess = (0.4 + 4.5 * np.sin(np.deg2rad(lat))[:, None] ** 2) * (0.6 + 0.6 * land)

    with netCDF4.Dataset(path, "w", format="NETCDF4") as ds:
        ds.title = "ncgaze demo dataset"
        ds.source = "docs/demo_data.py: synthetic tas and discharge over real SRTM15+ relief"
        ds.references = RELIEF_DOI
        ds.Conventions = "CF-1.8"
        ds.createDimension("time", None)
        ds.createDimension("lat", lat.size)
        ds.createDimension("lon", lon.size)
        ds.createDimension("station", len(STATIONS))

        t = ds.createVariable("time", "i4", ("time",))
        t.units, t.calendar, t.standard_name = "days since 2023-01-01", "standard", "time"
        t[:] = np.arange(DAYS)
        for name, values, units in (("lat", lat, "degrees_north"), ("lon", lon, "degrees_east")):
            v = ds.createVariable(name, "f4", (name,))
            v.units, v.standard_name = units, {"lat": "latitude", "lon": "longitude"}[name]
            v[:] = values

        z = ds.createVariable("elevation", "f4", ("lat", "lon"), zlib=True)
        z.standard_name, z.long_name, z.units = (
            "height_above_mean_sea_level",
            "Surface elevation (sea floor negative)",
            "m",
        )
        z.source = RELIEF_SOURCE
        z[:] = elevation
        mask = ds.createVariable("land_fraction", "f4", ("lat", "lon"), zlib=True)
        mask.standard_name, mask.long_name, mask.units = "land_area_fraction", "Land fraction", "1"
        mask.source = RELIEF_SOURCE
        mask[:] = land

        tas = ds.createVariable(
            "tas",
            "f4",
            ("time", "lat", "lon"),
            zlib=True,
            complevel=4,
            chunksizes=(1, lat.size, lon.size),
            fill_value=np.float32(1e20),
            least_significant_digit=2,
        )
        tas.standard_name, tas.long_name, tas.units = (
            "air_temperature",
            "Near-surface air temperature",
            "K",
        )
        tas.comment = "synthetic"
        weather = weather_noise(rng, shape)
        for d in range(DAYS):
            season = -np.cos(2 * np.pi * (d - lag) / DAYS) * sign  # +1 at the height of summer
            weather = np.roll(0.85 * weather + 0.55 * weather_noise(rng, shape), 3, axis=1)
            tas[d] = mean + amplitude * season + storminess * (1 - 0.35 * season) * weather

        name = ds.createVariable("station_name", str, ("station",))
        slat = ds.createVariable("station_lat", "f4", ("station",))
        slon = ds.createVariable("station_lon", "f4", ("station",))
        slat.units, slon.units = "degrees_north", "degrees_east"
        q = ds.createVariable("discharge", "f4", ("time", "station"), zlib=True)
        q.standard_name, q.long_name, q.units = (
            "water_volume_transport_in_river_channel",
            "River discharge",
            "m3 s-1",
        )
        q.coordinates = "station_name station_lat station_lon"
        q.comment = "synthetic"
        for i, (sname, y, x, regime) in enumerate(STATIONS):
            name[i], slat[i], slon[i] = sname, y, x
            q[:, i] = hydrograph(rng, regime)
    return path


def make_zarr(nc_path: Path) -> Path:
    import xarray as xr

    store = nc_path.with_suffix(".zarr")
    with xr.open_dataset(nc_path) as ds:
        ds.to_zarr(store, mode="w", zarr_format=3, consolidated=False)
    return store


if __name__ == "__main__":
    nc = make_demo(sys.argv[1] if len(sys.argv) > 1 else "docs/demo")
    print(nc)
    print(make_zarr(nc))
