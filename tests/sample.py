"""Build a small CF-style NetCDF file that exercises most of ncgaze's features."""

from __future__ import annotations

import netCDF4
import numpy as np


def make_sample(path: str) -> str:
    rng = np.random.default_rng(0)
    with netCDF4.Dataset(path, "w", format="NETCDF4") as ds:
        ds.title = "ncgaze sample dataset"
        ds.institution = "Nowhere Lab"
        ds.Conventions = "CF-1.8"
        ds.history = (
            "2026-01-01 created by make_sample\n"
            "2026-01-02 [processed] with a very long history line " + "x" * 200
        )

        ds.createDimension("time", None)
        ds.createDimension("lev", 3)
        ds.createDimension("lat", 36)
        ds.createDimension("lon", 72)
        ds.createDimension("nv", 2)
        ds.createDimension("station", 4)

        time = ds.createVariable("time", "f8", ("time",))
        time.units = "days since 2000-01-01"
        time.calendar = "standard"
        time.bounds = "time_bnds"
        days = np.array([15.5, 45.0, 74.5, 105.0, 135.5, 166.0])  # mid-month
        time[:] = days
        tb = ds.createVariable("time_bnds", "f8", ("time", "nv"))
        tb[:] = np.stack([days - 15, days + 15], axis=1)

        lev = ds.createVariable("lev", "f4", ("lev",))
        lev.units = "hPa"
        lev.positive = "down"
        lev[:] = [1000, 850, 500]

        lat = ds.createVariable("lat", "f4", ("lat",))
        lat.units = "degrees_north"
        lat[:] = np.arange(-87.5, 90, 5)
        lon = ds.createVariable("lon", "f4", ("lon",))
        lon.units = "degrees_east"
        lon[:] = np.arange(0, 360, 5)

        crs = ds.createVariable("crs", "i4")
        crs.grid_mapping_name = "latitude_longitude"

        la, lo = np.meshgrid(np.deg2rad(lat[:]), np.deg2rad(lon[:]), indexing="ij")
        tas = ds.createVariable(
            "tas", "f4", ("time", "lat", "lon"), zlib=True, complevel=4, fill_value=np.float32(1e20)
        )
        tas.long_name = "Near-surface air temperature"
        tas.standard_name = "air_temperature"
        tas.units = "K"
        tas.grid_mapping = "crs"
        field = np.stack([250 + 45 * np.cos(la) + 5 * np.sin(2 * lo + t) for t in range(6)])
        masked = np.ma.masked_array(field, mask=np.zeros_like(field, bool))
        masked.mask[:, 10:14, 20:30] = True  # a hole of missing data
        tas[:] = masked

        ua = ds.createVariable(
            "ua", "i2", ("time", "lev", "lat", "lon"), fill_value=np.int16(-32767)
        )
        ua.long_name = "Eastward wind"
        ua.units = "m s-1"
        ua.scale_factor = np.float32(0.01)
        ua.add_offset = np.float32(0.0)
        ua[:] = np.stack([[30 * np.sin(2 * la) * (k + 1) / 3 for k in range(3)] for _ in range(6)])

        anom = ds.createVariable("anomaly", "f4", ("lat", "lon"))
        anom.long_name = "Temperature anomaly"
        anom.units = "K"
        anom[:] = 3 * np.sin(la * 3) * np.cos(lo)

        names = ds.createVariable("station_name", str, ("station",))
        for i, n in enumerate(["Galt", "Winnipeg", "Hope", "Mission"]):
            names[i] = n
        flow = ds.createVariable("flow", "f4", ("time", "station"))
        flow.units = "m3 s-1"
        flow.long_name = "River discharge"
        flow.coordinates = "station_name"
        flow[:] = rng.gamma(2.0, 50.0, size=(6, 4))

        g = ds.createGroup("forecast")
        g.description = "a nested group"
        g.createDimension("step", 48)
        step = g.createVariable("step", "i4", ("step",))
        step.units = "hours since 2000-06-01 00:00"
        step[:] = np.arange(48)
        q = g.createVariable("q", "f8", ("step",))
        q.units = "m3 s-1"
        q.long_name = "Forecast discharge"
        q[:] = 100 + 40 * np.sin(np.arange(48) / 6)
    return path


def make_curvilinear(path: str) -> str:
    """A ROMS-like curvilinear grid: 2-D lat/lon, latitude increasing with y, no 1-D coords."""
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("time", 2)
        ds.createDimension("y", 4)
        ds.createDimension("x", 5)
        y, x = np.mgrid[0:4, 0:5]
        lat = ds.createVariable("lat", "f8", ("y", "x"))
        lat.units = "degree_north"
        lat[:] = 40 + y + 0.1 * x
        lon = ds.createVariable("lon", "f8", ("y", "x"))
        lon.standard_name = "longitude"
        lon[:] = -90 + x - 0.1 * y
        temp = ds.createVariable("temp", "f4", ("time", "y", "x"))
        temp.units = "degC"
        temp.coordinates = "lat lon"
        temp[:] = np.stack([10 * y + x, 10 * y + x + 100])
    return path


def make_mesh(path: str) -> str:
    """A tiny UGRID mesh with a field on its faces, and an ocean s-coordinate whose
    formula_terms name both a coefficient and a 2-D field (as in ROMS)."""
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("node", 4)
        ds.createDimension("face", 2)
        ds.createDimension("corner", 3)
        ds.createDimension("s", 3)
        mesh = ds.createVariable("mesh", "i4")
        mesh.cf_role = "mesh_topology"
        mesh.node_coordinates = "node_x node_y"
        mesh.face_node_connectivity = "face_nodes"
        ds.createVariable("face_nodes", "i4", ("face", "corner"))[:] = [[0, 1, 2], [1, 3, 2]]
        for name, units in (("node_x", "degrees_east"), ("node_y", "degrees_north")):
            v = ds.createVariable(name, "f8", ("node",))
            v.units = units
            v[:] = [0, 1, 0, 1]
        s = ds.createVariable("s", "f8", ("s",))
        s.formula_terms = "s: s C: Cs eta: zeta"
        s[:] = [-0.8, -0.5, -0.2]
        ds.createVariable("Cs", "f8", ("s",))[:] = [-0.9, -0.6, -0.1]
        ds.createVariable("zeta", "f4", ("s", "face"))[:] = 0.5
        depth = ds.createVariable("depth", "f4", ("face",))
        depth.mesh, depth.location = "mesh", "face"
        depth[:] = [10, 20]
    return path


def make_points(path: str, n: int = 3000) -> str:
    """Values on the nodes of an unstructured mesh, placed by projected x/y in metres."""
    rng = np.random.default_rng(0)
    x = rng.uniform(400_000, 500_000, n)
    y = rng.uniform(4_900_000, 4_950_000, n)
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("time", 3)
        ds.createDimension("node", n)
        t = ds.createVariable("time", "f8", ("time",))
        t.units = "days since 2000-01-01"
        t[:] = [0, 1, 2]
        for name, values in (("x", x), ("y", y)):
            v = ds.createVariable(name, "f8", ("node",))
            v.units = "m"
            v.standard_name = f"projection_{name}_coordinate"
            v[:] = values
        head = ds.createVariable("head", "f4", ("time", "node"))
        head.units = "m"
        head.coordinates = "x y"
        head[:] = (x - 400_000) / 1000 + np.arange(3)[:, None]  # rising eastward
    return path


def make_grib(path: str) -> str:
    """A GRIB2 file mixing levels as forecast downloads do: 2 m temperature, 10 m wind and
    temperature on two pressure levels, at two times, on a 5 x 8 grid. The 2 m and 10 m
    fields keep it from forming one dataset."""
    import eccodes

    with open(path, "wb") as f:
        for hour in (0, 12):
            for name, level_type, level, base in (
                ("2t", "heightAboveGround", 2, 280.0),
                ("10u", "heightAboveGround", 10, 5.0),
                ("t", "isobaricInhPa", 850, 270.0),
                ("t", "isobaricInhPa", 500, 250.0),
            ):
                h = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
                for key, value in {
                    "Ni": 8,
                    "Nj": 5,
                    "latitudeOfFirstGridPointInDegrees": 60.0,
                    "latitudeOfLastGridPointInDegrees": 40.0,
                    "longitudeOfFirstGridPointInDegrees": 0.0,
                    "longitudeOfLastGridPointInDegrees": 35.0,
                    "iDirectionIncrementInDegrees": 5.0,
                    "jDirectionIncrementInDegrees": 5.0,
                    "dataDate": 20240101,
                    "dataTime": hour * 100,
                    "shortName": name,
                    "typeOfLevel": level_type,
                    "level": level,
                }.items():
                    eccodes.codes_set(h, key, value)
                values = base + hour / 12 + np.arange(40.0) / 10  # rises along each row
                eccodes.codes_set_values(h, values)
                eccodes.codes_write(h, f)
                eccodes.codes_release(h)
    return path


def make_ensemble(path: str, members: int = 12, times: int = 40) -> str:
    """A forecast: members that start together and drift apart, on a small grid. The member
    dimension is named "run", and is an ensemble only by its coordinate's standard_name.
    Member 3 is missing throughout and member 5 stops halfway."""
    rng = np.random.default_rng(1)
    with netCDF4.Dataset(path, "w") as ds:
        for name, n in (("time", times), ("run", members), ("lat", 3), ("lon", 4)):
            ds.createDimension(name, n)
        t = ds.createVariable("time", "f8", ("time",))
        t.units, t.standard_name = "hours since 2024-03-01", "time"
        t[:] = np.arange(times) * 6.0
        r = ds.createVariable("run", "i4", ("run",))
        r.standard_name, r[:] = "realization", np.arange(members)
        for name, values, units in (
            ("lat", [40.0, 45.0, 50.0], "degrees_north"),
            ("lon", [0.0, 5.0, 10.0, 15.0], "degrees_east"),
        ):
            v = ds.createVariable(name, "f4", (name,))
            v.units, v[:] = units, values
        tas = ds.createVariable("tas", "f4", ("time", "run", "lat", "lon"), fill_value=-999.0)
        tas.units, tas.long_name = "K", "2 m temperature"
        days = np.arange(times) / 4
        drift = np.cumsum(rng.normal(0, 0.45, (times, members)), axis=0)
        drift[0] = 0
        series = 278 + 4 * np.sin(2 * np.pi * (days - 0.25))[:, None] + 0.3 * days[:, None] + drift
        series[:, 3] = np.nan
        series[times // 2 :, 5] = np.nan
        grid = series[:, :, None, None] - np.arange(3)[:, None] + np.arange(4) * 0.5
        tas[:] = np.ma.masked_invalid(grid)
    return path
