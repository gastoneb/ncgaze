"""Real weather for the interactive GIF: python docs/weather_data.py docs/demo/weather.nc

Downloads today's 00 UTC run of Environment and Climate Change Canada's Global Ensemble
Prediction System (about 200 MB, as every file holds all the ensemble's members) and keeps
the control forecast, every 6 hours for 5 days. A new recording shows that day's weather.
"""

import re
import sys
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen

import eccodes
import netCDF4
import numpy as np

FOLDER = "https://dd.weather.gc.ca/today/ensemble/geps/grib2/raw/00"
FIELDS = ("UGRD_ISBL_0250", "VGRD_ISBL_0250", "PWAT_EATM_0")
STEPS = range(0, 121, 6)


def control(data: bytes) -> np.ndarray:
    """The control forecast in a GRIB file: south to north, from 0 degrees east."""
    while data:
        h = eccodes.codes_new_from_message(data)
        try:
            data = data[eccodes.codes_get(h, "totalLength") :]
            if eccodes.codes_get(h, "perturbationNumber") == 0:
                values = eccodes.codes_get_values(h).reshape(361, 720)
                west = eccodes.codes_get(h, "longitudeOfFirstGridPointInDegrees") % 360
                north_first = eccodes.codes_get(h, "latitudeOfFirstGridPointInDegrees") > 0
                values = np.roll(values, round(west / 0.5), axis=1)
                return values[::-1] if north_first else values
        finally:
            eccodes.codes_release(h)
    raise ValueError("no control forecast in this file")


def main(target: str) -> None:
    listing = urlopen(f"{FOLDER}/000/", timeout=60).read().decode()
    run = re.search(r"_(\d{10})_P000_allmbrs", listing).group(1)

    def field(name: str, step: int) -> np.ndarray:
        file = f"CMC_geps-raw_{name}_latlon0p5x0p5_{run}_P{step:03}_allmbrs.grib2"
        with urlopen(f"{FOLDER}/{step:03}/{file}", timeout=180) as r:
            return control(r.read())

    with ThreadPoolExecutor(6) as pool:
        u, v, pwat = (np.stack(list(pool.map(lambda s, n=n: field(n, s), STEPS))) for n in FIELDS)

    with netCDF4.Dataset(target, "w") as ds:
        ds.title = "Global weather forecast (GEPS control)"
        ds.source = "Data source: Environment and Climate Change Canada"
        axes = {
            "time": (STEPS, f"hours since {run[:4]}-{run[4:6]}-{run[6:8]} {run[8:]}:00"),
            "lat": (np.arange(-90, 90.1, 0.5), "degrees_north"),
            "lon": (np.arange(0, 360, 0.5), "degrees_east"),
        }
        for name, (values, units) in axes.items():
            ds.createDimension(name, len(values))
            c = ds.createVariable(name, "f4", (name,))
            c.units, c[:] = units, list(values)
        for name, values, long_name, units in (
            ("jet", np.hypot(u, v), "Wind speed at 250 hPa", "m s-1"),
            ("pwat", pwat, "Precipitable water", "mm"),
        ):
            x = ds.createVariable(
                name, "f4", tuple(axes), compression="zlib", chunksizes=(1, 361, 720)
            )
            x.long_name, x.units, x[:] = long_name, units, values


if __name__ == "__main__":
    main(sys.argv[1])
