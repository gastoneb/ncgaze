"""Longitude and latitude to the x and y of a CF grid mapping, to place a coastline on a map.

Forward only, in numpy, on the ellipsoid the mapping names (Snyder, "Map Projections: A
Working Manual", USGS 1987). project(mapping) gives a function of (longitude, latitude) in
degrees, returning x and y in metres; rotated poles return rotated longitude and latitude in
degrees, and geostationary views scan angles in radians. Points a projection cannot show
(the far side of the globe) come back as NaN.
"""

from __future__ import annotations

import math
import re

import numpy as np

from .coords import attr

WGS84 = (6378137.0, 298.257223563)


def _number(mapping, name: str, default=None):
    value = attr(mapping, name, default)
    if value is None:
        return None
    value = np.atleast_1d(np.asarray(value, dtype=float))
    return [float(v) for v in value] if value.size > 1 else float(value[0])


def _ellipsoid(mapping) -> tuple[float, float]:
    """(semi-major axis in metres, eccentricity). CF leaves out the shape at times: WGS 84."""
    radius = _number(mapping, "earth_radius")
    if radius is not None:
        return radius, 0.0
    a = _number(mapping, "semi_major_axis")
    inverse = _number(mapping, "inverse_flattening")
    b = _number(mapping, "semi_minor_axis")
    if a is None:
        a, inverse = WGS84 if inverse is None else (WGS84[0], inverse)
    if inverse is not None:
        f = 1 / inverse if inverse else 0.0
    elif b is not None:
        f = 1 - b / a
    else:
        f = 0.0
    return a, math.sqrt(max(0.0, 2 * f - f * f))


def _t(phi, e):
    s = e * np.sin(phi)
    return np.tan(np.pi / 4 - phi / 2) / ((1 - s) / (1 + s)) ** (e / 2)


def _m(phi, e):
    return np.cos(phi) / np.sqrt(1 - (e * np.sin(phi)) ** 2)


def _q(phi, e):
    s = np.sin(phi)
    if e == 0:
        return 2 * s
    return (1 - e * e) * (s / (1 - (e * s) ** 2) - np.log((1 - e * s) / (1 + e * s)) / (2 * e))


def _wrap(dlon):
    return (dlon + np.pi) % (2 * np.pi) - np.pi


def _parallels(mapping) -> list[float]:
    sp = _number(mapping, "standard_parallel")
    return [] if sp is None else [math.radians(v) for v in np.atleast_1d(sp)]


def _rotated(mapping):
    pole_lat = math.radians(_number(mapping, "grid_north_pole_latitude"))
    pole_lon = math.radians(_number(mapping, "grid_north_pole_longitude"))
    turn = _number(mapping, "north_pole_grid_longitude", 0.0)

    def xyz(lon, lat):
        return np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])

    z = xyz(pole_lon, pole_lat)  # the rotated pole, and the rotated origin opposite it
    x = xyz(pole_lon + np.pi, np.pi / 2 - pole_lat)
    y = np.cross(z, x)

    def forward(lon, lat):
        v = xyz(np.radians(lon), np.radians(lat))
        rlat = np.degrees(np.arcsin(np.clip(np.tensordot(z, v, 1), -1, 1)))
        rlon = np.degrees(np.arctan2(np.tensordot(y, v, 1), np.tensordot(x, v, 1))) + turn
        return (rlon + 180) % 360 - 180, rlat

    return forward


def _lambert_conformal(mapping, a, e, lon0, lat0):
    p = _parallels(mapping) or [lat0]
    p1, p2 = p[0], p[-1]
    if abs(p1 - p2) < 1e-10:
        n = math.sin(p1)
    else:
        n = (math.log(_m(p1, e)) - math.log(_m(p2, e))) / (
            math.log(_t(p1, e)) - math.log(_t(p2, e))
        )
    big_f = _m(p1, e) / (n * _t(p1, e) ** n)
    rho0 = a * big_f * _t(lat0, e) ** n

    def forward(lam, phi):
        phi = np.clip(phi, -np.pi / 2 + 1e-9, np.pi / 2 - 1e-9)
        rho = a * big_f * _t(phi, e) ** n
        theta = n * _wrap(lam - lon0)
        return rho * np.sin(theta), rho0 - rho * np.cos(theta)

    return forward


def _albers(mapping, a, e, lon0, lat0):
    p = _parallels(mapping) or [lat0]
    p1, p2 = p[0], p[-1]
    m1, m2, q1, q2 = _m(p1, e), _m(p2, e), _q(p1, e), _q(p2, e)
    n = math.sin(p1) if abs(p1 - p2) < 1e-10 else (m1 * m1 - m2 * m2) / (q2 - q1)
    c = m1 * m1 + n * q1
    rho0 = a * math.sqrt(c - n * _q(lat0, e)) / n

    def forward(lam, phi):
        rho = a * np.sqrt(np.maximum(c - n * _q(phi, e), 0)) / n
        theta = n * _wrap(lam - lon0)
        return rho * np.sin(theta), rho0 - rho * np.cos(theta)

    return forward


def _polar_stereographic(mapping, a, e, lon0, south: bool):
    vertical = _number(mapping, "straight_vertical_longitude_from_pole")
    lon0 = lon0 if vertical is None else math.radians(vertical)
    p = _parallels(mapping)
    k0 = _number(mapping, "scale_factor_at_projection_origin", 1.0)

    def forward(lam, phi):
        if south:
            lam, phi, lon = -lam, -phi, -lon0
        else:
            lon = lon0
        if p:
            pc = -p[0] if south else p[0]
            rho = a * _m(pc, e) * _t(phi, e) / _t(pc, e)
        else:
            rho = 2 * a * k0 * _t(phi, e) / math.sqrt((1 + e) ** (1 + e) * (1 - e) ** (1 - e))
        dl = lam - lon
        x, y = rho * np.sin(dl), -rho * np.cos(dl)
        return (-x, -y) if south else (x, y)

    return forward


def _mercator(mapping, a, e, lon0):
    p = _parallels(mapping)
    k0 = _m(p[0], e) if p else _number(mapping, "scale_factor_at_projection_origin", 1.0)

    def forward(lam, phi):
        phi = np.clip(phi, np.radians(-85), np.radians(85))
        return a * k0 * _wrap(lam - lon0), -a * k0 * np.log(_t(phi, e))

    return forward


def _meridian(phi, a, e):
    e2 = e * e
    e4, e6 = e2 * e2, e2 * e2 * e2
    return a * (
        (1 - e2 / 4 - 3 * e4 / 64 - 5 * e6 / 256) * phi
        - (3 * e2 / 8 + 3 * e4 / 32 + 45 * e6 / 1024) * np.sin(2 * phi)
        + (15 * e4 / 256 + 45 * e6 / 1024) * np.sin(4 * phi)
        - (35 * e6 / 3072) * np.sin(6 * phi)
    )


def _transverse_mercator(mapping, a, e, lon0, lat0):
    k0 = _number(mapping, "scale_factor_at_central_meridian", 1.0)
    ep2 = e * e / (1 - e * e)
    m0 = _meridian(lat0, a, e)

    def forward(lam, phi):
        dl = _wrap(lam - lon0)
        dl = np.where(np.abs(dl) < np.radians(60), dl, np.nan)  # the series holds near the middle
        s, c = np.sin(phi), np.cos(phi)
        n = a / np.sqrt(1 - (e * s) ** 2)
        t, cc, aa = np.tan(phi) ** 2, ep2 * c * c, dl * c
        x = (
            k0
            * n
            * (
                aa
                + (1 - t + cc) * aa**3 / 6
                + (5 - 18 * t + t * t + 72 * cc - 58 * ep2) * aa**5 / 120
            )
        )
        y = k0 * (
            _meridian(phi, a, e)
            - m0
            + n
            * np.tan(phi)
            * (
                aa**2 / 2
                + (5 - t + 9 * cc + 4 * cc * cc) * aa**4 / 24
                + (61 - 58 * t + t * t + 600 * cc - 330 * ep2) * aa**6 / 720
            )
        )
        return x, y

    return forward


def _lambert_azimuthal(mapping, a, e, lon0, lat0):
    qp = _q(np.pi / 2, e)
    polar = abs(abs(lat0) - np.pi / 2) < 1e-10
    if not polar:
        beta1 = math.asin(_q(lat0, e) / qp)
        rq = a * math.sqrt(qp / 2)
        d = a * _m(lat0, e) / (rq * math.cos(beta1))

    def forward(lam, phi):
        dl = lam - lon0
        q = _q(phi, e)
        if polar:
            north = lat0 > 0
            rho = a * np.sqrt(np.maximum(qp - q if north else qp + q, 0))
            return rho * np.sin(dl), (-1 if north else 1) * rho * np.cos(dl)
        beta = np.arcsin(np.clip(q / qp, -1, 1))
        cos_c = math.sin(beta1) * np.sin(beta) + math.cos(beta1) * np.cos(beta) * np.cos(dl)
        b = rq * np.sqrt(2 / np.where(cos_c > -0.99, 1 + cos_c, np.nan))
        x = b * d * np.cos(beta) * np.sin(dl)
        y = (b / d) * (math.cos(beta1) * np.sin(beta) - math.sin(beta1) * np.cos(beta) * np.cos(dl))
        return x, y

    return forward


def _geostationary(mapping, a, e, lon0):
    """Scan angles in radians, as GOES and Meteosat store them (multiply by the height for
    CF's metres). The far side of the globe, and space, are NaN."""
    h = _number(mapping, "perspective_point_height")
    big_h = h + a
    b = a * math.sqrt(1 - e * e)
    sweep_x = str(attr(mapping, "sweep_angle_axis", "y") or "y").lower() == "x"

    def forward(lam, phi):
        phic = np.arctan((b * b) / (a * a) * np.tan(phi))
        rc = b / np.sqrt(1 - (e * np.cos(phic)) ** 2)
        sx = big_h - rc * np.cos(phic) * np.cos(lam - lon0)
        sy = -rc * np.cos(phic) * np.sin(lam - lon0)
        sz = rc * np.sin(phic)
        seen = np.where(big_h * (big_h - sx) >= sy * sy + (a * a) / (b * b) * sz * sz, 1, np.nan)
        if sweep_x:
            x, y = np.arcsin(-sy / np.sqrt(sx * sx + sy * sy + sz * sz)), np.arctan(sz / sx)
        else:
            x, y = np.arctan(-sy / sx), np.arcsin(sz / np.sqrt(sx * sx + sy * sy + sz * sz))
        return x * seen, y * seen

    return forward


SUPPORTED = (
    "rotated_latitude_longitude",
    "lambert_conformal_conic",
    "polar_stereographic",
    "stereographic",  # polar only
    "mercator",
    "transverse_mercator",
    "lambert_azimuthal_equal_area",
    "albers_conical_equal_area",
    "geostationary",
)


class Params(dict):
    """Grid mapping attributes, readable with coords.attr like a netCDF variable."""

    def ncattrs(self):
        return list(self)

    def getncattr(self, name):
        return self[name]


_HUGHES = {"semi_major_axis": 6378273.0, "semi_minor_axis": 6356889.449}
_STEREO = "polar_stereographic"
# Grids often named by an EPSG code alone, in crs_wkt or spatial_ref (GDAL, rioxarray).
EPSG = {
    3413: {"grid_mapping_name": _STEREO, "latitude_of_projection_origin": 90.0,
           "standard_parallel": 70.0, "straight_vertical_longitude_from_pole": -45.0},
    3411: {"grid_mapping_name": _STEREO, "latitude_of_projection_origin": 90.0,
           "standard_parallel": 70.0, "straight_vertical_longitude_from_pole": -45.0, **_HUGHES},
    3412: {"grid_mapping_name": _STEREO, "latitude_of_projection_origin": -90.0,
           "standard_parallel": -70.0, "straight_vertical_longitude_from_pole": 0.0, **_HUGHES},
    3976: {"grid_mapping_name": _STEREO, "latitude_of_projection_origin": -90.0,
           "standard_parallel": -70.0, "straight_vertical_longitude_from_pole": 0.0},
    3031: {"grid_mapping_name": _STEREO, "latitude_of_projection_origin": -90.0,
           "standard_parallel": -71.0, "straight_vertical_longitude_from_pole": 0.0},
    3995: {"grid_mapping_name": _STEREO, "latitude_of_projection_origin": 90.0,
           "standard_parallel": 71.0, "straight_vertical_longitude_from_pole": 0.0},
    6931: {"grid_mapping_name": "lambert_azimuthal_equal_area",
           "latitude_of_projection_origin": 90.0, "longitude_of_projection_origin": 0.0},
    6932: {"grid_mapping_name": "lambert_azimuthal_equal_area",
           "latitude_of_projection_origin": -90.0, "longitude_of_projection_origin": 0.0},
}  # fmt: skip


def from_epsg(code: int) -> Params | None:
    """CF parameters for an EPSG code: UTM zones on WGS 84 (326xx north, 327xx south) and
    common polar grids."""
    if code in EPSG:
        return Params(EPSG[code])
    if 32601 <= code <= 32660 or 32701 <= code <= 32760:
        zone = code % 100
        return Params(
            grid_mapping_name="transverse_mercator",
            longitude_of_central_meridian=6.0 * zone - 183,
            latitude_of_projection_origin=0.0,
            scale_factor_at_central_meridian=0.9996,
            false_easting=500000.0,
            false_northing=0.0 if code < 32700 else 10000000.0,
        )
    return None


def epsg_code(mapping) -> int | None:
    """The EPSG code a grid mapping names, in epsg_code ("EPSG:3413") or, last, in the WKT."""
    for name in ("epsg_code", "crs_wkt", "spatial_ref"):
        text = str(attr(mapping, name, "") or "")
        found = re.findall(r'EPSG"?\s*[,:]\s*"?(\d+)', text, flags=re.IGNORECASE)
        if found:
            return int(found[-1])  # the WKT's own ID comes last, after those of its parts
    return None


def resolve(mapping) -> Params | None:
    """The CF parameters of a grid mapping that project knows, from its attributes or from
    the EPSG code it names; None if neither is known."""
    name = str(attr(mapping, "grid_mapping_name", "") or "")
    if name in SUPPORTED:
        return Params({k: mapping.getncattr(k) for k in mapping.ncattrs()})
    code = epsg_code(mapping)
    return from_epsg(code) if code is not None else None


def project(mapping):
    """A function from (longitude, latitude) in degrees to the mapping's x and y, or None for
    a mapping it does not know or whose parameters are missing."""
    mapping = resolve(mapping)
    if mapping is None:
        return None
    name = mapping["grid_mapping_name"]
    try:
        if name == "rotated_latitude_longitude":
            return _rotated(mapping)
        a, e = _ellipsoid(mapping)
        lon0 = _number(mapping, "longitude_of_central_meridian")
        if lon0 is None:
            lon0 = _number(mapping, "longitude_of_projection_origin", 0.0)
        lon0 = math.radians(lon0)
        lat0 = math.radians(_number(mapping, "latitude_of_projection_origin", 0.0))
        if name == "lambert_conformal_conic":
            fwd = _lambert_conformal(mapping, a, e, lon0, lat0)
        elif name == "albers_conical_equal_area":
            fwd = _albers(mapping, a, e, lon0, lat0)
        elif name.endswith("stereographic"):
            if abs(abs(lat0) - math.pi / 2) > 1e-10 and name == "stereographic":
                return None  # oblique: rare in gridded data
            fwd = _polar_stereographic(mapping, a, e, lon0, south=lat0 < 0)
        elif name == "mercator":
            fwd = _mercator(mapping, a, e, lon0)
        elif name == "transverse_mercator":
            fwd = _transverse_mercator(mapping, a, e, lon0, lat0)
        elif name == "lambert_azimuthal_equal_area":
            fwd = _lambert_azimuthal(mapping, a, e, lon0, lat0)
        else:
            fwd = _geostationary(mapping, a, e, lon0)
    except (TypeError, ValueError, ZeroDivisionError):  # a parameter missing or out of range
        return None
    false_x = _number(mapping, "false_easting", 0.0) or 0.0
    false_y = _number(mapping, "false_northing", 0.0) or 0.0

    def forward(lon, lat):
        with np.errstate(all="ignore"):
            x, y = fwd(np.radians(lon), np.radians(lat))
        return x + false_x, y + false_y

    return forward
