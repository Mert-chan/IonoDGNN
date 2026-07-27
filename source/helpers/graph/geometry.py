"""
----------------------------------------------------
@file: geometry.py
@author: Mert-chan
@date: 2026-05-07 (Updated)
@brief: Simple geometry helpers for az/el, ECEF, ionospheric pierce point and mapping.
----------------------------------------------------
"""
import math
import numpy as np

HION = 450e3  # 450 km thin-shell height for IPP calculations (meters)

# WGS-84 Reference https://gssc.esa.int/navipedia/index.php/Reference_Frames_in_GNSS
WGS84_A  = 6378137.0
WGS84_F  = 1.0 / 298.257223563
WGS84_E2 = 2 * WGS84_F - WGS84_F * WGS84_F
RE = 6371000.0


def geodetic2ecef(lat, lon, h):
    """Geodetic (deg) + height (m) to ECEF (m), WGS-84."""
    lat, lon = math.radians(lat), math.radians(lon)
    N = WGS84_A / math.sqrt(1.0 - WGS84_E2 * math.sin(lat)**2)
    x = (N + h) * math.cos(lat) * math.cos(lon)
    y = (N + h) * math.cos(lat) * math.sin(lon)
    z = (N * (1.0 - WGS84_E2) + h) * math.sin(lat)
    return np.array([x, y, z])


def ecef2geodetic(x, y, z):
    """ECEF (m) to geodetic lat/lon (deg) and height (m), WGS-84 iterative."""
    a = WGS84_A
    e2 = WGS84_E2
    b2 = a * a * (1.0 - e2)

    lon = math.atan2(y, x)
    r = math.hypot(x, y)
    E2p = a * a - b2

    F = 54 * b2 * z * z
    G = r * r + (1 - e2) * z * z - e2 * E2p
    c = (e2 * e2 * F * r * r) / (G * G * G)
    s = (1 + c + math.sqrt(c * c + 2 * c)) ** (1/3)
    P = F / (3 * (s + 1/s + 1)**2 * G * G)
    Q = math.sqrt(1 + 2 * e2 * e2 * P)

    r0 = (
        -(P * e2 * r) / (1 + Q)
        + math.sqrt(
            0.5 * a * a * (1 + 1 / Q)
            - P * (1 - e2) * z * z / (Q * (1 + Q))
            - 0.5 * P * r * r
        )
    )

    U = math.sqrt((r - e2 * r0)**2 + z * z)
    V = math.sqrt((r - e2 * r0)**2 + (1 - e2) * z * z)
    z0 = b2 * z / (a * V)

    lat = math.atan((z + z0) / r)
    h = U * (1 - b2 / (a * V))

    return math.degrees(lat), math.degrees(lon), h


def ecef2enu_matrix(lat, lon):
    """Local ENU rotation matrix for a receiver at geodetic lat/lon (deg)."""
    lat, lon = math.radians(lat), math.radians(lon)
    sl, cl = math.sin(lat), math.cos(lat)
    sb, cb = math.sin(lon), math.cos(lon)
    return np.array([
        [-sb,     cb,    0.0],
        [-sl*cb, -sl*sb,  cl],
        [ cl*cb,  cl*sb,  sl]
    ])


def enu_vector(rr, rs, lat, lon):
    """Receiver-to-satellite vector in local ENU frame."""
    R = ecef2enu_matrix(lat, lon)
    return R @ (rs - rr)


def az_el(rr, rs, lat, lon):
    """Azimuth (deg, clockwise from N) and elevation (deg) of satellite from receiver."""
    rho = rs - rr
    enu = ecef2enu_matrix(lat, lon) @ rho
    e, n, u = enu
    az = (math.degrees(math.atan2(e, n)) + 360.0) % 360.0
    el = math.degrees(math.atan2(u, math.hypot(e, n)))
    return az, el


def ipp_point(rr, rs, hion=HION):
    """Geocentric lat/lon (deg) of the IPP on the thin ionospheric shell.

    Returns (nan, nan) if the LoS does not intersect the shell.
    """
    Rs = RE + hion
    u = rs - rr
    u = u / max(np.linalg.norm(u), 1e-12)
    r2 = float(np.dot(rr, rr))
    ru = float(np.dot(rr, u))
    disc = ru * ru - (r2 - Rs * Rs)

    if disc < 0:
        return float('nan'), float('nan')

    t = -ru + math.sqrt(disc)
    p = rr + t * u

    lon = math.degrees(math.atan2(p[1], p[0]))
    rnorm = max(np.linalg.norm(p), 1e-12)
    lat = math.degrees(math.asin(p[2] / rnorm))

    return lat, lon


def elevation_vec(rr: np.ndarray, lat_deg: float, lon_deg: float, rs: np.ndarray) -> np.ndarray:
    """Returns elevation angles in degrees for each receiver-satellite pair."""
    rr = np.asarray(rr, dtype=float)
    rs = np.asarray(rs, dtype=float)

    R = ecef2enu_matrix(lat_deg, lon_deg)
    enu = (rs - rr) @ R.T
    e = enu[..., 0]
    n = enu[..., 1]
    u = enu[..., 2]
    horiz = np.hypot(e, n)
    elev = np.degrees(np.arctan2(u, horiz))

    finite_mask = np.all(np.isfinite(rs), axis=-1)
    elev = np.where(finite_mask, elev, np.nan)
    return elev


def ipp_vec(rr: np.ndarray, rs: np.ndarray, hion: float = HION) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns
    -------
    (lat_deg, lon_deg) : tuple of ndarrays shape (...,)
        Geocentric latitude and longitude of IPP in degrees.
    """
    rr = np.asarray(rr, dtype=float)
    rs = np.asarray(rs, dtype=float)

    Rs_shell = RE + hion
    rho = rs - rr
    norm_rho = np.linalg.norm(rho, axis=-1, keepdims=True)
    norm_rho = np.maximum(norm_rho, 1e-12)
    u_dir = rho / norm_rho

    r2 = float(np.dot(rr, rr))
    ru = np.sum(u_dir * rr, axis=-1)
    disc = ru * ru - (r2 - Rs_shell * Rs_shell)

    t = -ru
    pos_disc = disc >= 0.0
    t[pos_disc] = t[pos_disc] + np.sqrt(disc[pos_disc])

    p = rr + t[..., None] * u_dir
    p[~pos_disc] = np.nan

    lon = np.degrees(np.arctan2(p[..., 1], p[..., 0]))
    p_norm = np.linalg.norm(p, axis=-1)
    p_norm = np.maximum(p_norm, 1e-12)
    lat = np.degrees(np.arcsin(p[..., 2] / p_norm))

    lat = np.where(pos_disc, lat, np.nan)
    lon = np.where(pos_disc, lon, np.nan)
    return lat, lon
