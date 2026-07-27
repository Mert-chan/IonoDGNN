"""
----------------------------------------------------
@file: edges_core.py
@author: Mert-chan
@date: 2026-05-07 (Updated)
@brief: Core edge construction logic for IonoDGNN dynamic graphs, including K-NN search and edge feature computation.
----------------------------------------------------
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Literal, Optional
import numpy as np
from apexpy import Apex
from sklearn.neighbors import BallTree, KDTree

from .geometry import HION, RE

HION_KM = HION / 1e3
R_SHELL_M = float(RE + HION)
ALPHA = 0.5

# Predefined edge feature names, used in config.json and validated in compute_edge_features().
ALL_EDGE_FEATURES = [
    'distance',
    'zero_baseline',
    'delta_geo_lat',
    'delta_geo_lon',
    'delta_mag_lat',
    'delta_mag_lon',
    'delta_lst_angular',
]

# Normalization scales for each edge feature, used when normalize=True in compute_edge_features(). 
# These are computed manually using training data statistics to ensure consistent scaling across different runs and datasets.
EDGE_FEATURE_SCALES = {
    'distance':          {'geodetic': 1400,  'magnetic': 1400},
    'zero_baseline':     {'geodetic': 1.0,   'magnetic': 1.0},
    'delta_geo_lat':     {'geodetic': 12,    'magnetic': 12},
    'delta_geo_lon':     {'geodetic': 11,    'magnetic': 11},
    'delta_mag_lat':     {'geodetic': 13,    'magnetic': 13},
    'delta_mag_lon':     {'geodetic': 11,    'magnetic': 11},
    'delta_lst_angular': {'geodetic': 0.19,  'magnetic': 0.19},
}


@dataclass
class KnnGraphW:
    idx: np.ndarray
    dist: np.ndarray
    edge_attr: np.ndarray


def _as_latlon(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float)
    if x.ndim != 2 or x.shape[1] != 2:
        raise ValueError(f"Expected (N,2) [lat,lon], got {x.shape}")
    return x


def _wrap_lon180(lon: np.ndarray) -> np.ndarray:
    return (np.asarray(lon, float) + 180.0) % 360.0 - 180.0


def _wrap_delta_lon(delta: np.ndarray) -> np.ndarray:
    return (delta + 180.0) % 360.0 - 180.0


def _compute_lst(lon_deg: np.ndarray, utc_hour: float) -> np.ndarray:
    return (utc_hour + lon_deg / 15.0) % 24.0


def _mag_feats(mag_lat_deg: np.ndarray, mag_lon_deg: np.ndarray, alpha: float, periodic_lon: bool) -> np.ndarray:
    lon_rad = np.deg2rad(mag_lon_deg % 360.0)
    lat_rad = np.deg2rad(mag_lat_deg)
    y = lat_rad * alpha
    return np.column_stack([np.sin(lon_rad), np.cos(lon_rad), y]) if periodic_lon else np.column_stack([lon_rad, y])


def compute_haversine_distance(lat1: np.ndarray, lon1: np.ndarray,
                               lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    lat1_rad = np.deg2rad(lat1)
    lat2_rad = np.deg2rad(lat2)
    dlat = lat2_rad - lat1_rad
    dlon = np.deg2rad(lon2 - lon1)
    a = np.sin(dlat * 0.5)**2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon * 0.5)**2
    return 2 * np.arcsin(np.sqrt(a)) * R_SHELL_M / 1e3


def _zero_baseline(idx: np.ndarray, identifiers: np.ndarray) -> np.ndarray:
    """Flag edges where two stations observe the same satellite (zero-baseline pair)."""
    if identifiers is None or identifiers.size == 0:
        return np.zeros(idx.shape, dtype=np.float32)
    sats = np.char.add(np.char.add(identifiers[:, 1].astype(str), '|'), identifiers[:, 2].astype(str))
    stations = identifiers[:, 0]
    cross_station = stations[:, None] != stations[idx]
    same_sat = sats[:, None] == sats[idx]
    return (cross_station & same_sat).astype(np.float32)


def _compute_angular_lst_difference(lst_i: np.ndarray, lst_j: np.ndarray) -> np.ndarray:
    """Circular (shortest-arc) LST difference in radians between two node sets."""
    scale = 2 * np.pi / 24.0
    lst_rad_i = lst_i[:, None] * scale
    lst_rad_j = lst_j * scale
    delta = np.abs(np.angle(np.exp(1j * (lst_rad_i - lst_rad_j))))
    return delta.astype(np.float32)


def compute_edge_features(
    mode: Literal["geodetic", "magnetic"],
    edge_features: list[str],
    dist: np.ndarray,
    zero_baseline: np.ndarray,
    geo_lat: np.ndarray,
    geo_lon: np.ndarray,
    mag_lat: Optional[np.ndarray],
    mag_lon: Optional[np.ndarray],
    idx: np.ndarray,
    utc_hour: float,
    normalize: bool = True,
) -> np.ndarray:
    n, k = idx.shape
    scales = EDGE_FEATURE_SCALES
    features = []

    for name in edge_features:
        if name == 'distance':
            feat = dist / scales['distance'][mode] if normalize else dist
            features.append(feat.astype(np.float32))

        elif name == 'zero_baseline':
            features.append(zero_baseline)

        elif name == 'delta_geo_lat':
            feat = geo_lat[idx] - geo_lat[:, None]
            if normalize:
                feat = feat / scales['delta_geo_lat'][mode]
            features.append(feat.astype(np.float32))

        elif name == 'delta_geo_lon':
            feat = _wrap_delta_lon(geo_lon[idx] - geo_lon[:, None])
            if normalize:
                feat = feat / scales['delta_geo_lon'][mode]
            features.append(feat.astype(np.float32))

        elif name == 'delta_mag_lat':
            if mag_lat is None:
                continue
            feat = mag_lat[idx] - mag_lat[:, None]
            if normalize:
                feat = feat / scales['delta_mag_lat'][mode]
            features.append(feat.astype(np.float32))

        elif name == 'delta_mag_lon':
            if mag_lon is None:
                continue
            feat = _wrap_delta_lon(mag_lon[idx] - mag_lon[:, None])
            if normalize:
                feat = feat / scales['delta_mag_lon'][mode]
            features.append(feat.astype(np.float32))

        elif name == 'delta_lst_angular':
            lst = _compute_lst(geo_lon, utc_hour)
            feat = _compute_angular_lst_difference(lst, lst[idx])
            if normalize:
                feat = feat / scales['delta_lst_angular'][mode]
            features.append(feat)

        else:
            raise ValueError(f"Unknown edge feature: '{name}'. Valid: {ALL_EDGE_FEATURES}")

    return np.stack(features, axis=-1).astype(np.float32) if features else np.empty((n, k, 0), dtype=np.float32)



# NOTE: mode="magnetic" is experimental, did not yield significant improvement over
# geodetic in experiments. Paper uses geodetic only. Kept for future investigation.

def build_knn_neighbors(
    positions: np.ndarray,
    mode: Literal["geodetic", "magnetic"],
    mag_lat: np.ndarray,
    mag_lon: np.ndarray,
    k: int,
    alpha: float = ALPHA,
    periodic_lon: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    coords = _as_latlon(positions).copy()
    coords[:, 1] = _wrap_lon180(coords[:, 1])

    n = coords.shape[0]
    k_eff = min(k, n - 1)

    lat, lon = coords[:, 0], coords[:, 1]

    if mode == "geodetic":
        X_geo = np.deg2rad(coords)
        d_rad_geo, idx_geo = BallTree(X_geo, metric="haversine").query(X_geo, k=k_eff + 1)
        idx = idx_geo[:, 1:].astype(np.int64)
        dist = (d_rad_geo[:, 1:] * R_SHELL_M / 1e3).astype(np.float32)
    else:
        F = _mag_feats(mag_lat, mag_lon, alpha=alpha, periodic_lon=periodic_lon)
        _, idx = KDTree(F, metric="euclidean").query(F, k=k_eff + 1)
        idx = idx[:, 1:].astype(np.int64)

        lat_i = np.repeat(lat, k_eff)
        lon_i = np.repeat(lon, k_eff)
        lat_j = lat[idx.ravel()]
        lon_j = lon[idx.ravel()]

        dist = compute_haversine_distance(lat_i, lon_i, lat_j, lon_j).reshape(n, k_eff).astype(np.float32)

    return idx, dist