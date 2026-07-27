"""
----------------------------------------------------
@file: edges.py
@author: Mert-chan
@date: 2026-05-07 (Updated)
@brief: Snapshot-based edge construction for IonoDGNN dynamic graphs.
----------------------------------------------------
"""

from __future__ import annotations
from typing import Literal
import numpy as np
from apexpy import Apex
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import os

from .edges_core import (
    build_knn_neighbors,
    compute_edge_features,
    _zero_baseline,
    ALPHA,
    HION_KM,
    ALL_EDGE_FEATURES,
)


# NOTE: mode="magnetic" is experimental, see edges_core.build_knn_neighbors.
def build_edges_for_snapshots(
    positions_list: list[np.ndarray],
    identifiers_list: list[np.ndarray],
    datetimes: list[np.datetime64],
    mode: Literal["geodetic", "magnetic"] = "geodetic",
    edge_features: list[str] = None,
    k: int = 4,
    alpha: float = ALPHA,
    periodic_lon: bool = True,
    normalize: bool = True,
    n_jobs: int = -1,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    if edge_features is None:
        edge_features = ALL_EDGE_FEATURES

    n_snapshots = len(datetimes)
    print(f"\nBuilding edges for {n_snapshots} snapshots...")
    print(f"Mode: {mode}, k={k}, features: {edge_features}")

    date_to_apex = {}
    snapshot_apex = []
    for dt in datetimes:
        date = dt.astype('datetime64[D]').astype(object)
        if date not in date_to_apex:
            date_to_apex[date] = Apex(date=date)
        snapshot_apex.append(date_to_apex[date])

    mag_coords_list = []
    for pos, apex_inst in zip(positions_list, snapshot_apex):
        lat, lon = pos[:, 0], pos[:, 1]
        mag_lat, mag_lon = apex_inst.convert(lat, lon, "geo", "qd", height=HION_KM)
        mag_coords_list.append((mag_lat, mag_lon))

    if n_jobs == -1:
        n_jobs = os.cpu_count()

    worker = partial(
        _process_snapshot,
        mode=mode,
        edge_features=edge_features,
        k=k,
        alpha=alpha,
        periodic_lon=periodic_lon,
        normalize=normalize,
    )

    with ProcessPoolExecutor(max_workers=n_jobs) as executor:
        futures = [
            executor.submit(worker, pos, ids, dt, mag_lat, mag_lon)
            for pos, ids, dt, (mag_lat, mag_lon) in zip(
                positions_list, identifiers_list, datetimes, mag_coords_list
            )
        ]
        results = [f.result() for f in futures]

    edge_indices_list, edge_weights_list = zip(*results)
    return list(edge_indices_list), list(edge_weights_list)


# Called by ProcessPoolExecutor in build_edges_for_snapshots.
def _process_snapshot(
    pos: np.ndarray,
    ids: np.ndarray,
    dt: np.datetime64,
    mag_lat: np.ndarray,
    mag_lon: np.ndarray,
    mode: str,
    edge_features: list[str],
    k: int,
    alpha: float,
    periodic_lon: bool,
    normalize: bool,
) -> tuple[np.ndarray, np.ndarray]:
    n = pos.shape[0]
    if n < 2:
        return np.zeros((2, 0), dtype=np.int64), np.zeros((0, 0), dtype=np.float32)

    idx_knn, dist = build_knn_neighbors(
        positions=pos, mode=mode,
        mag_lat=mag_lat, mag_lon=mag_lon,
        k=k, alpha=alpha, periodic_lon=periodic_lon,
    )

    utc_hour = float(dt.astype('datetime64[h]').astype(int) % 24)
    zero_baseline = _zero_baseline(idx_knn, ids)
    edge_attr = compute_edge_features(
        mode=mode, edge_features=edge_features, dist=dist,
        zero_baseline=zero_baseline,
        geo_lat=pos[:, 0], geo_lon=pos[:, 1],
        mag_lat=mag_lat, mag_lon=mag_lon,
        idx=idx_knn, utc_hour=utc_hour, normalize=normalize,
    )

    k_eff = idx_knn.shape[1]
    src = np.repeat(np.arange(n), k_eff)
    dst = idx_knn.ravel()
    mask = src != dst
    edge_index = np.stack([src[mask], dst[mask]], axis=0).astype(np.int64)
    edge_feats = edge_attr.reshape(-1, edge_attr.shape[-1])[mask]

    return edge_index, edge_feats

# NOTE: mode="magnetic" is experimental, see edges_core.build_knn_neighbors.
def build_edges_for_snapshot(
    positions: np.ndarray,
    identifiers: np.ndarray,
    datetime: np.datetime64,
    mode: Literal["geodetic", "magnetic"] = "geodetic",
    edge_features: list[str] = None,
    apex_inst: Apex | None = None,
    k: int = 4,
    alpha: float = ALPHA,
    periodic_lon: bool = True,
    normalize: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    if edge_features is None:
        edge_features = ALL_EDGE_FEATURES

    n = positions.shape[0]
    if n < 2:
        return np.zeros((2, 0), dtype=np.int64), np.zeros((0, 0), dtype=np.float32)

    if apex_inst is None:
        date = datetime.astype('datetime64[D]').astype(object)
        apex_inst = Apex(date=date)

    lat, lon = positions[:, 0], positions[:, 1]
    mag_lat, mag_lon = apex_inst.convert(lat, lon, "geo", "qd", height=HION_KM)

    idx, dist = build_knn_neighbors(
        positions=positions, mode=mode,
        mag_lat=mag_lat, mag_lon=mag_lon,
        k=k, alpha=alpha, periodic_lon=periodic_lon,
    )

    utc_hour = float(datetime.astype('datetime64[h]').astype(int) % 24)
    zero_baseline = _zero_baseline(idx, identifiers)
    edge_attr = compute_edge_features(
        mode=mode, edge_features=edge_features, dist=dist,
        zero_baseline=zero_baseline,
        geo_lat=lat, geo_lon=lon,
        mag_lat=mag_lat, mag_lon=mag_lon,
        idx=idx, utc_hour=utc_hour, normalize=normalize,
    )

    k_eff = idx.shape[1]
    src = np.repeat(np.arange(n), k_eff)
    dst = idx.ravel()
    mask = src != dst
    edge_index = np.stack([src[mask], dst[mask]], axis=0).astype(np.int64)
    edge_feats = edge_attr.reshape(-1, edge_attr.shape[-1])[mask]

    return edge_index, edge_feats