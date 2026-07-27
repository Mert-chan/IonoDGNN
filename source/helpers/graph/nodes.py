"""
----------------------------------------------------
@file: nodes.py
@author: Mert-chan
@date: 2026-05-09 (Updated)
@brief: Node feature extraction for IonoDGNN dynamic graph construction.
----------------------------------------------------
"""

from __future__ import annotations
from typing import Iterable, Mapping
import numpy as np

class FeatureNormalizer:
    """Per-feature normalizer supporting min-max and z-score methods.

    Usage::

        normalizer = FeatureNormalizer(cfg)
        norm_values = normalizer(raw_values, "feature_name")
        raw_values = normalizer.denormalize(norm_values, "feature_name")
    """
    def __init__(self, cfg: Mapping | None):
        self._cfg = cfg or {}

    def __call__(self, values: np.ndarray, feature_name: str) -> np.ndarray:
        return self.normalize(values, feature_name)

    def normalize(self, values: np.ndarray, feature_name: str) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float32)
        params = self._cfg.get(feature_name)
        if not params:
            return arr

        method = params.get("method", "").lower()

        if method == "zscore":
            mean, std = params.get("mean", 0.0), params.get("std", 1.0)
            return arr - mean if std == 0 or not np.isfinite(std) else (arr - mean) / std
        
        if method in ("minmax", "log1p+minmax"):
            if method == "log1p+minmax":
                arr = np.log1p(arr)
            
            min_v, max_v = params.get("min"), params.get("max")
            if min_v is None or max_v is None:
                return arr
            
            denom = max_v - min_v
            if denom == 0:
                return arr * 0.0
            
            normalized = (arr - min_v) / denom
            return 2.0 * normalized - 1.0 if params.get("range") == "[-1, 1]" else normalized
        return arr

    def denormalize(self, values: np.ndarray, feature_name: str) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float32)
        params = self._cfg.get(feature_name)
        if not params:
            return arr

        method = params.get("method", "").lower()
        
        if method == "zscore":
            return arr * params.get("std", 1.0) + params.get("mean", 0.0)
        
        if method in ("minmax", "log1p+minmax"):
            min_v, max_v = params.get("min"), params.get("max")
            if min_v is None or max_v is None:
                return np.expm1(arr) if method == "log1p+minmax" else arr
            
            if params.get("range") == "[-1, 1]":
                arr = (arr + 1.0) / 2.0
            
            arr = arr * (max_v - min_v) + min_v
            return np.expm1(arr) if method == "log1p+minmax" else arr
        
        return arr

def collect_dataset_info(obs_all: Mapping) -> tuple[list[str], list[str]]:
    """
    Collect all unique stations and constellations from dataset.
    
    Args:
        obs_all: Nested dict {day: {station: {constellation: xarray.Dataset}}}
    
    Returns:
        all_stations: Sorted list of unique station names
        all_constellations: Sorted list of unique constellation codes
    """
    all_stations = set()
    all_consts = set()
    
    for day_key in sorted(obs_all):
        day = obs_all[day_key]
        for station in day.keys():
            if day[station]:
                all_stations.add(station)
                for const in day[station].keys():
                    all_consts.add(const)
    
    return sorted(all_stations), sorted(all_consts)


def extract_node_snapshots(
    obs_all: Mapping,
    obs_feats: Iterable[str],
    eph_feats: Iterable[str],
    target_var: str,
    normalizer: FeatureNormalizer | None = None,
    min_nodes: int = 5,
    verbose: bool = True,
) -> tuple[list[np.ndarray], list[np.ndarray], dict]:
    """Build per-timestep IPP node feature arrays from obs_all.

    Args:
        obs_all: Nested dict {day: {station: {constellation: xarray.Dataset}}}.
        obs_feats: Observed feature names (x_obs); unavailable in forecast horizon.
        eph_feats: Ephemeris-derived feature names (x_eph); available for all timesteps.
        target_var: Variable name for per-node QC labels.
        normalizer: Optional FeatureNormalizer; skipped if None.
        min_nodes: Snapshots with fewer IPPs than this are dropped.
        verbose: Print dataset summary and climatological base rates.

    Returns:
        features_list: List of (N, F) arrays, one per snapshot.
        targets_list: List of (N, 1) int arrays with QC labels.
        metadata: Dict with datetimes, positions, identifiers, and climatology.
    """

    all_stations, all_consts = collect_dataset_info(obs_all)
    station2i = {s: i for i, s in enumerate(all_stations)}
    const2i = {c: i for i, c in enumerate(all_consts)}

    datetime_chunks: dict = {}
    feature_vars = list(obs_feats) + list(eph_feats)

    for day_key in sorted(obs_all):
        day = obs_all[day_key]
        for station, station_dict in day.items():
            if not station_dict:
                continue
            s_idx = station2i.get(station)
            if s_idx is None:
                continue

            for const, ds in station_dict.items():
                if ds is None or "sv" not in ds.coords or "time" not in ds.coords:
                    continue
                c_idx = const2i.get(const)
                if c_idx is None:
                    continue

                required_vars = feature_vars + [target_var]
                if any(v not in ds for v in required_vars):
                    continue
                if "ipp_lat" not in ds or "ipp_lon" not in ds:
                    continue

                time_vals = ds["time"].values
                sv_arr = np.asarray(ds["sv"].values)
                sv_vals = np.char.decode(sv_arr, "utf-8") if sv_arr.dtype.kind in ("S", "a") else sv_arr.astype(str)

                T, S = time_vals.size, sv_vals.size
                if T == 0 or S == 0:
                    continue

                time_vals_min = time_vals.astype('datetime64[m]')

                X = np.empty((T, S, len(feature_vars)), dtype=np.float32)
                for i, v in enumerate(feature_vars):
                    raw = ds[v].transpose("time", "sv").values
                    X[..., i] = normalizer(raw, v) if normalizer else raw.astype(np.float32)

                target_raw = ds[target_var].transpose("time", "sv").values
                target_int = np.empty_like(target_raw, dtype=np.int32)
                valid_mask = np.isfinite(target_raw)
                target_int[valid_mask] = target_raw[valid_mask].astype(np.int32)
                target_int[~valid_mask] = -999
                y = target_int

                lat = ds["ipp_lat"].transpose("time", "sv").values.astype(np.float32)
                lon = ds["ipp_lon"].transpose("time", "sv").values.astype(np.float32)

                valid = (
                    np.isfinite(X).all(axis=-1) &
                    np.isfinite(lat) &
                    np.isfinite(lon)
                )

                t_idx, sv_idx = np.where(valid)
                if t_idx.size == 0:
                    continue

                Xv = X[t_idx, sv_idx]
                Yv = y[t_idx, sv_idx]
                posv = np.column_stack((lat[t_idx, sv_idx], lon[t_idx, sv_idx]))
                svv = sv_vals[sv_idx]

                order = np.argsort(t_idx, kind='stable')
                t_sorted = t_idx[order]
                Xv, Yv, posv, svv = Xv[order], Yv[order], posv[order], svv[order]

                splits = np.flatnonzero(np.diff(t_sorted)) + 1
                Xs = np.split(Xv, splits)
                Ys = np.split(Yv, splits)
                Ps = np.split(posv, splits)
                SVs = np.split(svv, splits)
                time_indices = np.split(t_sorted, splits)

                for Xi, Yi, Pi, SVi, ti in zip(Xs, Ys, Ps, SVs, time_indices):
                    dt = time_vals_min[ti[0]]
                    if dt not in datetime_chunks:
                        datetime_chunks[dt] = []
                    datetime_chunks[dt].append((Xi, Yi, Pi, s_idx, c_idx, SVi))

    features_list = []
    targets_list = []
    metadata = {
        'datetimes': [],
        'num_nodes': [],
        'positions': [],
        'identifiers': [],
        'dropped_snapshots': 0,
        'stations': all_stations,
        'constellations': all_consts,
    }

    for dt in sorted(datetime_chunks.keys()):
        chunks = datetime_chunks[dt]
        if not chunks:
            metadata['dropped_snapshots'] += 1
            continue

        node_features = np.concatenate([ch[0] for ch in chunks], axis=0)
        node_targets = np.concatenate([ch[1] for ch in chunks], axis=0)
        positions = np.concatenate([ch[2] for ch in chunks], axis=0)

        N = node_features.shape[0]
        if N < min_nodes:
            metadata['dropped_snapshots'] += 1
            continue

        identifiers = np.empty((N, 3), dtype=object)
        offset = 0
        for _, _, _, s_idx, c_idx, svv in chunks:
            m = svv.size
            identifiers[offset:offset+m, 0] = all_stations[s_idx]
            identifiers[offset:offset+m, 1] = all_consts[c_idx]
            identifiers[offset:offset+m, 2] = svv
            offset += m

        features_list.append(node_features)
        targets_list.append(node_targets[:, None])
        metadata['datetimes'].append(dt)
        metadata['num_nodes'].append(N)
        metadata['positions'].append(positions)
        metadata['identifiers'].append(identifiers)

    obs_feats_set = set(obs_feats)
    eph_feats_set = set(eph_feats)
    num_obs = len([f for f in feature_vars if f in obs_feats_set])
    num_eph = len([f for f in feature_vars if f in eph_feats_set])
    metadata['feature_vars'] = feature_vars
    metadata['num_obs_features'] = num_obs
    metadata['num_eph_features'] = num_eph
    metadata['obs_feature_names'] = [f for f in feature_vars if f in obs_feats_set]
    metadata['eph_feature_names'] = [f for f in feature_vars if f in eph_feats_set]

    # Climatological base rate
    all_targets = np.concatenate(targets_list).flatten()
    trainable_mask = (all_targets == 0) | (all_targets == 1)
    trainable_total = trainable_mask.sum()
    metadata['climatology'] = {
        'event_rate': float((all_targets == 1).sum() / trainable_total) if trainable_total > 0 else 0.0,
        'counts': {int(v): int((all_targets == v).sum()) for v in np.unique(all_targets)},
        'total': int(len(all_targets)),
        'trainable': int(trainable_total),
    }

    if verbose and metadata['datetimes']:
        TARGET_LABELS = {1: "Confirmed", 0: "Quiet", -1: "Unverified", -2: "Invalid"}

        start_dt = str(metadata['datetimes'][0]).split('T')[0]
        end_dt = str(metadata['datetimes'][-1]).split('T')[0]

        print(f"\OBSERVATION SUMMARY")
        print(f"  Stations: {list(metadata['stations'])}  |  Constellations: {list(metadata['constellations'])}")
        print(f"  Date range: {start_dt} to {end_dt}  ({len(features_list):,} snapshots)")
        print(f"  Dimensions: node={num_obs + num_eph} (obs={num_obs}, eph={num_eph})")

        print(f"\nCLIMATOLOGICAL BASE RATES")
        for val in sorted(TARGET_LABELS.keys(), reverse=True):
            count = metadata['climatology']['counts'].get(val, 0)
            pct = 100 * count / metadata['climatology']['total']
            print(f"  {val:>3} ({TARGET_LABELS[val]}):{count:>14,}  ({pct:.2f}%)")

    return features_list, targets_list, metadata