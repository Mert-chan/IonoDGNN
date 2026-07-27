"""
----------------------------------------------------
@file: dataprep.py
@author: Mert-chan
@date: 2026-05-09 (Updated)
@brief: Data preparation pipeline for IonoDGNN ionospheric classification.
@note: "target" here refers to the prediction window (t+1 to t+24), the paper's
       prediction module: target_length/target_var describe the label window and
       label variable of that window.
----------------------------------------------------
"""

from __future__ import annotations
from datetime import datetime
import hashlib
import json
import pickle
from pathlib import Path
from typing import Literal, Iterable
import numpy as np
import pandas as pd

from .graph.nodes import FeatureNormalizer, extract_node_snapshots
from .graph.edges import build_edges_for_snapshots
from .graph.edges_core import ALL_EDGE_FEATURES
from .weights import build_masks_weights
from .dataloaders import TemporalGraphData, build_dataloaders


def _dataset_cache_key(dataset_path: Path, params: dict) -> str:
    """Hash the dataset file identity plus every param that affects the node/edge build."""
    stat = dataset_path.stat()
    payload = {
        'file': dataset_path.name,
        'size': stat.st_size,
        'mtime': int(stat.st_mtime),
        **params,
    }
    blob = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def prepare_pydg_dataset(
    dataset_path: str | Path,
    obs_feats: Iterable[str],
    eph_feats: Iterable[str],
    target_var: str = 'event_flag',
    edge_feats: list[str] = None,
    graph_mode: Literal["geodetic", "magnetic"] = "geodetic",
    k_neighbors: int = 4,
    event_weight: float = 1.0,
    verify_labels: bool = False,
    min_nodes: int = 5,
    use_cache: bool = True,
    cache_dir: str | Path | None = None,
    verbose: bool = True,
) -> tuple[TemporalGraphData, dict]:

    dataset_path = Path(dataset_path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    if edge_feats is None:
        edge_feats = ALL_EDGE_FEATURES

    # The node-snapshot extraction and edge construction below are the expensive
    # part of the pipeline and depend only on the params hashed here. Cache the
    # result so repeated experiments skip the rebuild. The cheap, per-experiment
    # windowing is done separately in prepare_dataloaders.
    cache_path = None
    if use_cache:
        cache_dir = Path(cache_dir) if cache_dir is not None else dataset_path.parent / "pydg_cache"
        key = _dataset_cache_key(dataset_path, {
            'obs_feats': list(obs_feats),
            'eph_feats': list(eph_feats),
            'target_var': target_var,
            'edge_feats': list(edge_feats),
            'graph_mode': graph_mode,
            'k_neighbors': k_neighbors,
            'event_weight': event_weight,
            'verify_labels': verify_labels,
            'min_nodes': min_nodes,
        })
        cache_path = cache_dir / f"pydg_{key}.pkl"
        if cache_path.exists():
            if verbose:
                print(f"Loading cached dataset: {cache_path.name}")
            with open(cache_path, 'rb') as f:
                cached = pickle.load(f)
            metadata = cached['metadata']
            dataset = TemporalGraphData(
                edge_indices=cached['edge_indices'],
                edge_weights=cached['edge_weights'],
                features=cached['features'],
                targets=cached['targets'],
                identifiers=metadata['identifiers'],
            )
            return dataset, metadata

    if verbose:
        print(f"Loading {dataset_path.name}...")

    with open(dataset_path, 'rb') as f:
        ds = pickle.load(f)

    obs_all = ds['Obsdata']
    norm_params = ds['Normparams']
    df_segments = ds.get('ROTIsegments')
    datesplit = ds.get('Datesplit')

    normalizer = FeatureNormalizer(norm_params)

    features_list, targets_list, node_metadata = extract_node_snapshots(
        obs_all=obs_all,
        obs_feats=obs_feats,
        eph_feats=eph_feats,
        target_var=target_var,
        normalizer=normalizer,
        min_nodes=min_nodes,
        verbose=verbose,
    )

    edge_indices_list, edge_weights_list = build_edges_for_snapshots(
        positions_list=node_metadata['positions'],
        identifiers_list=node_metadata['identifiers'],
        datetimes=node_metadata['datetimes'],
        mode=graph_mode,
        k=k_neighbors,
        edge_features=edge_feats,
        normalize=True,
        n_jobs=8,
    )

    weights_list, event_mask_list = build_masks_weights(
        metadata=node_metadata,
        targets_list=targets_list,
        df_segments=df_segments,
        event_weight=event_weight,
        verify_labels=verify_labels,
        verbose=verbose,
    )

    dataset = TemporalGraphData(
        edge_indices=edge_indices_list,
        edge_weights=edge_weights_list,
        features=features_list,
        targets=targets_list,
    )

    num_obs = node_metadata['num_obs_features']
    num_eph = node_metadata['num_eph_features']
    num_total = num_obs + num_eph
    edge_dim = edge_weights_list[0].shape[1] if len(edge_weights_list) > 0 and edge_weights_list[0].size > 0 else 1

    metadata = {
        'dims': (num_total, edge_dim, num_eph),
        'eph_start_idx': num_obs,
        'num_obs_features': num_obs,
        'num_eph_features': num_eph,
        'num_total_features': num_total,
        'graph_mode': graph_mode,
        'k_neighbors': k_neighbors,
        'climatology': node_metadata['climatology'],
        'datesplit': datesplit,
        'datetimes': node_metadata['datetimes'],
        'weights_list': weights_list,
        'event_mask_list': event_mask_list,
        'identifiers': node_metadata['identifiers'],
        'normalizer': normalizer,
    }

    if verbose:
        total_nodes = sum(node_metadata['num_nodes'])
        total_edges = sum(ei.shape[1] for ei in edge_indices_list)
        print(f"  Nodes: {total_nodes:,}  |  Edges: {total_edges:,}")
        print(f"  Graph: {graph_mode}, k={k_neighbors}, edge_dim={edge_dim}")

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        # Cache the numpy primitives, not the TemporalGraphData object. Pickling
        # the per-snapshot Data objects is dominated by per-object overhead and is
        # ~10x slower to reload; numpy arrays pickle as contiguous buffers. The
        # Data objects are rebuilt from these lists on load.
        with open(cache_path, 'wb') as f:
            pickle.dump({
                'features': features_list,
                'targets': targets_list,
                'edge_indices': edge_indices_list,
                'edge_weights': edge_weights_list,
                'metadata': metadata,
            }, f, protocol=pickle.HIGHEST_PROTOCOL)
        if verbose:
            print(f"  Cached dataset -> {cache_path.name}")

    return dataset, metadata


def prepare_dataloaders(
    dataset: TemporalGraphData,
    metadata: dict,
    mode: Literal['single', 'multi'] = 'multi',
    history_length: int = 12,
    target_length: int = 12,
    horizon: int = 1,
    batch_size: int = 32,
    stride: int = 1,
    num_workers: int = 4,
    verbose: bool = True
) -> dict:
    return build_dataloaders(
        dataset=dataset,
        weights_list=metadata['weights_list'],
        event_mask_list=metadata['event_mask_list'],
        identifiers_list=metadata['identifiers'],
        datetimes=metadata['datetimes'],
        datesplit=metadata.get('datesplit'),
        eph_start_idx=metadata['eph_start_idx'],
        mode=mode,
        history_length=history_length,
        target_length=target_length,
        horizon=horizon,
        batch_size=batch_size,
        stride=stride,
        num_workers=num_workers,
        verbose=True
    )


def prepare_pydg_pipeline(
    dataset_path: str | Path,
    obs_feats: Iterable[str] = None,
    eph_feats: Iterable[str] = None,
    target_var: str = 'event_flag',
    edge_feats: list[str] = None,
    graph_mode: Literal["geodetic", "magnetic"] = "geodetic",
    k_neighbors: int = 4,
    event_weight: float = 1.0,
    verify_labels: bool = False,
    min_nodes: int = 5,
    mode: Literal['single', 'multi'] = 'multi',
    history_length: int = 12,
    target_length: int = 12,
    horizon: int = 1,
    batch_size: int = 32,
    num_workers: int = 4,
    use_cache: bool = True,
    cache_dir: str | Path | None = None,
    verbose: bool = True,
) -> dict:

    obs_feats = list(obs_feats or [])
    eph_feats = list(eph_feats or [])

    if not obs_feats and not eph_feats:
        raise ValueError("Must provide at least one feature (obs or eph)")

    if edge_feats is None:
        edge_feats = ALL_EDGE_FEATURES

    if verbose:
        print(f"\nFeature config:")
        print(f"  Obs ({len(obs_feats)}): {obs_feats}")
        print(f"  Eph ({len(eph_feats)}): {eph_feats}")
        print(f"  Edge ({len(edge_feats)}): {edge_feats}")

    dataset, metadata = prepare_pydg_dataset(
        dataset_path=dataset_path,
        obs_feats=obs_feats,
        eph_feats=eph_feats,
        target_var=target_var,
        graph_mode=graph_mode,
        k_neighbors=k_neighbors,
        edge_feats=edge_feats,
        event_weight=event_weight,
        verify_labels=verify_labels,
        min_nodes=min_nodes,
        use_cache=use_cache,
        cache_dir=cache_dir,
        verbose=verbose,
    )

    loaders = prepare_dataloaders(
        dataset=dataset,
        metadata=metadata,
        mode=mode,
        history_length=history_length,
        target_length=target_length,
        horizon=horizon,
        batch_size=batch_size,
        num_workers=num_workers,
        verbose=verbose
    )

    return {'dataset': dataset, 'loaders': loaders, 'metadata': metadata}