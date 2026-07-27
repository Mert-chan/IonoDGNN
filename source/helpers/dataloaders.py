"""
----------------------------------------------------
@file: dataloaders.py
@author: Mert-chan
@date: 2026-05-09 (Updated)
@brief: IonoDGNN dataloader for temporal graph classification with parallel workers.
@note: "target" here refers to the prediction window (t+1 to t+24), the paper's
       prediction module: target_snapshots/target_length/target_indices describe
       the future graphs, while targets/target_labels are the labels over that window.
----------------------------------------------------
"""

from __future__ import annotations
from typing import Literal
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from torch_geometric.data import Data


class TemporalGraphData:
    def __init__(self, edge_indices, edge_weights, features, targets, identifiers=None):
        self.snapshots = []
        for i in range(len(edge_indices)):
            edge_index = torch.tensor(edge_indices[i], dtype=torch.long)
            x = torch.tensor(features[i], dtype=torch.float)
            y = torch.tensor(targets[i], dtype=torch.long)
            edge_attr = torch.tensor(edge_weights[i], dtype=torch.float) if edge_weights and edge_weights[i] is not None else None

            data = Data(edge_index=edge_index, x=x, y=y, edge_attr=edge_attr)
            if identifiers is not None:
                data.node_ids = identifiers[i]

            self.snapshots.append(data)

    def __iter__(self):
        return iter(self.snapshots)

    def __len__(self):
        return len(self.snapshots)


class TemporalGraphDataset(Dataset):
    def __init__(self, dataset, metadata, mode='multi', history_length=1,
                 target_length=1, horizon=1, stride=1):
        self.dataset = dataset
        self.metadata = metadata
        self.mode = mode
        self.history_length = history_length
        self.target_length = target_length
        self.horizon = horizon
        self.stride = stride

        self.snapshots = dataset.snapshots
        self.num_snapshots = len(self.snapshots)
        self.samples = self._compute_samples()

    def _compute_samples(self):
        samples = []
        if self.mode == 'single':
            max_start = self.num_snapshots - self.horizon - self.target_length
            for t in range(0, max_start + 1, self.stride):
                samples.append(t)
        else:
            required = self.history_length + self.horizon + self.target_length - 1
            max_start = self.num_snapshots - required
            for t in range(0, max_start + 1, self.stride):
                samples.append(t)
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        t_start = self.samples[idx]

        if self.mode == 'single':
            hist_idx = [t_start]
            targ_idx = list(range(t_start + self.horizon, t_start + self.horizon + self.target_length))
        else:
            hist_idx = list(range(t_start, t_start + self.history_length))
            targ_start = t_start + self.history_length + self.horizon - 1
            targ_idx = list(range(targ_start, targ_start + self.target_length))

        return {
            'history_snapshots': [self.snapshots[i] for i in hist_idx],
            'target_snapshots': [self.snapshots[i] for i in targ_idx],
            'history_indices': hist_idx,
            'target_indices': targ_idx,
        }


def align_sample_nodes(
    history_snapshots: list,
    target_snapshots: list,
    history_indices: list[int],
    target_indices: list[int],
    identifiers_list: list = None,
    eph_start_idx: int | None = None,
) -> dict:
    """Align history and target snapshots to unified node space."""

    T_in = len(history_snapshots)
    T_out = len(target_snapshots)

    max_hist_idx = max(history_indices)
    min_targ_idx = min(target_indices) if target_indices else float('inf')
    if history_indices and target_indices:
        assert max_hist_idx < min_targ_idx, \
            f"Temporal violation: history uses t={max_hist_idx}, target starts at t={min_targ_idx}"

    def _get_ids(snap, idx):
        if hasattr(snap, "node_ids") and snap.node_ids is not None:
            return snap.node_ids
        if identifiers_list is None:
            raise ValueError("No node ids available")
        return identifiers_list[idx]

    all_node_keys = set()
    for h_idx, snap in zip(history_indices, history_snapshots):
        ids = _get_ids(snap, h_idx)
        for i in range(ids.shape[0]):
            all_node_keys.add((str(ids[i, 0]), str(ids[i, 1]), str(ids[i, 2])))

    for t_idx, snap in zip(target_indices, target_snapshots):
        ids = _get_ids(snap, t_idx)
        for i in range(ids.shape[0]):
            all_node_keys.add((str(ids[i, 0]), str(ids[i, 1]), str(ids[i, 2])))

    unified_node_keys = sorted(list(all_node_keys))
    N_union = len(unified_node_keys)
    node_key_to_unified_idx = {key: idx for idx, key in enumerate(unified_node_keys)}

    F = history_snapshots[0].x.detach().cpu().numpy().shape[1]
    hist_features = np.zeros((T_in, N_union, F), dtype=np.float32)
    hist_mask = np.zeros((T_in, N_union), dtype=bool)
    hist_node_keys = set()
    hist_edges = []
    hist_edge_attrs = []

    for t, (h_idx, snap) in enumerate(zip(history_indices, history_snapshots)):
        ids = _get_ids(snap, h_idx)
        feats = snap.x.detach().cpu().numpy()
        N_t = ids.shape[0]

        if feats.shape[0] != N_t:
            raise ValueError(f"ids/x mismatch at history t={t}")

        snap_to_unified = np.zeros(N_t, dtype=np.int64)
        for n in range(N_t):
            key = (str(ids[n, 0]), str(ids[n, 1]), str(ids[n, 2]))
            snap_to_unified[n] = node_key_to_unified_idx[key]
            hist_node_keys.add(key)

        hist_features[t, snap_to_unified] = feats
        hist_mask[t, snap_to_unified] = True

        edge_index = snap.edge_index.detach().cpu().numpy()
        edge_attr = snap.edge_attr.detach().cpu().numpy() if snap.edge_attr is not None else None

        if edge_index.shape[1] > 0:
            if int(edge_index.max()) >= N_t:
                raise ValueError(f"edge_index out of bounds at history t={t}")
            src_unified = snap_to_unified[edge_index[0]]
            dst_unified = snap_to_unified[edge_index[1]]
            hist_edges.append(np.stack([src_unified, dst_unified], axis=0).astype(np.int64))
            hist_edge_attrs.append(edge_attr)
        else:
            hist_edges.append(np.empty((2, 0), dtype=np.int64))
            hist_edge_attrs.append(None)

    targ_labels = np.full((T_out, N_union), -1, dtype=np.int64)
    targ_mask = np.zeros((T_out, N_union), dtype=bool)

    targ_eph_features = None
    if eph_start_idx is not None:
        F_eph = target_snapshots[0].x.shape[1] - eph_start_idx
        targ_eph_features = np.zeros((T_out, N_union, F_eph), dtype=np.float32)

    pred_edges = []
    pred_edge_attrs = []

    for h, (t_idx, snap) in enumerate(zip(target_indices, target_snapshots)):
        ids = _get_ids(snap, t_idx)
        labels = snap.y.detach().cpu().numpy().reshape(-1)
        edge_index = snap.edge_index.detach().cpu().numpy()
        edge_attr = snap.edge_attr.detach().cpu().numpy() if snap.edge_attr is not None else None
        N_t = ids.shape[0]

        if labels.shape[0] != N_t:
            raise ValueError(f"ids/y mismatch at target h={h}")

        snap_to_unified = np.zeros(N_t, dtype=np.int64)
        for n in range(N_t):
            key = (str(ids[n, 0]), str(ids[n, 1]), str(ids[n, 2]))
            u = node_key_to_unified_idx[key]
            snap_to_unified[n] = u
            targ_labels[h, u] = int(labels[n])
            targ_mask[h, u] = True

        if eph_start_idx is not None:
            feats_eph = snap.x.detach().cpu().numpy()[:, eph_start_idx:]
            targ_eph_features[h, snap_to_unified] = feats_eph

        if edge_index.shape[1] > 0:
            src_unified = snap_to_unified[edge_index[0]]
            dst_unified = snap_to_unified[edge_index[1]]
            pred_edges.append(np.stack([src_unified, dst_unified], axis=0).astype(np.int64))
            pred_edge_attrs.append(edge_attr)
        else:
            pred_edges.append(np.empty((2, 0), dtype=np.int64))
            pred_edge_attrs.append(None)

    return {
        'V_hist': hist_features,
        'M_hist': hist_mask,
        'hist_edges': hist_edges,
        'hist_edge_attrs': hist_edge_attrs,
        'target_labels': targ_labels,
        'M_pred': targ_mask,
        'V_pred': targ_eph_features,
        'pred_edges': pred_edges,
        'pred_edge_attrs': pred_edge_attrs,
        'N_union': N_union,
        'hist_node_keys': hist_node_keys,
        'node_key_to_unified_idx': node_key_to_unified_idx,
    }


def build_sample_masks(
    aligned_sample: dict,
    target_indices: list[int],
    weights_list: list[np.ndarray],
    event_mask_list: list[np.ndarray],
    identifiers_list: list[np.ndarray],
) -> dict:

    T_out = len(target_indices)
    N_union = aligned_sample['N_union']
    hist_node_keys = aligned_sample['hist_node_keys']
    node_key_to_unified_idx = aligned_sample['node_key_to_unified_idx']

    loss_weights = np.zeros((T_out, N_union), dtype=np.float32)
    M_valid = np.zeros((T_out, N_union), dtype=bool)
    M_nohist = np.zeros((T_out, N_union), dtype=bool)

    is_nohist_node = np.zeros(N_union, dtype=bool)
    for key, uidx in node_key_to_unified_idx.items():
        if key not in hist_node_keys:
            is_nohist_node[uidx] = True

    for h, tgt_idx in enumerate(target_indices):
        snapshot_ids = identifiers_list[tgt_idx]
        snapshot_weights = weights_list[tgt_idx]
        snapshot_events = event_mask_list[tgt_idx]

        for n_local in range(snapshot_ids.shape[0]):
            key = (str(snapshot_ids[n_local, 0]), str(snapshot_ids[n_local, 1]), str(snapshot_ids[n_local, 2]))
            uidx = node_key_to_unified_idx.get(key)
            if uidx is None:
                continue

            loss_weights[h, uidx] = snapshot_weights[n_local]
            M_valid[h, uidx] = snapshot_events[n_local]

            if is_nohist_node[uidx]:
                M_nohist[h, uidx] = True

    return {
        'loss_weights': loss_weights,
        'M_valid': M_valid,
        'M_nohist': M_nohist,
    }


def create_collate_fn(weights_list, event_mask_list, identifiers_list, eph_start_idx=None):

    def collate_fn(batch):
        aligned_samples = []
        masks_samples = []

        for sample in batch:
            aligned = align_sample_nodes(
                history_snapshots=sample['history_snapshots'],
                target_snapshots=sample['target_snapshots'],
                history_indices=sample['history_indices'],
                target_indices=sample['target_indices'],
                eph_start_idx=eph_start_idx,
            )

            masks = build_sample_masks(
                aligned_sample=aligned,
                target_indices=sample['target_indices'],
                weights_list=weights_list,
                event_mask_list=event_mask_list,
                identifiers_list=identifiers_list,
            )

            aligned_samples.append(aligned)
            masks_samples.append(masks)

        B = len(aligned_samples)
        T_in = aligned_samples[0]['V_hist'].shape[0]
        T_out = aligned_samples[0]['target_labels'].shape[0]
        F = aligned_samples[0]['V_hist'].shape[2]
        N_max = max(s['N_union'] for s in aligned_samples)

        V_hist = torch.zeros(B, T_in, N_max, F)
        M_hist = torch.zeros(B, T_in, N_max, dtype=torch.bool)
        target_labels = torch.full((B, T_out, N_max), -1, dtype=torch.long)
        M_pred = torch.zeros(B, T_out, N_max, dtype=torch.bool)
        loss_weights = torch.zeros(B, T_out, N_max)
        M_valid = torch.zeros(B, T_out, N_max, dtype=torch.bool)
        M_nohist = torch.zeros(B, T_out, N_max, dtype=torch.bool)

        hist_edges_list = []
        hist_edge_attrs_list = []

        for b, (aligned, masks) in enumerate(zip(aligned_samples, masks_samples)):
            N = aligned['N_union']

            V_hist[b, :, :N] = torch.from_numpy(aligned['V_hist'])
            M_hist[b, :, :N] = torch.from_numpy(aligned['M_hist'])
            target_labels[b, :, :N] = torch.from_numpy(aligned['target_labels'])
            M_pred[b, :, :N] = torch.from_numpy(aligned['M_pred'])
            loss_weights[b, :, :N] = torch.from_numpy(masks['loss_weights'])
            M_valid[b, :, :N] = torch.from_numpy(masks['M_valid'])
            M_nohist[b, :, :N] = torch.from_numpy(masks['M_nohist'])

            offset = b * N_max
            hist_edges_list.append([torch.from_numpy(e).long() + offset for e in aligned['hist_edges']])
            hist_edge_attrs_list.append([torch.from_numpy(a).float() if a is not None else None for a in aligned['hist_edge_attrs']])

        E_hist = []
        for t in range(T_in):
            t_edges = [hist_edges_list[b][t] for b in range(B) if hist_edges_list[b][t].shape[1] > 0]
            if t_edges:
                ei = torch.cat(t_edges, dim=1)
                t_attrs = [hist_edge_attrs_list[b][t] for b in range(B)
                           if hist_edge_attrs_list[b][t] is not None and hist_edges_list[b][t].shape[1] > 0]
                ea = torch.cat(t_attrs, dim=0) if t_attrs else torch.empty(0, 0)
            else:
                ei = torch.empty(2, 0, dtype=torch.long)
                ea = torch.empty(0, 0)
            E_hist.append((ei, ea))

        V_pred = None
        if aligned_samples[0]['V_pred'] is not None:
            F_eph = aligned_samples[0]['V_pred'].shape[2]
            V_pred = torch.zeros(B, T_out, N_max, F_eph)
            for b, aligned in enumerate(aligned_samples):
                N = aligned['N_union']
                V_pred[b, :, :N] = torch.from_numpy(aligned['V_pred'])

        pred_edges_list = []
        pred_edge_attrs_list = []
        for b, aligned in enumerate(aligned_samples):
            offset = b * N_max
            pred_edges_list.append([torch.from_numpy(e).long() + offset for e in aligned['pred_edges']])
            pred_edge_attrs_list.append([torch.from_numpy(a).float() if a is not None else None for a in aligned['pred_edge_attrs']])

        E_pred = []
        for h in range(T_out):
            h_edges = [pred_edges_list[b][h] for b in range(B) if pred_edges_list[b][h].shape[1] > 0]
            if h_edges:
                ei = torch.cat(h_edges, dim=1)
                h_attrs = [pred_edge_attrs_list[b][h] for b in range(B)
                           if pred_edge_attrs_list[b][h] is not None and pred_edges_list[b][h].shape[1] > 0]
                ea = torch.cat(h_attrs, dim=0) if h_attrs else torch.empty(0, 0)
            else:
                ei = torch.empty(2, 0, dtype=torch.long)
                ea = torch.empty(0, 0)
            E_pred.append((ei, ea))

        return {
            'V_hist': V_hist,
            'M_hist': M_hist,
            'E_hist': E_hist,
            'V_pred': V_pred,
            'E_pred': E_pred,
            'target_labels': target_labels,
            'M_pred': M_pred,
            'loss_weights': loss_weights,
            'M_valid': M_valid,
            'M_nohist': M_nohist,
            'batch_size': B,
        }

    return collate_fn



def build_dataloaders(
    dataset: TemporalGraphData,
    weights_list: list[np.ndarray],
    event_mask_list: list[np.ndarray],
    identifiers_list: list[np.ndarray],
    datetimes: list[np.datetime64],
    datesplit: pd.DataFrame | None = None,
    eph_start_idx: int | None = None,
    mode: Literal['single', 'multi'] = 'multi',
    history_length: int = 12,
    target_length: int = 12,
    horizon: int = 1,
    batch_size: int = 32,
    stride: int = 1,
    num_workers: int = 4,
    verbose: bool = True
) -> dict[str, DataLoader]:

    all_snapshots = dataset.snapshots

    if datesplit is not None:
        datetime_to_idx = {dt: i for i, dt in enumerate(datetimes)}

        split_indices = {}
        for split_name in ['train', 'val', 'test']:
            split_df = datesplit[datesplit['split'] == split_name]

            if 'datetime_utc' in split_df.columns:
                anchors = split_df['datetime_utc'].values
            elif 'time' in split_df.columns:
                anchors = split_df['time'].values
            else:
                split_indices[split_name] = []
                continue

            indices = []
            for anchor in anchors:
                anchor_dt = np.datetime64(anchor, 'm')
                if anchor_dt in datetime_to_idx:
                    indices.append(datetime_to_idx[anchor_dt])

            split_indices[split_name] = sorted(indices)

        train_indices = split_indices['train']
        val_indices = split_indices['val']
        test_indices = split_indices['test']
    else:
        n = len(all_snapshots)
        train_indices = list(range(int(0.7 * n)))
        val_indices = list(range(int(0.7 * n), int(0.85 * n)))
        test_indices = list(range(int(0.85 * n), n))

    # Collect per-split stats
    split_stats = {}
    grand_total = 0
    for name, indices in [('train', train_indices), ('val', val_indices), ('test', test_indices)]:
        counts = {}
        total = 0
        for i in indices:
            y = all_snapshots[i].y.numpy().flatten()
            for val in np.unique(y):
                counts[int(val)] = counts.get(int(val), 0) + int((y == val).sum())
            total += len(y)
        grand_total += total

        trainable = counts.get(0, 0) + counts.get(1, 0)
        event_rate = counts.get(1, 0) / trainable if trainable > 0 else 0
        masked = total - trainable

        split_stats[name] = {
            'snapshots': len(indices),
            'nodes': total,
            'counts': counts,
            'event_rate': event_rate,
        }

    if verbose := True:
        print(f"\nSPLIT DISTRIBUTION")
        print(f"{'='*90}")
        print(f"  {'':>10} {'Snaps':>8} {'Nodes':>10} {'Event(1)':>12} {'Quiet(0)':>12} {'Unver(-1)':>12} {'Inval(-2)':>12}")
        print(f"  {'-'*82}")
        for name in ['train', 'val', 'test']:
            s = split_stats[name]
            c, n = s['counts'], s['nodes']
            e, q, u, iv = c.get(1,0), c.get(0,0), c.get(-1,0), c.get(-2,0)
            print(f"  {name:>10} {s['snapshots']:>8,} {n:>10,}"
                f" {e:>7,}({100*e/n:4.1f}%)"
                f" {q:>7,}({100*q/n:4.1f}%)"
                f" {u:>7,}({100*u/n:4.1f}%)"
                f" {iv:>7,}({100*iv/n:4.1f}%)")
        print("  Note: statistics above reflect after datasplit; all observation stats given on top as BASE RATES.")
    def create_subset(indices):
        if len(indices) == 0:
            return None, None

        subset_snaps = [all_snapshots[i] for i in indices]
        edge_indices = [s.edge_index.numpy() for s in subset_snaps]
        edge_weights = [s.edge_attr.numpy() if s.edge_attr is not None else None for s in subset_snaps]
        features = [s.x.numpy() for s in subset_snaps]
        targets = [s.y.numpy() for s in subset_snaps]
        subset_identifiers = [identifiers_list[i] for i in indices]

        subset_dataset = TemporalGraphData(edge_indices, edge_weights, features, targets, subset_identifiers)

        subset_metadata = {
            'weights_list': [weights_list[i] for i in indices],
            'event_mask_list': [event_mask_list[i] for i in indices],
            'identifiers': subset_identifiers,
        }

        return TemporalGraphDataset(
            subset_dataset, subset_metadata, mode, history_length, target_length, horizon, stride
        ), subset_metadata

    train_ds, train_meta = create_subset(train_indices)
    val_ds, val_meta = create_subset(val_indices)
    test_ds, test_meta = create_subset(test_indices)

    def make_loader(ds, meta, shuffle):
        return DataLoader(
            ds, batch_size=batch_size, shuffle=shuffle,
            collate_fn=create_collate_fn(meta['weights_list'], meta['event_mask_list'], meta['identifiers'], eph_start_idx),
            num_workers=num_workers, persistent_workers=num_workers > 0, pin_memory=True,
        )

    return {
        'train': make_loader(train_ds, train_meta, shuffle=True),
        'val': make_loader(val_ds, val_meta, shuffle=False),
        'test': make_loader(test_ds, test_meta, shuffle=False),
    }