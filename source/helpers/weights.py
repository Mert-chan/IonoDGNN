"""
----------------------------------------------------
@file: weights.py
@author: Mert-chan
@date: 2026-05-09 (Updated)
@brief: Sample weighting and event masking for IonoDGNN training.
@note: "target" here refers to the prediction window (t+1 to t+24), the paper's
       prediction module: target_labels are the labels over that window.
       This script is a depricated version where original also tested weighting for rare events. Results were not good, so the weighting was dropped. The function is now used primarily to mask ambiguous labels (Unverified, Invalid) out of the loss via zero weights.
----------------------------------------------------
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import torch

EVENT = 1.0

def build_masks_weights(
    metadata: dict,
    targets_list: list[np.ndarray],
    df_segments: pd.DataFrame | None = None,
    event_weight: float = EVENT,
    step_min: int = 5,
    verify_labels: bool = False,
    verbose: bool = True,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Build per-node weights and event masks for training.

    Originally designed to upweight rare confirmed events (event_weight > 1).
    Upweighting was dropped because it hurts probability calibration — the model
    becomes overconfident. The weight multiplier is kept at 1.0 and this function
    is now used primarily to mask ambiguous labels (Unverified, Invalid) out of
    the loss via zero weights.

    Target value handling:
        1  (Confirmed)  -> weight = event_weight, mask = True
        0  (Quiet)      -> weight = 1.0,          mask = True
       -1  (Unverified) -> weight = 0.0,          mask = False
       -2  (Invalid)    -> weight = 0.0,          mask = False
     -999  (NaN target) -> weight = 0.0,          mask = False
    """
    datetimes = metadata['datetimes']
    identifiers_list = metadata['identifiers']

    # Build verification lookup if requested
    qc_lookup = None
    if verify_labels:
        if df_segments is None:
            raise ValueError("df_segments required when verify_labels=True")

        t0_dt = pd.to_datetime(datetimes[0])
        df = df_segments.copy()
        df['start_step'] = ((pd.to_datetime(df['start_time_utc']) - t0_dt).dt.total_seconds() / (step_min * 60)).astype(int)
        df['end_step'] = ((pd.to_datetime(df['end_time_utc']) - t0_dt).dt.total_seconds() / (step_min * 60)).astype(int)

        qc_lookup = {}
        for _, seg in df.iterrows():
            key = (str(seg['station']), str(seg['constellation']), str(seg['sv']))
            for step in range(seg['start_step'], seg['end_step'] + 1):
                qc_lookup[(*key, step)] = seg['qc_flag']

    weights_list = []
    event_mask_list = []

    counts = {1: 0, 0: 0, -1: 0, -2: 0, -999: 0}
    event_verified = event_missing = event_wrong_qc = 0
    quiet_verified = quiet_mislabeled = 0

    t0_dt = pd.to_datetime(datetimes[0]) if verify_labels else None

    for t_idx, (identifiers, targets) in enumerate(zip(identifiers_list, targets_list)):
        N_t = identifiers.shape[0]
        targets_flat = targets.flatten()

        # Vectorized: trainable nodes are 0 or 1
        trainable = (targets_flat == 0) | (targets_flat == 1)
        is_event = targets_flat == 1

        weights = np.where(is_event, event_weight, np.where(trainable, 1.0, 0.0)).astype(np.float32)
        mask = trainable

        # Count targets
        for val in counts:
            counts[val] += (targets_flat == val).sum()

        # Verification (per-node loop, only when enabled)
        if verify_labels:
            timestep = int((pd.to_datetime(datetimes[t_idx]) - t0_dt).total_seconds() / (step_min * 60))
            for n in range(N_t):
                if not trainable[n]:
                    continue
                key = (str(identifiers[n, 0]), str(identifiers[n, 1]), str(identifiers[n, 2]), timestep)
                qc_flag = qc_lookup.get(key)

                if is_event[n]:
                    if qc_flag is None:
                        event_missing += 1
                    elif qc_flag == 'confirmed':
                        event_verified += 1
                    else:
                        event_wrong_qc += 1
                else:
                    if qc_flag == 'confirmed':
                        quiet_mislabeled += 1
                    else:
                        quiet_verified += 1

        weights_list.append(weights)
        event_mask_list.append(mask)

        if verify_labels:
            print(f"\n{'='*60}")
            print("Label verification against df_segments:")
            print(f"{'='*60}")
            print(f"  Event nodes (target==1):")
            print(f"    Verified (confirmed): {event_verified:,}")
            print(f"    Missing: {event_missing:,}")
            print(f"    Wrong qc_flag: {event_wrong_qc:,}")
            print(f"  Quiet nodes (target==0):")
            print(f"    Verified: {quiet_verified:,}")
            print(f"    Mislabeled: {quiet_mislabeled:,}")

    return weights_list, event_mask_list


def build_loss_weights_tensor(
    weights_list: list[np.ndarray],
    target_indices: list[list[int]],
    device: torch.device = torch.device('cpu')
) -> torch.Tensor:
    """Build [B, H, N_max] weight tensor for batch loss computation."""
    B = len(target_indices)
    H = len(target_indices[0])

    N_max = max(
        weights_list[t_idx].shape[0]
        for sample_targets in target_indices
        for t_idx in sample_targets
    )

    out = np.zeros((B, H, N_max), dtype=np.float32)
    for b in range(B):
        for h, t_idx in enumerate(target_indices[b]):
            weights = weights_list[t_idx]
            out[b, h, :weights.shape[0]] = weights

    return torch.from_numpy(out).to(device=device)