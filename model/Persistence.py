"""
Persistence baseline model for IonoDGNN classification.
Uses the last history timestep's target as prediction for all future steps.
"""
from __future__ import annotations
from typing import Tuple

import torch
import torch.nn as nn
import numpy as np

class Persistence(nn.Module):
    """
    Persistence baseline: predict P(event) = last observed label for each node.
    
    Nodes present in history get their last observed label as P(event).
    Nodes not in history get climatology_rate as fallback.
    
    No learnable parameters. Outputs are deterministic given input.
    """

    def __init__(
        self,
        dims: Tuple[int, int, int],
        output: Tuple[int, int] = (24, 2),
        climatology_rate: float = 0.0,
        **kwargs,
    ):
        super().__init__()
        self.output_length, self.numclass = output
        self.climatology_rate = climatology_rate
        self._dummy = nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(
        self,
        V_hist: torch.Tensor,  # [B, T_in, N_max, F]
        E_hist,                # ignored
        M_hist: torch.Tensor,  # [B, T_in, N_max]
        V_eph,                 # ignored
        E_pred,                # ignored
        M_pred: torch.Tensor,  # [B, T_out, N_max]
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        B, T_in, N, F = V_hist.shape
        T_out = M_pred.size(1)
        device = V_hist.device

        # Use stored labels if available (set by persist_from_labels)
        if hasattr(self, '_last_labels'):
            last_probs = self._last_labels  # [B, N]
        else:
            # Fallback: climatology for all nodes
            last_probs = torch.full((B, N), self.climatology_rate, device=device)

        # Expand to all target timesteps
        # P(event) = last observed label, P(quiet) = 1 - P(event)
        p_event = last_probs.unsqueeze(1).expand(B, T_out, N)

        probs = torch.stack([1 - p_event, p_event], dim=-1)  # [B, T_out, N, 2]

        # Logits: convert probs to log-odds (clamped for numerical stability)
        p_clamped = p_event.clamp(1e-6, 1 - 1e-6)
        logit_event = torch.log(p_clamped / (1 - p_clamped))
        logits = torch.stack([-logit_event, logit_event], dim=-1)

        return logits, probs

    def persist_from_batch(self, batch, device):
        """
        Extract last-timestep labels from batch and store for forward().
        Call this before forward() in the eval loop.
        """
        targets = batch["target_labels"].to(device)  # we actually want history labels
        M_hist = batch["M_hist"].to(device)
        pass


class PersistenceEvaluator:
    """
    Evaluates persistence baseline directly from the dataset,
    bypassing the model forward() entirely.
    
    For each sample:
    - Find the last history snapshot's labels per node
    - Use that label as P(event) for all target timesteps
    - Only score nodes present in both history and target (trainable labels only)
    """

    def __init__(self, climatology_rate: float = 0.0, threshold: float = 0.5):
        self.climatology_rate = climatology_rate
        self.threshold = threshold

    def evaluate(self, loader, step_minutes: int = 5) -> dict:
        from IonoDGNN.helpers.testing import _compute_metrics, _contingency_metrics

        dataset = loader.dataset
        all_probs = []
        all_targets = []
        all_weights = []
        lead_data: dict[int, dict[str, list]] = {}
        unverified_probs = []
        invalid_probs = []

        for sample_idx in range(len(dataset)):
            sample = dataset[sample_idx]
            hist_snaps = sample["history_snapshots"]
            targ_snaps = sample["target_snapshots"]

            last_snap = hist_snaps[-1]
            last_y = last_snap.y.numpy().reshape(-1)
            last_ids = getattr(last_snap, "node_ids", None)
            if last_ids is None:
                continue
            last_ids = last_ids

            lookup = {}
            for n in range(last_ids.shape[0]):
                key = (str(last_ids[n, 0]), str(last_ids[n, 1]), str(last_ids[n, 2]))
                label = int(last_y[n])
                # Persistence prediction: 1.0 if event, 0.0 if quiet
                if label == 1:
                    lookup[key] = 1.0
                elif label == 0:
                    lookup[key] = 0.0
                else:
                    lookup[key] = self.climatology_rate

            # Score each target snapshot
            for h, tgt_snap in enumerate(targ_snaps):
                tgt_ids = getattr(tgt_snap, "node_ids", None)
                if tgt_ids is None:
                    continue
                tgt_y = tgt_snap.y.numpy().reshape(-1)

                for n in range(tgt_ids.shape[0]):
                    key = (str(tgt_ids[n, 0]), str(tgt_ids[n, 1]), str(tgt_ids[n, 2]))
                    target_label = int(tgt_y[n])

                    if key not in lookup:
                        pred = self.climatology_rate
                    else:
                        pred = lookup[key]

                    # Trainable targets
                    if target_label in (0, 1):
                        all_probs.append(pred)
                        all_targets.append(target_label)
                        all_weights.append(1.0)
                        if h not in lead_data:
                            lead_data[h] = {"p": [], "t": [], "w": []}
                        lead_data[h]["p"].append(pred)
                        lead_data[h]["t"].append(target_label)
                        lead_data[h]["w"].append(1.0)
                    elif target_label == -1:
                        unverified_probs.append(pred)
                    elif target_label == -2:
                        invalid_probs.append(pred)

        p = np.array(all_probs, dtype=np.float32)
        t = np.array(all_targets, dtype=np.int32)
        w = np.array(all_weights, dtype=np.float32)
        uv_p = np.array(unverified_probs, dtype=np.float32)
        inv_p = np.array(invalid_probs, dtype=np.float32)

        if len(p) == 0:
            print("Persistence: no scored samples.")
            return {}

        tr_metrics = _compute_metrics(p, t, w, self.climatology_rate, self.threshold)

        lead_time_metrics = {}
        for h in sorted(lead_data.keys()):
            lp = np.array(lead_data[h]["p"], dtype=np.float32)
            lt = np.array(lead_data[h]["t"], dtype=np.int32)
            lw = np.array(lead_data[h]["w"], dtype=np.float32)
            lead_time_metrics[h] = _compute_metrics(lp, lt, lw, self.climatology_rate, self.threshold)
            lead_time_metrics[h]["minutes"] = (h + 1) * step_minutes

        return {
            'loss': 0.0,
            'brier': tr_metrics['brier'],
            'bss': tr_metrics['bss'],
            'roc_auc': tr_metrics['roc_auc'],
            'pr_auc': tr_metrics['pr_auc'],
            'pod': tr_metrics['pod'],
            'far': tr_metrics['far'],
            'csi': tr_metrics['csi'],
            'tss': tr_metrics['tss'],
            'total_samples': tr_metrics['n_samples'],
            'event_samples': tr_metrics['tp'] + tr_metrics['fn'],
            'nohist_node': None,
            'lead_time_metrics': lead_time_metrics,
            'unverified_probs': uv_p,
            'invalid_probs': inv_p,
            '_probs': p,
            '_targets': t,
            '_weights': w,
        }