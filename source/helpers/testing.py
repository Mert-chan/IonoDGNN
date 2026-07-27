"""
----------------------------------------------------
@file: testing.py
@author: Mert-chan
@date: 2026-05-09 (Updated)
@brief: Testing utilities for IonoDGNN ionospheric irregularity classification.
@note: "target" here refers to the prediction window (t+1 to t+24), the paper's
       prediction module: targets/target_labels are the labels over that window.
----------------------------------------------------
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from .logging import log_evaluation
from .training import safe_auc as _safe_auc

def _best_csi_threshold(p, t, w, grid=np.linspace(0.01, 0.99, 99)):
    pos, neg = t == 1, t == 0
    best_thr, best_csi = 0.5, -1.0
    for thr in grid:
        pred = p >= thr
        tp = w[pred & pos].sum()
        fp = w[pred & neg].sum()
        fn = w[~pred & pos].sum()
        denom = tp + fp + fn
        csi = tp / denom if denom > 0 else 0.0
        if csi > best_csi:
            best_csi, best_thr = csi, float(thr)
    return best_thr

def _contingency_metrics(targets, probs, threshold=0.5):
    preds = (probs >= threshold).astype(int)
    tp = int(((preds == 1) & (targets == 1)).sum())
    fp = int(((preds == 1) & (targets == 0)).sum())
    fn = int(((preds == 0) & (targets == 1)).sum())
    tn = int(((preds == 0) & (targets == 0)).sum())

    pod = tp / max(tp + fn, 1)
    far = fp / max(tp + fp, 1)
    csi = tp / max(tp + fp + fn, 1)
    pofd = fp / max(fp + tn, 1)
    tss = pod - pofd

    return {
        'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
        'pod': pod, 'far': far, 'csi': csi, 'tss': tss,
    }


def _compute_metrics(probs, targets, weights, climatology_rate, threshold=0.5):
    if len(probs) == 0:
        return None

    brier_w = ((probs - targets.astype(float)) ** 2 * weights).sum()
    w_sum = weights.sum()
    brier = float(brier_w / max(w_sum, 1e-8))
    brier_clim = climatology_rate * (1 - climatology_rate)
    bss = 1.0 - (brier / brier_clim) if brier_clim > 0 else 0.0

    roc_auc, pr_auc = _safe_auc(targets, probs)
    ct = _contingency_metrics(targets, probs, threshold)

    return {
        'brier': brier, 'bss': bss,
        'roc_auc': roc_auc, 'pr_auc': pr_auc,
        'n_samples': len(probs),
        'event_rate': float(targets.mean()),
        **ct,
    }



def _unpack_eval_batch(batch, device):
    V_hist = batch["V_hist"].to(device)
    M_hist = batch["M_hist"].to(device)
    targets = batch["target_labels"].to(device)
    M_pred = batch["M_pred"].to(device)
    loss_weights = batch.get("loss_weights", torch.ones_like(targets, dtype=torch.float)).to(device)
    M_nohist = batch.get("M_nohist", torch.zeros_like(targets, dtype=torch.bool)).to(device)

    E_hist = [(ei.to(device), ea.to(device)) for ei, ea in batch["E_hist"]]
    E_pred = [(ei.to(device), ea.to(device)) for ei, ea in batch["E_pred"]]

    V_pred = batch.get("V_pred")
    if V_pred is not None:
        V_pred = V_pred.to(device)

    return (V_hist, E_hist, M_hist, V_pred, E_pred,
            targets, M_pred, loss_weights, M_nohist)


def evaluate_model(
    model,
    loader,
    device: torch.device,
    climatology_rate: float,
    threshold: float = 0.5,
    max_batches: int | None = None,
    step_minutes: int = 5,
    shuffle_target_spacetime: bool = False,
    save_dir: str | None = None,
    split_name: str = "Test",
) -> dict:
    """
    Evaluation with label-subset breakdowns.

    Trainable nodes (0, 1): full metrics (Brier, BSS, AUC, contingency).
    No-history nodes: same metrics, subset of trainable not seen in history.
    Unverified (-1) / Invalid (-2): only predicted probability distributions
    collected for diagnostic inspection (no ground truth metrics).
    """
    model.eval()

    ce_num = ce_den = 0.0

    tr_acc = {'p': [], 't': [], 'w': []}
    nohist_acc = {'p': [], 't': [], 'w': []}
    unverified_probs = []
    invalid_probs = []

    lead_data: dict[int, dict[str, list]] = {}
    cal_probs, cal_targets, cal_weights, cal_nohist_mask = [], [], [], []

    with torch.no_grad():
        for i, batch in enumerate(tqdm(loader, desc=f"Eval {split_name}", ncols=80)):
            if max_batches is not None and i >= max_batches:
                break

            (V_hist, E_hist, M_hist, V_pred, E_pred,
             targets, M_pred, loss_weights, M_nohist) = \
                _unpack_eval_batch(batch, device)

            if shuffle_target_spacetime and V_pred is not None:
                B_st, H_st, N_st, _ = V_pred.shape
                shuffled_st = torch.zeros_like(V_pred)
                for b in range(B_st):
                    for h in range(H_st):
                        perm = torch.randperm(N_st, device=device)
                        shuffled_st[b, h] = V_pred[b, h, perm]
                V_pred = shuffled_st

            logits, probs = model(V_hist, E_hist, M_hist, V_pred, E_pred, M_pred)
            B, H, N, C = logits.shape
            probs_event = probs[..., 1]
            valid = M_pred > 0
            weights = loss_weights.float()

            p_cpu = probs_event.cpu().numpy()
            t_cpu = targets.cpu().numpy()
            w_cpu = weights.cpu().numpy()
            valid_cpu = valid.cpu().numpy()
            nm_cpu = (M_nohist > 0).cpu().numpy()

            mask_tr = valid_cpu & ((t_cpu == 0) | (t_cpu == 1))
            if mask_tr.any():
                ce = F.cross_entropy(
                    logits.reshape(-1, C), targets.reshape(-1).clamp_min(0), reduction='none'
                ).reshape(B, H, N).cpu().numpy()
                w_tr = mask_tr.astype(np.float32) * w_cpu
                ce_num += (ce * w_tr).sum()
                ce_den += w_tr.sum()

                tr_acc['p'].append(p_cpu[mask_tr])
                tr_acc['t'].append(t_cpu[mask_tr])
                tr_acc['w'].append(w_cpu[mask_tr])
                cal_probs.append(p_cpu[mask_tr])
                cal_targets.append(t_cpu[mask_tr])
                cal_weights.append(w_cpu[mask_tr])
                cal_nohist_mask.append(nm_cpu[mask_tr])  # aligned with cal_probs

            mask_nohist = mask_tr & nm_cpu
            if mask_nohist.any():
                nohist_acc['p'].append(p_cpu[mask_nohist])
                nohist_acc['t'].append(t_cpu[mask_nohist])
                nohist_acc['w'].append(w_cpu[mask_nohist])

            mask_uv = valid_cpu & (t_cpu == -1)
            if mask_uv.any():
                unverified_probs.append(p_cpu[mask_uv])

            mask_inv = valid_cpu & (t_cpu == -2)
            if mask_inv.any():
                invalid_probs.append(p_cpu[mask_inv])

            for h in range(H):
                hv = mask_tr[:, h, :]
                if not hv.any():
                    continue
                if h not in lead_data:
                    lead_data[h] = {"p": [], "t": [], "w": []}
                lead_data[h]["p"].append(p_cpu[:, h, :][hv])
                lead_data[h]["t"].append(t_cpu[:, h, :][hv])
                lead_data[h]["w"].append(w_cpu[:, h, :][hv])

    tr_metrics = None
    if tr_acc['p']:
        p = np.concatenate(tr_acc['p'])
        t = np.concatenate(tr_acc['t'])
        w = np.concatenate(tr_acc['w'])
        threshold = _best_csi_threshold(p, t, w)  # tuned on trainable full set
        tr_metrics = _compute_metrics(p, t, w, climatology_rate, threshold)

    nohist_metrics = None
    if nohist_acc['p']:
        p = np.concatenate(nohist_acc['p'])
        t = np.concatenate(nohist_acc['t'])
        w = np.concatenate(nohist_acc['w'])
        nohist_metrics = _compute_metrics(p, t, w, climatology_rate, threshold)

    lead_time_metrics = {}
    for h in sorted(lead_data.keys()):
        lp = np.concatenate(lead_data[h]["p"])
        lt = np.concatenate(lead_data[h]["t"])
        lw = np.concatenate(lead_data[h]["w"])
        lead_time_metrics[h] = _compute_metrics(lp, lt, lw, climatology_rate, threshold)
        lead_time_metrics[h]["minutes"] = (h + 1) * step_minutes
    cal_p  = np.concatenate(cal_probs)    if cal_probs    else np.array([])
    cal_t  = np.concatenate(cal_targets)  if cal_targets  else np.array([])
    cal_w  = np.concatenate(cal_weights)  if cal_weights  else np.array([])
    cal_nm = np.concatenate(cal_nohist_mask) if cal_nohist_mask else np.array([], dtype=bool)

    uv_p  = np.concatenate(unverified_probs) if unverified_probs else np.array([])
    inv_p = np.concatenate(invalid_probs)    if invalid_probs    else np.array([])

    loss = float(ce_num / max(ce_den, 1e-8))
    tr = tr_metrics or {}

    results = {
        'loss': loss,
        'brier': tr.get('brier', 0.0),
        'bss': tr.get('bss', 0.0),
        'roc_auc': tr.get('roc_auc', 0.5),
        'pr_auc': tr.get('pr_auc', 0.0),
        'operating_threshold': threshold,
        'pod': tr.get('pod', 0.0),
        'far': tr.get('far', 1.0),
        'csi': tr.get('csi', 0.0),
        'tss': tr.get('tss', 0.0),
        'total_samples': tr.get('n_samples', 0),
        'event_samples': tr.get('tp', 0) + tr.get('fn', 0),

        'nohist_node': nohist_metrics,
        'lead_time_metrics': lead_time_metrics,
        'unverified_probs': uv_p,
        'invalid_probs': inv_p,
        '_probs':         cal_p,
        '_targets':       cal_t,
        '_weights':       cal_w,
        '_M_nohist': cal_nm,
    }

    if save_dir is not None:
        log_evaluation(save_dir, results, split_name=split_name)

    return results



class PersistenceEvaluator:
    def __init__(self, climatology_rate: float = 0.0):
        self.climatology_rate = climatology_rate
    def evaluate(self, loader, step_minutes: int = 5) -> dict:
        from source.helpers.testing import _compute_metrics

        dataset = loader.dataset
        all_probs, all_targets, all_weights = [], [], []
        nohist_acc = {'p': [], 't': [], 'w': []}
        lead_data: dict[int, dict[str, list]] = {}
        unverified_probs, invalid_probs = [], []

        for sample_idx in range(len(dataset)):
            sample = dataset[sample_idx]
            hist_snaps = sample["history_snapshots"]
            targ_snaps = sample["target_snapshots"]

            last_snap = hist_snaps[-1]
            last_y = last_snap.y.numpy().reshape(-1)
            last_ids = getattr(last_snap, "node_ids", None)
            if last_ids is None:
                continue

            lookup = {}
            for n in range(last_ids.shape[0]):
                key = (str(last_ids[n, 0]), str(last_ids[n, 1]), str(last_ids[n, 2]))
                label = int(last_y[n])
                if label == 1:
                    lookup[key] = 1.0
                elif label == 0:
                    lookup[key] = 0.0
                else:
                    lookup[key] = self.climatology_rate

            for h, tgt_snap in enumerate(targ_snaps):
                tgt_ids = getattr(tgt_snap, "node_ids", None)
                if tgt_ids is None:
                    continue
                tgt_y = tgt_snap.y.numpy().reshape(-1)

                for n in range(tgt_ids.shape[0]):
                    key = (str(tgt_ids[n, 0]), str(tgt_ids[n, 1]), str(tgt_ids[n, 2]))
                    target_label = int(tgt_y[n])
                    is_nohist = key not in lookup
                    pred = self.climatology_rate if is_nohist else lookup[key]

                    if target_label in (0, 1):
                        all_probs.append(pred)
                        all_targets.append(target_label)
                        all_weights.append(1.0)
                        if is_nohist:
                            nohist_acc['p'].append(pred)
                            nohist_acc['t'].append(target_label)
                            nohist_acc['w'].append(1.0)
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
        threshold = _best_csi_threshold(p, t, w)
        tr_metrics = _compute_metrics(p, t, w, self.climatology_rate, threshold)

        nohist_metrics = None
        if nohist_acc['p']:
            nohist_metrics = _compute_metrics(
                np.array(nohist_acc['p'], dtype=np.float32),
                np.array(nohist_acc['t'], dtype=np.int32),
                np.array(nohist_acc['w'], dtype=np.float32),
                self.climatology_rate, threshold,
            )

        lead_time_metrics = {}
        for h in sorted(lead_data.keys()):
            lp = np.array(lead_data[h]["p"], dtype=np.float32)
            lt = np.array(lead_data[h]["t"], dtype=np.int32)
            lw = np.array(lead_data[h]["w"], dtype=np.float32)
            lead_time_metrics[h] = _compute_metrics(lp, lt, lw, self.climatology_rate, threshold)
            lead_time_metrics[h]["minutes"] = (h + 1) * step_minutes

        return {
            'loss': 0.0,
            'brier': tr_metrics['brier'],
            'bss': tr_metrics['bss'],
            'roc_auc': tr_metrics['roc_auc'],
            'pr_auc': tr_metrics['pr_auc'],
            'operating_threshold': threshold,
            'pod': tr_metrics['pod'],
            'far': tr_metrics['far'],
            'csi': tr_metrics['csi'],
            'tss': tr_metrics['tss'],
            'total_samples': tr_metrics['n_samples'],
            'event_samples': tr_metrics['tp'] + tr_metrics['fn'],
            'nohist_node': nohist_metrics,
            'lead_time_metrics': lead_time_metrics,
            'unverified_probs': uv_p,
            'invalid_probs': inv_p,
            '_probs': p,
            '_targets': t,
            '_weights': w,
        }