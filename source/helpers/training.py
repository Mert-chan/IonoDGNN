"""
----------------------------------------------------
@file: training.py
@author: Mert-chan
@date: 2026-05-09 (Updated)
@brief: Training utilities for IonoDGNN ionospheric irregularity classification.
@note: "target" here refers to the prediction window (t+1 to t+24), the paper's
       prediction module: targets/target_labels are the labels over that window.
----------------------------------------------------
"""
from __future__ import annotations

import gc
import os
import time
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.amp import autocast, GradScaler
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, average_precision_score

from .logging import TrainingSummary


def reset_gpu_state():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()


def make_deterministic(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'


def initialize_weights(model):
    for m in model.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)
        elif isinstance(m, (nn.LayerNorm, nn.BatchNorm1d)):
            if m.weight is not None:
                nn.init.constant_(m.weight, 1.0)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)


def weighted_loss(logits, targets, valid_mask, weights):
    """Cross-entropy loss masked by valid_mask and scaled by per-node weights."""
    B, H, N, C = logits.shape
    logits_flat = logits.reshape(-1, C)
    targets_flat = targets.reshape(-1).clamp_min(0)
    valid_flat = valid_mask.reshape(-1)
    weights_flat = weights.reshape(-1)

    logits_flat = torch.clamp(logits_flat, min=-10.0, max=10.0)
    ce = nn.functional.cross_entropy(logits_flat, targets_flat, reduction='none')
    if torch.isnan(ce).any():
        ce = torch.nan_to_num(ce, nan=0.0)

    w = valid_flat.float() * weights_flat
    num = (ce * w).sum()
    den = w.sum().clamp_min(1e-8)
    return num / den, num, den



def safe_auc(targets, probs):
    if len(np.unique(targets)) < 2:
        return 0.5, float(targets.mean())
    try:
        return roc_auc_score(targets, probs), average_precision_score(targets, probs)
    except Exception:
        return 0.5, 0.0


def compute_epoch_metrics(probs_list, targets_list, brier_num, brier_den,
                          nohist_probs_list, nohist_targets_list, nohist_brier_num, nohist_brier_den,
                          climatology_rate: float = 0.0):
    """Compute BSS, ROC-AUC, and PR-AUC for all nodes and no-history nodes separately."""
    brier = float(brier_num / max(brier_den, 1e-8))

    brier_clim = climatology_rate * (1 - climatology_rate)
    bss = 1.0 - (brier / brier_clim) if brier_clim > 0 else 0.0

    if probs_list:
        probs_all = np.concatenate(probs_list)
        targets_all = np.concatenate(targets_list)
        roc_auc, pr_auc = safe_auc(targets_all, probs_all)
    else:
        roc_auc, pr_auc = 0.5, 0.0

    nohist_brier = float(nohist_brier_num / max(nohist_brier_den, 1e-8)) if nohist_brier_den > 0 else 0.0
    nohist_bss = 1.0 - (nohist_brier / brier_clim) if brier_clim > 0 else 0.0

    if nohist_probs_list:
        nohist_probs_all = np.concatenate(nohist_probs_list)
        nohist_targets_all = np.concatenate(nohist_targets_list)
        nohist_roc_auc, _ = safe_auc(nohist_targets_all, nohist_probs_all)
    else:
        nohist_roc_auc = 0.5

    return {
        "brier": brier,
        "bss": bss,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "nohist_node_brier": nohist_brier,
        "nohist_node_bss": nohist_bss,
        "nohist_node_roc_auc": nohist_roc_auc,
    }


def _unpack_batch(batch, device):
    V_hist = batch["V_hist"].to(device)
    M_hist = batch["M_hist"].to(device)
    targets = batch["target_labels"].to(device)
    M_pred = batch["M_pred"].to(device)
    loss_weights = batch["loss_weights"].to(device)
    M_valid = batch["M_valid"].to(device)
    M_nohist = batch.get("M_nohist")
    if M_nohist is not None:
        M_nohist = M_nohist.to(device)

    E_hist = [(ei.to(device), ea.to(device)) for ei, ea in batch["E_hist"]]
    E_pred = [(ei.to(device), ea.to(device)) for ei, ea in batch["E_pred"]]

    V_pred = batch.get("V_pred")
    if V_pred is not None:
        V_pred = V_pred.to(device)

    return (V_hist, E_hist, M_hist, V_pred, E_pred,
            targets, M_pred, loss_weights, M_valid, M_nohist)


def _assert_padding_clean(targets, M_pred, loss_weights, M_valid, M_nohist=None):
    with torch.no_grad():
        pad = M_pred <= 0
        if not pad.any():
            return
        assert (targets[pad] == -1).all(), "targets != -1 in padded positions"
        assert (loss_weights[pad] == 0).all(), "weights != 0 in padded positions"
        assert not M_valid[pad].bool().any(), "M_valid True in padded positions"
        if M_nohist is not None:
            assert not M_nohist[pad].bool().any(), "M_nohist True in padded positions"


def _run_epoch(model, loader, device, climatology_rate, optimizer=None,
               scheduler=None, scaler=None, grad_log_interval=50):
    training = optimizer is not None
    model.train() if training else model.eval()

    ce_num = 0.0
    ce_den = 0.0
    brier_num = 0.0
    brier_den = 0.0
    nohist_brier_num = 0.0
    nohist_brier_den = 0.0
    probs_list, targets_list = [], []
    nohist_probs_list, nohist_targets_list = [], []
    grad_norms = []
    batch_losses = []

    ctx = torch.no_grad() if not training else torch.enable_grad()
    pbar = tqdm(loader, leave=training, desc="Train" if training else "Valid")

    with ctx:
        for batch_idx, batch in enumerate(pbar):
            (V_hist, E_hist, M_hist, V_pred, E_pred,
             targets, M_pred, loss_weights, M_valid, M_nohist) = \
                _unpack_batch(batch, device)

            _assert_padding_clean(targets, M_pred, loss_weights, M_valid, M_nohist)

            if training and scaler is not None:
                with autocast(device_type=device.type):
                    logits, probs = model(V_hist, E_hist, M_hist, V_pred, E_pred, M_pred)
                    probs_event = probs[..., 1]
                    valid = M_pred > 0
                    weights = loss_weights if loss_weights is not None else torch.ones_like(targets, dtype=torch.float)
                    loss, b_num, b_den = weighted_loss(logits, targets, valid, weights)
            else:
                logits, probs = model(V_hist, E_hist, M_hist, V_pred, E_pred, M_pred)
                probs_event = probs[..., 1]
                valid = M_pred > 0
                weights = loss_weights if loss_weights is not None else torch.ones_like(targets, dtype=torch.float)
                loss, b_num, b_den = weighted_loss(logits, targets, valid, weights)

            if training:
                optimizer.zero_grad()

                if scaler is not None:
                    scaler.scale(loss).backward()
                    if batch_idx % grad_log_interval == 0:
                        scaler.unscale_(optimizer)
                        total_norm = 0.0
                        for p in model.parameters():
                            if p.grad is not None:
                                total_norm += p.grad.norm(2).item() ** 2
                        grad_norms.append(total_norm ** 0.5)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    if batch_idx % grad_log_interval == 0:
                        total_norm = 0.0
                        for p in model.parameters():
                            if p.grad is not None:
                                total_norm += p.grad.norm(2).item() ** 2
                        grad_norms.append(total_norm ** 0.5)
                    optimizer.step()

                if scheduler is not None:
                    scheduler.step_batch()

            batch_losses.append(loss.item())
            ce_num += b_num.item()
            ce_den += b_den.item()

            trainable = valid & ((targets == 0) | (targets == 1))

            brier = (probs_event - targets.float()) ** 2
            w = trainable.float() * weights
            brier_num += (brier * w).sum().item()
            brier_den += w.sum().item()

            if trainable.any():
                probs_list.append(probs_event[trainable].detach().cpu().numpy())
                targets_list.append(targets[trainable].detach().cpu().numpy())

            if M_nohist is not None:
                nohist_valid = trainable & (M_nohist > 0)
                if nohist_valid.any():
                    w_nohist = nohist_valid.float() * weights
                    nohist_brier_num += (brier * w_nohist).sum().item()
                    nohist_brier_den += w_nohist.sum().item()
                    nohist_probs_list.append(probs_event[nohist_valid].detach().cpu().numpy())
                    nohist_targets_list.append(targets[nohist_valid].detach().cpu().numpy())

            if training:
                pbar.set_postfix(loss=f"{np.mean(batch_losses):.4f}")

    metrics = compute_epoch_metrics(
        probs_list, targets_list, brier_num, brier_den,
        nohist_probs_list, nohist_targets_list, nohist_brier_num, nohist_brier_den,
        climatology_rate=climatology_rate,
    )
    metrics["loss"] = float(ce_num / max(ce_den, 1e-8))

    if training:
        metrics["grad_norm"] = float(np.mean(grad_norms)) if grad_norms else 0.0

    return metrics



class CosineAnnealingWarmup:
    def __init__(self, optimizer, warmup_steps: int, total_steps: int, min_lr: float = 1e-6):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr
        self.base_lrs = [g["lr"] for g in optimizer.param_groups]
        self.current_step = 0

    def step_batch(self):
        self.current_step += 1
        for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            if self.current_step < self.warmup_steps:
                lr = base_lr * (self.current_step / max(self.warmup_steps, 1))
            else:
                progress = (self.current_step - self.warmup_steps) / max(self.total_steps - self.warmup_steps, 1)
                progress = min(max(progress, 0.0), 1.0)
                lr = self.min_lr + (base_lr - self.min_lr) * 0.5 * (1 + np.cos(np.pi * progress))
            group["lr"] = lr

    def get_last_lr(self):
        return [g["lr"] for g in self.optimizer.param_groups]


METRIC_KEYS = ["loss", "brier", "bss", "roc_auc", "pr_auc", "nohist_node_brier", "nohist_node_bss", "nohist_node_roc_auc"]


def train_model(
    model: nn.Module,
    loaders: dict,
    *,
    device: torch.device,
    climatology_rate: float,
    epochs: int = 50,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    warmup_epochs: int = 3,
    min_lr: float = 1e-6,
    save_dir: str = "checkpoints",
    save_every: int = 5,
    grad_log_interval: int = 50,
    config: dict = None,
    use_amp: bool = True,
) -> tuple[nn.Module, dict]:
    """Train IonoDGNN and return the best checkpoint by validation BSS.

    Args:
        model: IonoDGNN instance (moved to device inside this function).
        loaders: Dict with keys 'train' and 'val'/'valid'.
        device: Target compute device.
        climatology_rate: Climatological event rate used to compute BSS.
        epochs: Total training epochs.
        lr: AdamW learning rate.
        weight_decay: AdamW weight decay.
        warmup_epochs: Linear warmup duration before cosine annealing.
        min_lr: Minimum learning rate at end of cosine schedule.
        save_dir: Directory for checkpoints.
        save_every: Periodic checkpoint interval in epochs.
        grad_log_interval: Gradient norm logging frequency in batches.
        config: Optional config dict saved alongside the training summary.
        use_amp: Enable automatic mixed precision if CUDA is available.

    Returns:
        model: Model loaded with best-validation-BSS weights.
        history: Dict of per-epoch metric lists for train and valid splits.
    """

    start_time = time.time()
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    brier_clim = climatology_rate * (1 - climatology_rate)
    print(f"Climatology: event_rate={climatology_rate:.4f}, brier_clim={brier_clim:.4f}")

    initialize_weights(model)

    first_batch = next(iter(loaders["train"]))
    V_hist, E_hist, M_hist, V_pred, E_pred, \
        _, M_pred, _, _, _ = _unpack_batch(first_batch, device)
    with torch.no_grad():
        model(V_hist, E_hist, M_hist, V_pred, E_pred, M_pred)
    model = model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    scaler = GradScaler() if use_amp and torch.cuda.is_available() else None
    if scaler is not None:
        print("Using mixed precision training (AMP)")

    val_key = "val" if "val" in loaders else "valid"
    if val_key not in loaders:
        raise KeyError("loaders must contain 'val' or 'valid'")

    steps_per_epoch = len(loaders["train"])
    scheduler = CosineAnnealingWarmup(
        optimizer,
        warmup_steps=warmup_epochs * steps_per_epoch,
        total_steps=epochs * steps_per_epoch,
        min_lr=min_lr,
    )

    if config is None:
        config = {}
    config['climatology_rate'] = climatology_rate

    summary = TrainingSummary(save_dir, config)

    history = {f"{split}_{k}": [] for split in ("train", "valid") for k in METRIC_KEYS}
    history["grad_norm"] = []
    history["lr"] = []
    best_bss = -float('inf')
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        print(f"\nEpoch {epoch}/{epochs}")

        train_m = _run_epoch(model, loaders["train"], device, climatology_rate,
                             optimizer, scheduler, scaler, grad_log_interval)
        valid_m = _run_epoch(model, loaders[val_key], device, climatology_rate)

        for k in METRIC_KEYS:
            history[f"train_{k}"].append(float(train_m.get(k, 0.0)))
            history[f"valid_{k}"].append(float(valid_m.get(k, 0.0)))
        history["grad_norm"].append(float(train_m.get("grad_norm", 0.0)))
        history["lr"].append(float(scheduler.get_last_lr()[0]))

        print(f"  Train | Loss: {train_m['loss']:.4f}  BSS: {train_m['bss']:.4f}  AUC: {train_m['roc_auc']:.4f}  PR: {train_m['pr_auc']:.4f}")
        print(f"  Valid | Loss: {valid_m['loss']:.4f}  BSS: {valid_m['bss']:.4f}  AUC: {valid_m['roc_auc']:.4f}  PR: {valid_m['pr_auc']:.4f}")
        print(f"  Nohist| Train BSS: {train_m['nohist_node_bss']:.4f}  Valid BSS: {valid_m['nohist_node_bss']:.4f}")

        summary.update_epoch(epoch, history)

        if epoch % save_every == 0:
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "history": history,
            }, os.path.join(save_dir, f"checkpoint_epoch_{epoch}.pt"))

        if valid_m["bss"] > best_bss:
            best_bss = valid_m["bss"]
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "history": history,
            }, os.path.join(save_dir, "best_model.pt"))
            print(f"  ** Best BSS: {best_bss:.4f}")

    elapsed = time.time() - start_time
    print(f"\nDone. {int(elapsed//3600)}h {int((elapsed%3600)//60)}m. Best epoch {best_epoch}, BSS {best_bss:.4f}")

    return model, history