"""
----------------------------------------------------
@file: logging.py
@author: Mert-chan
@date: 2026-05-09 (Updated)
@brief: Logging and visualization utilities for IonoDGNN ionospheric irregularity classification.
----------------------------------------------------
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt


class TrainingSummary:
    def __init__(self, save_dir: str, config: dict):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.summary_path = self.save_dir / "summary.txt"
        self.config = config
        self.best_epoch = 0
        self.best_bss = -float('inf')
        self.best_metrics = {}
        self._create_header()

    def _create_header(self):
        settings = dict(self.config.get("_settings", {}))
        model_cfg = self.config.get("_model_config", {})
        model_name = self.config.get("_model_name", "unknown")
        feature_vars = settings.pop("feature_vars", None)
        settings = {k: v for k, v in settings.items()
                    if not k.startswith("_") and k not in ["dataset", "checkpoint"]}

        with open(self.summary_path, "w") as f:
            f.write(f"{'='*120}\nTRAINING SUMMARY\n{'='*120}\n")
            f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Command: {' '.join(sys.argv)}\n")
            f.write(f"Model: {model_name}\n")
            if feature_vars:
                f.write(f"Features: {feature_vars}\n")

            clim = self.config.get('climatology_rate')
            if clim is not None:
                f.write(f"Climatology: event_rate={clim:.4f}, Brier_clim={clim*(1-clim):.4f}\n")

            s_lines = [f"{k:<25}: {v}" for k, v in settings.items()]
            m_lines = [f"{k:<25}: {v}" for k, v in model_cfg.items()]
            n = max(len(s_lines), len(m_lines), 1)
            s_lines += [""] * (n - len(s_lines))
            m_lines += [""] * (n - len(m_lines))

            f.write(f"\n{'SETTINGS':<60} | MODEL CONFIG\n{'-'*60} | {'-'*57}\n")
            for s, m in zip(s_lines, m_lines):
                f.write(f"{s:<60} | {m}\n")

            f.write(f"\n{'='*120}\nTRAINING PROGRESS\n{'='*120}\n")

    def update_epoch(self, epoch: int, history: dict):
        val_bss = history["valid_bss"][-1]
        if val_bss > self.best_bss:
            self.best_bss = val_bss
            self.best_epoch = epoch
            self.best_metrics = {
                k: history[f"valid_{k}"][-1]
                for k in ["loss", "brier", "bss", "roc_auc", "pr_auc",
                           "nohist_node_brier", "nohist_node_bss", "nohist_node_roc_auc"]
            }

        with open(self.summary_path, "r") as f:
            lines = f.readlines()

        insert_idx = None
        for i, line in enumerate(lines):
            if "TRAINING PROGRESS" in line:
                for j in range(i + 1, len(lines)):
                    if "=" in lines[j]:
                        insert_idx = j + 1
                        break
                break
        if insert_idx is None:
            return

        with open(self.summary_path, "w") as f:
            f.writelines(lines[:insert_idx])

            hdr = (f"{'Ep':<4} {'T.Loss':>8} {'V.Loss':>8} | {'T.BSS':>8} {'V.BSS':>8} | "
                   f"{'T.AUC':>8} {'V.AUC':>8} | {'T.PR':>8} {'V.PR':>8} | "
                   f"{'V.nBSS':>8} {'V.nAUC':>8} | {'LR':>10} {'Grad':>8}\n")
            f.write(hdr)
            f.write(f"{'-'*120}\n")

            num_epochs = len(history["train_loss"])
            for ep in range(num_epochs):
                marker = " *" if (ep + 1) == self.best_epoch else ""
                f.write(
                    f"{ep+1:<4} "
                    f"{history['train_loss'][ep]:>8.4f} "
                    f"{history['valid_loss'][ep]:>8.4f} | "
                    f"{history['train_bss'][ep]:>8.4f} "
                    f"{history['valid_bss'][ep]:>8.4f} | "
                    f"{history['train_roc_auc'][ep]:>8.4f} "
                    f"{history['valid_roc_auc'][ep]:>8.4f} | "
                    f"{history['train_pr_auc'][ep]:>8.4f} "
                    f"{history['valid_pr_auc'][ep]:>8.4f} | "
                    f"{history['valid_nohist_node_bss'][ep]:>8.4f} "
                    f"{history['valid_nohist_node_roc_auc'][ep]:>8.4f} | "
                    f"{history['lr'][ep]:>10.2e} "
                    f"{history['grad_norm'][ep]:>8.4f}"
                    f"{marker}\n"
                )

            f.write(f"\n{'='*120}\nBEST MODEL (epoch {self.best_epoch})\n{'='*120}\n")
            f.write(f"  {'Metric':<25} {'Train':>10} {'Valid':>10}\n")
            f.write(f"  {'-'*47}\n")
            for k in ["loss", "brier", "bss", "roc_auc", "pr_auc",
                       "nohist_node_brier", "nohist_node_bss", "nohist_node_roc_auc"]:
                t_val = history[f"train_{k}"][self.best_epoch - 1] if self.best_epoch > 0 else 0.0
                v_val = self.best_metrics.get(k, 0.0)
                f.write(f"  {k:<25} {t_val:>10.4f} {v_val:>10.4f}\n")


# ---------------------------------------------------------------------------
# Evaluation logging
# ---------------------------------------------------------------------------
def log_evaluation(save_dir: str, results: dict, split_name: str = "Test"):
    path = Path(save_dir) / "summary.txt"
    if not path.exists():
        print(f"Warning: {path} not found, creating new file")

    total = results["total_samples"]
    events = results["event_samples"]
    rate = 100 * events / max(total, 1)
    lead = results.get("lead_time_metrics", {})
    nohist = results.get("nohist_node")

    with open(path, "a") as f:
        f.write(f"\n{'='*90}\n")
        f.write(f"{split_name.upper()} EVALUATION  ({datetime.now().strftime('%Y-%m-%d %H:%M:%S')})\n")
        f.write(f"{'='*90}\n")
        f.write(f"  Loss: {results['loss']:.4f}  BSS: {results['bss']:.4f}  Brier: {results['brier']:.4f}\n")
        f.write(f"  ROC-AUC: {results['roc_auc']:.4f}  PR-AUC: {results['pr_auc']:.4f}\n")
        f.write(f"  Operating Threshold: {results['operating_threshold']:.4f}\n")
        f.write(f"  POD: {results['pod']:.4f}  FAR: {results['far']:.4f}  CSI: {results['csi']:.4f}  TSS: {results['tss']:.4f}\n")
        f.write(f"  Samples: {total:,} (events: {events:,}, {rate:.1f}%)\n")

        if nohist is not None:
            f.write(f"\n  No-history nodes: BSS={nohist['bss']:.4f}  AUC={nohist['roc_auc']:.4f}  "
                    f"POD={nohist['pod']:.4f}  CSI={nohist['csi']:.4f}  (n={nohist['n_samples']:,})\n")

        uv_p = results.get('unverified_probs', np.array([]))
        inv_p = results.get('invalid_probs', np.array([]))
        if len(uv_p) > 0:
            f.write(f"\n  Unverified (-1): n={len(uv_p):,}  mean={uv_p.mean():.4f}  median={np.median(uv_p):.4f}  >0.5: {(uv_p>0.5).mean()*100:.1f}%\n")
        if len(inv_p) > 0:
            f.write(f"  Invalid (-2):    n={len(inv_p):,}  mean={inv_p.mean():.4f}  median={np.median(inv_p):.4f}  >0.5: {(inv_p>0.5).mean()*100:.1f}%\n")

        if lead:
            f.write(f"\n  {'Step':>6} {'BSS':>8} {'AUC':>8} {'PR':>8} {'POD':>7} {'FAR':>7} {'CSI':>7} {'TSS':>7} {'Evt%':>7} {'N':>10}\n")
            f.write(f"  {'-'*78}\n")
            for h in sorted(lead.keys()):
                m = lead[h]
                f.write(
                    f"  {m['minutes']:>4}m "
                    f"{m['bss']:>8.4f} {m['roc_auc']:>8.4f} {m['pr_auc']:>8.4f} "
                    f"{m['pod']:>7.4f} {m['far']:>7.4f} {m['csi']:>7.4f} {m['tss']:>7.4f} "
                    f"{m['event_rate']*100:>6.2f}% {m['n_samples']:>10,}\n"
                )

    print(f"Evaluation results appended to {path}")


def plot_evaluation(results: dict, save_path: str | None = None, step_minutes: int = 5):
    from sklearn.metrics import roc_curve, precision_recall_curve

    p = results.get("_probs", np.array([]))
    t = results.get("_targets", np.array([]))
    lead = results.get("lead_time_metrics", {})

    if p.size == 0:
        print("No predictions to plot.")
        return

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    tc, vc, ec = "#2E86AB", "#A23B72", "#E63946"

    # 1. ROC curve
    ax = axes[0, 0]
    if len(np.unique(t)) > 1:
        fpr, tpr, _ = roc_curve(t, p)
        ax.plot(fpr, tpr, color=tc, linewidth=2, label=f"AUC = {results['roc_auc']:.3f}")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve", fontweight="bold")
    ax.legend(loc="lower right")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.grid(alpha=0.2)

    # 2. Precision-Recall curve
    ax = axes[0, 1]
    if len(np.unique(t)) > 1:
        prec, rec, _ = precision_recall_curve(t, p)
        ax.plot(rec, prec, color=vc, linewidth=2, label=f"AP = {results['pr_auc']:.3f}")
    baseline = float(t.mean()) if t.size > 0 else 0
    ax.axhline(baseline, color="k", linestyle="--", alpha=0.4, label=f"Baseline = {baseline:.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve", fontweight="bold")
    ax.legend(loc="upper right")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.grid(alpha=0.2)

    # 3. Reliability diagram
    ax = axes[0, 2]
    n_bins = 10
    bins = np.linspace(0, 1, n_bins + 1)
    bin_centers, mean_obs = [], []
    for i in range(n_bins):
        mask = (p >= bins[i]) & (p < bins[i + 1]) if i < n_bins - 1 else (p >= bins[i]) & (p <= bins[i + 1])
        if mask.sum() == 0:
            continue
        bin_centers.append(float(p[mask].mean()))
        mean_obs.append(float(t[mask].mean()))

    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.plot(bin_centers, mean_obs, "o-", color=tc, linewidth=2, markersize=6)
    ax.set_xlabel("Predicted Probability")
    ax.set_ylabel("Observed Frequency")
    ax.set_title(f"Reliability (BSS = {results['bss']:.4f})", fontweight="bold")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.grid(alpha=0.2)

    ax_inset = ax.inset_axes([0.55, 0.05, 0.4, 0.3])
    ax_inset.hist(p, bins=bins, color=tc, alpha=0.5, edgecolor="white")
    ax_inset.set_xlabel("p", fontsize=8)
    ax_inset.set_ylabel("count", fontsize=8)
    ax_inset.tick_params(labelsize=7)

    # Lead-time panels
    if not lead:
        for ax in axes[1]:
            ax.text(0.5, 0.5, "No lead-time data", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
    else:
        steps = sorted(lead.keys())
        minutes = [lead[h]["minutes"] for h in steps]
        bss_vals = [lead[h]["bss"] for h in steps]
        rocs = [lead[h]["roc_auc"] for h in steps]
        prs = [lead[h]["pr_auc"] for h in steps]
        csi_vals = [lead[h]["csi"] for h in steps]
        tss_vals = [lead[h]["tss"] for h in steps]
        erates = [lead[h]["event_rate"] * 100 for h in steps]
        counts = [lead[h]["n_samples"] for h in steps]

        # 4. BSS + CSI vs lead time
        ax = axes[1, 0]
        ax.plot(minutes, bss_vals, "o-", color=tc, linewidth=2, markersize=5, label="BSS")
        ax.plot(minutes, csi_vals, "s-", color=ec, linewidth=2, markersize=5, label="CSI")
        ax.set_xlabel("Lead Time (min)")
        ax.set_ylabel("Score")
        ax.set_title("BSS & CSI vs Lead Time", fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.2)
        all_v = bss_vals + csi_vals
        lo, hi = min(all_v), max(all_v)
        margin = max((hi - lo) * 0.15, 0.005)
        ax.set_ylim(lo - margin, hi + margin)

        # 5. ROC-AUC + PR-AUC vs lead time
        ax = axes[1, 1]
        ax.plot(minutes, rocs, "o-", color=tc, linewidth=2, markersize=5, label="ROC-AUC")
        ax.plot(minutes, prs, "s-", color=vc, linewidth=2, markersize=5, label="PR-AUC")
        ax.set_xlabel("Lead Time (min)")
        ax.set_ylabel("Score")
        ax.set_title("Discrimination vs Lead Time", fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.2)
        all_vals = rocs + prs
        lo, hi = min(all_vals), max(all_vals)
        margin = max((hi - lo) * 0.15, 0.02)
        ax.set_ylim(lo - margin, min(hi + margin, 1.0))

        # 6. Event rate + sample count vs lead time
        ax = axes[1, 2]
        bar_width = step_minutes * 0.7
        ax.bar(minutes, counts, width=bar_width, color=tc, alpha=0.4, label="Samples")
        ax.set_xlabel("Lead Time (min)")
        ax.set_ylabel("Sample Count", color=tc)
        ax.tick_params(axis="y", labelcolor=tc)

        ax2 = ax.twinx()
        ax2.plot(minutes, erates, "o-", color=ec, linewidth=2, markersize=5, label="Event Rate %")
        ax2.set_ylabel("Event Rate (%)", color=ec)
        ax2.tick_params(axis="y", labelcolor=ec)
        ax.set_title("Samples & Event Rate vs Lead Time", fontweight="bold")
        ax.grid(alpha=0.2)

        lines_a, labels_a = ax.get_legend_handles_labels()
        lines_b, labels_b = ax2.get_legend_handles_labels()
        ax.legend(lines_a + lines_b, labels_a + labels_b, loc="upper right", fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)