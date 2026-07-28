"""
----------------------------------------------------
@file: visual_fun.py
@author: Mert-chan
@date: 2026-05-09 (Updated)
@brief: IonoDGNN visualization functions for plotting and animation.
----------------------------------------------------
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D

def set_pltstyle(fontsize: int = 12) -> dict:
    """Apply a consistent matplotlib style and return derived sizes."""

    labelsz = fontsize + 1
    ticksz = fontsize + 1
    titlesz = fontsize + 2

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": fontsize,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 1.0,
            "axes.edgecolor": "#111111",
            "xtick.direction": "out",
            "ytick.direction": "out",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )

    return {
        "fontsize": fontsize,
        "labelsz": labelsz,
        "ticksz": ticksz,
        "titlesz": titlesz,
    }


# 1: Dataset visualization
#========================================================================

def plot_peak_roti_distribution(df_segments: pd.DataFrame, fontsize: int = 12) -> None:
    """Plot peak ROTI distribution for segmented events."""
    set_pltstyle(fontsize)

    # --- Peak ROTI distribution (log1p x, log y)
    peak = df_segments["peak_value"].dropna()
    peak_log = np.log1p(peak)

    fig, ax = plt.subplots(figsize=(10, 4))

    sns.histplot(
        peak_log,
        bins=100,
        stat="density",
        log_scale=(False, True),
        color="#4CA86F",
        ax=ax,
        label="hist",
    )

    sns.kdeplot(
        peak_log,
        bw_adjust=0.25,
        color="#A84C4C",
        ax=ax,
        label="KDE",
    )

    median_val = float(peak.median())
    median_log = float(np.log1p(median_val))
    x03_log = float(np.log1p(0.3))
    ax.axvline(
        median_log,
        color="#2F4B7C",
        linestyle="--",
        linewidth=2,
        label=f"median = {median_val:.2f}",
    )
    ax.axvline(
        x03_log,
        color="#6B5B95",
        linestyle=":",
        linewidth=2,
        label="x = 0.3",
    )

    ax.set_xlabel("Peak ROTI Value")
    ax.set_ylabel("Density")
    ax.set_title("Distribution of Peak ROTI Values of the Segments (log1p-transformed)")

    tick_vals = np.array([0, 0.1, 0.3, 0.6, 1.0, 2.0, 3.0])
    ax.set_xticks(np.log1p(tick_vals))
    ax.set_xticklabels([str(v) for v in tick_vals])

    ax.set_yscale("log")
    ax.set_ylim(1e-4, None)
    ax.yaxis.set_major_locator(mticker.LogLocator(base=10, numticks=5))
    ax.yaxis.set_major_formatter(mticker.LogFormatterMathtext(base=10))
    ax.yaxis.set_minor_locator(mticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.grid(alpha=0.2, which="both")
    ax.legend()
    plt.show()


def plot_all_roti_distribution(
    obs_all: dict,
    fontsize: int = 12,
    kde_sample: int = 300_000,
    seed: int = 0,
) -> None:
    """Plot the distribution of all ROTI observations (log1p-transformed).

    Unlike plot_peak_roti_distribution, this uses every finite ROTI value in
    obs_all (all days, stations, constellations, satellites, timesteps).
    The KDE is fit on a random subsample of ``kde_sample`` values to keep
    runtime reasonable; the histogram uses all values.
    """
    set_pltstyle(fontsize)

    # --- Collect all finite ROTI values
    chunks = []
    for day_dict in obs_all.values():
        for sta_dict in day_dict.values():
            for ds in sta_dict.values():
                vals = ds["roti"].values.ravel()
                vals = vals[np.isfinite(vals)]
                if vals.size:
                    chunks.append(vals.astype(np.float32))
    roti = np.concatenate(chunks)
    roti_log = np.log1p(roti)

    fig, ax = plt.subplots(figsize=(10, 4))

    counts, edges = np.histogram(roti_log, bins=100, density=True)
    ax.bar(
        edges[:-1],
        counts,
        width=np.diff(edges),
        align="edge",
        color="#4CA86F",
        alpha=0.75,
        label="hist",
    )

    rng = np.random.default_rng(seed)
    if roti_log.size > kde_sample:
        kde_vals = rng.choice(roti_log, size=kde_sample, replace=False)
    else:
        kde_vals = roti_log
    sns.kdeplot(
        kde_vals,
        bw_adjust=0.25,
        color="#A84C4C",
        ax=ax,
        label="KDE",
    )

    median_val = float(np.median(roti))
    ax.axvline(
        np.log1p(median_val),
        color="#2F4B7C",
        linestyle="--",
        linewidth=2,
        label=f"median = {median_val:.3f}",
    )
    ax.axvline(
        np.log1p(0.3),
        color="#6B5B95",
        linestyle=":",
        linewidth=2,
        label="x = 0.3",
    )

    ax.set_xlabel("ROTI Value (TECU/min)")
    ax.set_ylabel("Density")
    ax.set_title(f"Distribution of All ROTI Observations (log1p-transformed, n = {roti.size:,})")

    tick_vals = np.array([0, 0.1, 0.3, 0.6, 1.0, 2.0, 3.0])
    ax.set_xticks(np.log1p(tick_vals))
    ax.set_xticklabels([str(v) for v in tick_vals])

    ax.set_yscale("log")
    ax.set_ylim(1e-4, None)
    ax.yaxis.set_major_locator(mticker.LogLocator(base=10, numticks=5))
    ax.yaxis.set_major_formatter(mticker.LogFormatterMathtext(base=10))
    ax.yaxis.set_minor_locator(mticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.grid(alpha=0.2, which="both")
    ax.legend()
    plt.show()


def plot_lt_vs_peak_roti_by_flag(df_segments: pd.DataFrame, fontsize: int = 12) -> None:
    """Plot LT vs peak ROTI by QC flag (vertical panels)."""
    set_pltstyle(fontsize)

    # --- LT vs peak ROTI by QC flag (vertical)
    target_flags = ["confirmed", "unverified", "invalid"]
    palette = {
        "confirmed": "green",
        "unverified": "orange",
        "invalid": "red",
    }

    df_plot = df_segments[df_segments["qc_flag"].isin(target_flags)].copy()
    df_plot["start_time_utc"] = pd.to_datetime(df_plot["start_time_utc"], errors="coerce")

    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True, sharey=True)
    for ax, flag in zip(axes, target_flags):
        sub = df_plot[df_plot["qc_flag"] == flag]
        sns.scatterplot(
            data=sub,
            x="LT_hour_of_peak",
            y="peak_value",
            color=palette[flag],
            ax=ax,
            s=12,
            linewidth=0,
        )
        ax.set_title(flag.capitalize())
        ax.grid(alpha=0.2)

    axes[-1].set_xlabel("Local Time of Peak (hours)")
    for ax in axes:
        ax.set_ylabel("Peak ROTI Value (TECU/min)")

    plt.tight_layout()
    plt.show()

#========================================================================


# 2: Ablation figures
#========================================================================
ABLATION_STYLE = {
    "ionodgnn":            {"label": "IonoDGNN (full)",   "color": "#7B2D8E", "ls": "-",  "marker": "o"},
    "ionodgnn_nograph":    {"label": "w/o graph",         "color": "#2E8B57", "ls": "--", "marker": "v"},
    "ionodgnn_noconditioning":   {"label": "w/o conditioning",  "color": "#2166AC", "ls": "-.", "marker": "s"},
    "ionodgnn_nohistory":  {"label": "w/o history",       "color": "#E07A5F", "ls": ":",  "marker": "^"},
    "ionodgnn_nozerobase": {"label": "w/o zero-baseline", "color": "#DAA520", "ls": "-",  "marker": "D"},
    "persistence":         {"label": "Persistence",       "color": "#D64045", "ls": "--", "marker": "D"},
}
PERSISTENCE_COLOR = ABLATION_STYLE["persistence"]["color"]
ROC_PERSISTENCE_LS = (0, (3, 1, 1, 1, 1, 1))   # dash-dot-dot, ROC/PR curves only


def _ablation_sizes(fontsize: int) -> dict:
    """Apply the shared matplotlib style and return derived font sizes."""
    set_pltstyle(fontsize)
    return {
        "subtitlesz": fontsize + 2,
        "labelsz":    fontsize + 1,
        "ticksz":     fontsize,
        "legendsz":   fontsize,
        "scoresz":    fontsize - 2,
        "offsetsz":   fontsize,
    }


def _lighter(hex_color: str, factor: float = 0.45) -> str:
    """Blend a hex color toward white by ``factor``."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[:2], 16), int(h[2:4], 16), int(h[4:], 16)
    r = int(r + (255 - r) * factor)
    g = int(g + (255 - g) * factor)
    b = int(b + (255 - b) * factor)
    return f"#{r:02x}{g:02x}{b:02x}"


def plot_roc_pr_comparison(results_dict: dict, save_path=None, fontsize: int = 12):
    """ROC and Precision-Recall curves for the ablation models plus persistence."""
    from sklearn.metrics import (roc_curve, roc_auc_score,
                                  precision_recall_curve, average_precision_score)

    sz = _ablation_sizes(fontsize)
    subtitlesz, labelsz, ticksz, legendsz, scoresz = (
        sz["subtitlesz"], sz["labelsz"], sz["ticksz"], sz["legendsz"], sz["scoresz"])

    mapping = {k: (v["label"], v["color"], ROC_PERSISTENCE_LS if k == "persistence" else v["ls"])
               for k, v in ABLATION_STYLE.items()}
    roc_label_x  = {"ionodgnn": 0.12, "ionodgnn_nograph": 0.08, "ionodgnn_noconditioning": 0.18, "ionodgnn_nohistory": 0.28, "persistence": 0.42}
    roc_y_offset = {"ionodgnn": 18, "ionodgnn_nograph": -20, "ionodgnn_noconditioning": -20, "ionodgnn_nohistory": -20, "persistence": -20}
    pr_label_x   = {"ionodgnn": 0.55, "ionodgnn_nograph": 0.58, "ionodgnn_noconditioning": 0.42, "ionodgnn_nohistory": 0.25, "persistence": 0.20}
    pr_y_offset  = {"ionodgnn": 18, "ionodgnn_nograph": -20, "ionodgnn_noconditioning": -20, "ionodgnn_nohistory": -20, "persistence": -20}
    plot_order = ["ionodgnn", "ionodgnn_nograph", "ionodgnn_noconditioning", "ionodgnn_nohistory", "persistence"]

    baseline = float(results_dict.get("persistence", next(iter(results_dict.values())))["_targets"].mean())

    def downsample(x, y, n=500):
        x_uniform = np.linspace(x.min(), x.max(), n)
        return x_uniform, np.interp(x_uniform, x, y)

    def place_score(ax, x_arr, y_arr, target_x, score_text, color, y_offset):
        idx = np.argmin(np.abs(x_arr - target_x))
        va = "bottom" if y_offset >= 0 else "top"
        ax.annotate(score_text, xy=(x_arr[idx], y_arr[idx]),
                    fontsize=scoresz, fontweight="bold", color=color,
                    xytext=(0, y_offset), textcoords="offset points", ha="center", va=va,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=color, lw=0.8, alpha=0.92),
                    arrowprops=dict(arrowstyle="-", color=color, lw=0.8), zorder=12)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    # --- ROC ---
    ax1.plot([0, 1], [0, 1], ls="--", color="#111111", lw=1.0, zorder=1)
    legend_entries = []
    for key in plot_order:
        if key not in results_dict or key not in mapping:
            continue
        p, t = results_dict[key]["_probs"], results_dict[key]["_targets"]
        if len(p) == 0 or len(np.unique(t)) < 2:
            continue
        fpr, tpr, _ = roc_curve(t, p)
        dn, c, ls = mapping[key]
        fpr_d, tpr_d = downsample(fpr, tpr)
        ax1.fill_between(fpr_d, tpr_d, alpha=0.08, color=c, zorder=1)
        ax1.plot(fpr_d, tpr_d, color=c, lw=2.6, ls=ls, zorder=2)
        place_score(ax1, fpr_d, tpr_d, roc_label_x[key], f"{roc_auc_score(t, p):.4f}", c, roc_y_offset[key])
        legend_entries.append((dn, c, ls))

    ax1.set_xlabel("False Positive Rate", fontsize=labelsz, fontweight="bold", color="#111111", labelpad=10)
    ax1.set_ylabel("True Positive Rate", fontsize=labelsz, fontweight="bold", color="#111111", labelpad=10)
    ax1.set_xlim(-0.02, 1.02); ax1.set_ylim(-0.02, 1.02); ax1.set_aspect("equal")
    ax1.xaxis.set_major_locator(mticker.MultipleLocator(0.2))
    ax1.yaxis.set_major_locator(mticker.MultipleLocator(0.2))
    ax1.tick_params(labelsize=ticksz, length=4, colors="#111111")
    ax1.grid(True, ls="--", alpha=0.25, color="#111111")
    ax1.set_title("ROC Curve", fontsize=subtitlesz, fontweight="bold", color="#111111", pad=14)

    # --- PR ---
    ax2.axhline(baseline, ls="--", color="#111111", lw=1.0, zorder=1)
    for key in plot_order:
        if key not in results_dict or key not in mapping:
            continue
        p, t = results_dict[key]["_probs"], results_dict[key]["_targets"]
        if len(p) == 0 or len(np.unique(t)) < 2:
            continue
        prec, rec, _ = precision_recall_curve(t, p)
        dn, c, ls = mapping[key]
        sort_idx = np.argsort(rec)
        rec_d, prec_d = downsample(rec[sort_idx], prec[sort_idx])
        ax2.fill_between(rec_d, prec_d, alpha=0.08, color=c, zorder=1)
        ax2.plot(rec_d, prec_d, color=c, lw=2.6, ls=ls, zorder=2)
        place_score(ax2, rec_d, prec_d, pr_label_x[key], f"{average_precision_score(t, p):.4f}", c, pr_y_offset[key])

    ax2.set_xlabel("Recall", fontsize=labelsz, fontweight="bold", color="#111111", labelpad=10)
    ax2.set_ylabel("Precision", fontsize=labelsz, fontweight="bold", color="#111111", labelpad=10)
    ax2.set_xlim(-0.02, 1.02); ax2.set_ylim(-0.02, 1.02); ax2.set_aspect("equal")
    ax2.xaxis.set_major_locator(mticker.MultipleLocator(0.2))
    ax2.yaxis.set_major_locator(mticker.MultipleLocator(0.2))
    ax2.tick_params(labelsize=ticksz, length=4, colors="#111111")
    ax2.grid(True, ls="--", alpha=0.25, color="#111111")
    ax2.set_title("Precision–Recall Curve", fontsize=subtitlesz, fontweight="bold", color="#111111", pad=14)

    handles = [Line2D([], [], color=c, ls=ls, lw=2.4, label=dn) for dn, c, ls in legend_entries]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles),
               fontsize=legendsz, frameon=False, columnspacing=1.5, handletextpad=0.5, bbox_to_anchor=(0.5, 1.02))
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    return fig


def plot_lead_time_degradation(results_dict: dict, save_path=None, fontsize: int = 12):
    """Skill versus forecast horizon for each ablation model, as three separate figures.

    Returns one 1x2 figure per metric group:
      - probabilistic scores (BSS, PR-AUC)
      - contingency detection (POD, FAR)
      - contingency skill (CSI, TSS)
    The contingency metrics are evaluated at the tuned operating threshold.
    If ``save_path`` is given, each group is written with a suffix (``_prob``,
    ``_detection``, ``_skill``) inserted before the extension.
    """
    sz = _ablation_sizes(fontsize)
    subtitlesz, labelsz, ticksz, legendsz = sz["subtitlesz"], sz["labelsz"], sz["ticksz"], sz["legendsz"]

    mapping = {k: (v["label"], v["color"], v["ls"], v["marker"])
               for k, v in ABLATION_STYLE.items() if k not in ("ionodgnn_nozerobase", "persistence")}
    persistence_color = PERSISTENCE_COLOR
    persistence_style = {"color": persistence_color, "ls": "--", "lw": 1.4, "marker": "D", "ms": 4,
                         "markerfacecolor": _lighter(persistence_color), "markeredgecolor": persistence_color,
                         "markeredgewidth": 1.2}
    plot_order = ["ionodgnn", "ionodgnn_nograph", "ionodgnn_noconditioning", "ionodgnn_nohistory"]
    groups = [
        ("prob", [("bss", "BSS", "BSS vs Forecast Horizon"),
                  ("pr_auc", "PR-AUC", "PR-AUC vs Forecast Horizon")]),
        ("detection", [("pod", "POD", "Probability of Detection vs Forecast Horizon"),
                       ("far", "FAR", "False Alarm Ratio vs Forecast Horizon")]),
        ("skill", [("csi", "CSI", "Critical Success Index vs Forecast Horizon"),
                   ("tss", "TSS", "True Skill Statistic vs Forecast Horizon")]),
    ]

    def _draw_panel(ax, metric_key, metric_short, metric_title, collect_legend):
        if "persistence" in results_dict:
            lead = results_dict["persistence"].get("lead_time_metrics", {})
            if lead:
                hs = sorted(lead.keys())
                ax.plot([lead[h]["minutes"] for h in hs], [lead[h].get(metric_key, 0) for h in hs], **persistence_style, zorder=1)
        for key in plot_order:
            if key not in results_dict or key not in mapping:
                continue
            lead = results_dict[key].get("lead_time_metrics", {})
            if not lead:
                continue
            dn, c, ls, mk = mapping[key]
            hs = sorted(lead.keys())
            mins = np.array([lead[h]["minutes"] for h in hs])
            vals = np.array([lead[h].get(metric_key, 0) for h in hs])
            is_full = key == "ionodgnn"
            stds = np.array([lead[h].get(f"{metric_key}_std", 0) for h in hs])
            if np.any(stds > 0):
                ax.fill_between(mins, vals - stds, vals + stds, color=c, alpha=0.12, zorder=1)
            ax.plot(mins, vals, color=c, ls=ls, lw=3.0 if is_full else 2.4, marker=mk, ms=7 if is_full else 5,
                    markerfacecolor=_lighter(c), markeredgecolor=c, markeredgewidth=1.5, zorder=3 if is_full else 2)
            if collect_legend:
                legend_entries.append((dn, c, ls, mk))
        ax.set_xlabel("Lead Time (min)", fontsize=labelsz, fontweight="bold", color="#111111", labelpad=10)
        ax.set_ylabel(metric_short, fontsize=labelsz, fontweight="bold", color="#111111", labelpad=10)
        ax.set_title(metric_title, fontsize=subtitlesz, fontweight="bold", color="#111111", pad=14)
        ax.tick_params(labelsize=ticksz, length=4, colors="#111111")
        ax.grid(True, ls="--", alpha=0.25, color="#111111")

    figs = []
    for suffix, metrics in groups:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
        legend_entries = []
        for col, (metric_key, metric_short, metric_title) in enumerate(metrics):
            _draw_panel(axes[col], metric_key, metric_short, metric_title, collect_legend=(col == 0))

        handles = [Line2D([], [], color=c, ls=ls, lw=2.4, marker=mk, ms=6,
                   markerfacecolor=_lighter(c), markeredgecolor=c, markeredgewidth=1.5, label=dn)
                   for dn, c, ls, mk in legend_entries]
        handles.append(Line2D([], [], color=persistence_color, ls="--", lw=1.4, marker="D", ms=4,
                       markerfacecolor=_lighter(persistence_color), markeredgecolor=persistence_color,
                       markeredgewidth=1.2, label="Persistence"))
        fig.legend(handles=handles, loc="upper center", ncol=len(handles),
                   fontsize=legendsz, frameon=False, columnspacing=1.5, handletextpad=0.5, bbox_to_anchor=(0.5, 1.02))
        plt.tight_layout(rect=[0, 0, 1, 0.93])
        if save_path:
            base, ext = os.path.splitext(str(save_path))
            fig.savefig(f"{base}_{suffix}{ext}", dpi=300, bbox_inches="tight")
        plt.show()
        figs.append(fig)

    return figs


def plot_ambiguous_comparison(results_dict: dict, save_path=None, bins: int = 15, fontsize: int = 12):
    """Predicted event probabilityhistograms on unverified and invalid segments."""
    sz = _ablation_sizes(fontsize)
    subtitlesz, labelsz, ticksz, legendsz, offsetsz = (
        sz["subtitlesz"], sz["labelsz"], sz["ticksz"], sz["legendsz"], sz["offsetsz"])

    order = ["ionodgnn", "ionodgnn_nozerobase"]
    hatches = {"ionodgnn": "///", "ionodgnn_nozerobase": ""}
    mapping = {k: (ABLATION_STYLE[k]["label"], ABLATION_STYLE[k]["color"], hatches[k]) for k in order}

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    titles = [
        "Unverified Segments\n(single-station coverage)",
        "Invalid Segments\n(cross-station disagreement)",
    ]
    keys = ["unverified_probs", "invalid_probs"]

    for col, (field, title) in enumerate(zip(keys, titles)):
        ax = axes[col]
        bin_edges = np.linspace(0, 1, bins + 1)
        bar_width = (bin_edges[1] - bin_edges[0]) / (len(order) + 0.4)
        for j, name in enumerate(order):
            res = results_dict.get(name)
            if res is None:
                continue
            data = res.get(field, np.array([]))
            if len(data) == 0:
                continue
            label_str, color, hatch = mapping[name]
            counts, _ = np.histogram(data, bins=bin_edges)
            centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
            offsets = centers + (j - 0.5) * bar_width
            ax.bar(offsets, counts, width=bar_width * 0.92, color=color, alpha=0.85,
                   edgecolor="#333333", linewidth=0.6, hatch=hatch, label=label_str)
        ax.axvline(0.5, color="#D64045", ls="--", lw=1.5, zorder=10)
        ax.set_xlabel("Probability of Event", fontsize=labelsz, fontweight="bold", color="#111111", labelpad=10)
        ax.set_ylabel("Count", fontsize=labelsz, fontweight="bold", color="#111111", labelpad=10)
        ax.set_title(title, fontsize=subtitlesz, fontweight="bold", color="#111111", pad=14)
        ax.ticklabel_format(axis="y", style="scientific", scilimits=(0, 0))
        ax.yaxis.get_offset_text().set_fontsize(offsetsz)
        ax.tick_params(labelsize=ticksz, length=4, colors="#111111")
        ax.grid(True, axis="y", ls="--", alpha=0.25, color="#111111")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(order),
               fontsize=legendsz, frameon=False, columnspacing=2.0, handletextpad=0.5, bbox_to_anchor=(0.5, 1.02))
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    return fig

def print_all_node_table(results_dict: dict) -> None:
    """Print overall test metrics for every model in ``results_dict``."""
    print("\n" + "=" * 80)
    print("Overall Performance")
    print("=" * 80)
    print(f"{'Model':<30} {'BSS':>8} {'ROC-AUC':>8} {'PR-AUC':>8} {'POD':>7} {'FAR':>7} {'CSI':>7}")
    print("-" * 80)
    for name, res in results_dict.items():
        print(f"{name:<30} {res['bss']:>8.4f} {res['roc_auc']:>8.4f} {res['pr_auc']:>8.4f} "
              f"{res['pod']:>7.3f} {res['far']:>7.3f} {res['csi']:>7.3f}")
    print("=" * 80)


# Variants that cannot produce a no-history forecast, so their no-history node
# numbers are not a meaningful comparison. Listed last, for reference only.
_NO_NOHIST_CAPABILITY = ("ionodgnn_noconditioning", "persistence")


def _get_nohist(res: dict):
    """Read the no-history metrics, falling back to the legacy 'new_node' key
    for results pickles saved before the rename."""
    return res.get("nohist_node", res.get("new_node"))


def print_nohist_node_table(results_dict: dict, interp_results: dict | None = None) -> None:
    """Print metrics restricted to no-history nodes.

    No-history nodes appear only in the forecast window, so the meaningful
    comparison is against spatial interpolation, not the model variants that
    have no no-history mechanism. The w/o-conditioning and persistence variants
    are listed last as reference only.

    Args:
        results_dict:   {name: results} from the ablation run (uses
                        res["nohist_node"]).
        interp_results: optional {"idw": metrics, "kriging": metrics, ...} from
                        evaluate_nohist_node_interp; added as spatial baselines.
    """
    def _row(label, m):
        if m is None:
            print(f"{label:<30} {'N/A':>8} {'N/A':>8} {'N/A':>8} {'N/A':>7} {'N/A':>7} {'N/A':>7}")
        else:
            bss = m.get('bss')
            bss_str = f"{bss:>8.4f}" if bss is not None else f"{'N/A':>8}"
            print(f"{label:<30} {bss_str} {m['roc_auc']:>8.4f} {m['pr_auc']:>8.4f} "
                  f"{m['pod']:>7.3f} {m['far']:>7.3f} {m['csi']:>7.3f}")

    print("\n" + "=" * 80)
    print("Performance on No-History Nodes (held-out IPPs)")
    print("=" * 80)
    print(f"{'Method':<30} {'BSS':>8} {'ROC-AUC':>8} {'PR-AUC':>8} {'POD':>7} {'FAR':>7} {'CSI':>7}")
    print("-" * 80)

    # Capable models first (everything except the reference-only variants).
    for name, res in results_dict.items():
        if name in _NO_NOHIST_CAPABILITY:
            continue
        _row(ABLATION_STYLE.get(name, {}).get("label", name), _get_nohist(res))

    # Spatial interpolation baselines (from evaluate_nohist_node_interp).
    if interp_results:
        for key, label in (("idw", "IDW"), ("kriging", "Ordinary kriging")):
            if key in interp_results:
                _row(label, interp_results[key])

    # Reference only: these variants cannot forecast no-history nodes.
    refs = [(n, results_dict[n]) for n in _NO_NOHIST_CAPABILITY if n in results_dict]
    if refs:
        print("-" * 80)
        print("Reference only (no no-history mechanism, comparison not meaningful):")
        for name, res in refs:
            _row(ABLATION_STYLE.get(name, {}).get("label", name), _get_nohist(res))
    print("=" * 80)

#========================================================================

# Coverage Dropout Analysis
#========================================================================
def _xy_dynamic(results, drop_fractions, pool, mk):
    """Sorted (x%, y) arrays for one pool/metric, skipping undefined fractions."""
    xs, ys = [], []
    for f in drop_fractions:
        if f in results and results[f][pool] is not None:
            xs.append(f * 100.0)
            ys.append(results[f][pool][mk])
    return np.array(xs, dtype=float), np.array(ys, dtype=float)

def plot_dropout_vs_interp(results, drop_fractions, fontsize=12, save_path=None):
    set_pltstyle(fontsize)
    METRICS = [("bss", "BSS"), ("pr_auc", "PR-AUC")]
    C_RET, C_DRP, C_IDW, C_KRIG = "#3F007D", "#9E7FC6", "#1B9E77", "#E6820A"
    
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.6))
    for ax, (mk, ylab) in zip(axes, METRICS):
        x, y = _xy_dynamic(results, drop_fractions, "model_ret", mk)
        ax.plot(x, y, "o-", color=C_RET, label="IonoDGNN (retained)")
        x, y = _xy_dynamic(results, drop_fractions, "model_drp", mk)
        ax.plot(x, y, "s-", color=C_DRP, label="IonoDGNN (dropped)")
        x, y = _xy_dynamic(results, drop_fractions, "idw", mk)
        ax.plot(x, y, "^-", color=C_IDW, label="IDW")
        x, y = _xy_dynamic(results, drop_fractions, "krig", mk)
        if x.size:
            ax.plot(x, y, "v-", color=C_KRIG, label="Kriging")
            
        ax.set_xlabel("History nodes dropped (%)")
        ax.set_ylabel(ylab)
        ax.set_xticks([f * 100.0 for f in drop_fractions])
        ax.grid(True, alpha=0.3)
        ax.legend()
        
    fig.suptitle("Coverage dropout: IonoDGNN vs spatial interpolation", fontsize=15)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved: {save_path}")
    plt.show()

#========================================================================


# 3: Event example summary figure (paper)
#========================================================================
def plot_event_summary_for_case(
    event,
    dataset,
    model,
    cfg,
    device,
    main_title,
    lead_step=11,
    sample_times=None,
    sample_times_local=True,
    sample_stride_minutes=30,
    sample_count=4,
    save_path=None,
    fontsize=12,
    sgt_offset=pd.Timedelta(hours=8),
    roti_band_mode="std",
    k_edges=4,
    grid_res=0.5,
    threshold=0.5,
):
    """Static four-row event summary that mirrors make_event_prediction_animation.

    Rows: (1) P(event) snapshot maps, (2) ROTI snapshot maps, (3) TP/TN/FP/FN score
    bars with predicted/true event lines, (4) mean ROTI with its band. Snapshots and
    timeseries are produced by the animation's own helpers (run_event_inference,
    build_event_timeseries, build_snapshot_frame), so this figure and the MP4 always
    agree, including the finite + train-label IPP masking.

    ``event`` is the {'start', 'end'} window dict to run inference over; ``dataset`` is
    the full pipeline dict. No MP4 is read: the figure is built from live inference.
    ``save_path`` defaults to ``ev<YYYYMMDD>_summary.png`` in the current directory.
    """
    from pathlib import Path

    import matplotlib
    import matplotlib.dates as mdates
    import matplotlib.patches as mpatches
    from matplotlib.collections import LineCollection
    from matplotlib.gridspec import GridSpec
    from matplotlib.colors import Normalize
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import cartopy.mpl.ticker

    from source.anim_funs import (
        run_event_inference,
        tight_extent_from_masks,
        build_event_timeseries,
        build_snapshot_frame,
    )

    # Keep text editable in vector output.
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42
    matplotlib.rcParams["svg.fonttype"] = "none"

    event_date = pd.Timestamp(event["start"]).strftime("%Y%m%d")

    # Inference over the event window (dataset is the full pipeline dict).
    df_window, _edge_cache = run_event_inference(
        event=event,
        gnn_target_model=model,
        dataset=dataset,
        metadata=dataset["metadata"],
        config=cfg,
        device=device,
    )
    if df_window.empty:
        raise ValueError(f"No inference rows were produced for {event_date}")

    # Font sizes follow the animation exactly.
    set_pltstyle(fontsize)
    titlesz, subtitlesz, labelsz, ticksz, legendsz = (
        fontsize + 2.5, fontsize + 2, fontsize + 1, fontsize + 1, fontsize + 1,
    )

    # Shared event-window timeseries (identical numbers to the MP4).
    tsd = build_event_timeseries(
        df_window, lead_step, sgt_offset=sgt_offset, roti_band_mode=roti_band_mode,
        threshold=threshold,
    )
    anim_df = tsd["anim_df"]
    ts_times, ts_times_md = tsd["ts_times"], tsd["ts_times_md"]
    ts_tp, ts_tn, ts_fp, ts_fn = tsd["ts_tp"], tsd["ts_tn"], tsd["ts_fp"], tsd["ts_fn"]
    ts_pred_event, ts_truth_event = tsd["ts_pred_event"], tsd["ts_truth_event"]
    ts_roti_mean = tsd["ts_roti_mean"]
    ts_roti_band_lo, ts_roti_band_hi = tsd["ts_roti_band_lo"], tsd["ts_roti_band_hi"]
    roti_band_label = tsd["roti_band_label"]
    roti_norm = tsd["roti_norm"]
    prob_norm = Normalize(vmin=0.0, vmax=1.0)

    # Map extent / grid (same helper as the animation).
    sta_pos = {"ntus": (1.3458, 103.6788), "sin1": (1.3408, 103.6675)}
    proj = ccrs.PlateCarree()
    lon_min, lon_max, lat_min, lat_max, _ = tight_extent_from_masks(sta_pos, pad=1.5)
    lat_edges = np.arange(lat_min, lat_max + grid_res, grid_res)
    lon_edges = np.arange(lon_min, lon_max + grid_res, grid_res)

    # Resolve snapshot times from the lead-step target datetimes.
    target_dts = anim_df["datetime"].drop_duplicates().sort_values()
    if target_dts.empty:
        raise ValueError(f"No target datetimes found for lead_step={lead_step}")

    if sample_times is not None:
        resolved = []
        for t in sample_times:
            parsed = pd.Timestamp(t)
            if sample_times_local:
                parsed = parsed - sgt_offset
            closest = target_dts.loc[(target_dts - parsed).abs().idxmin()]
            snap_t = pd.Timestamp(closest).floor("5min")
            if snap_t not in resolved:
                resolved.append(snap_t)
        sample_times_resolved = resolved
    else:
        step = max(1, int(sample_stride_minutes // 5))
        positions = [min(i * step, len(target_dts) - 1) for i in range(sample_count)]
        sample_times_resolved = [pd.Timestamp(target_dts.iloc[p]).floor("5min") for p in positions]

    num_cols = len(sample_times_resolved)

    # Figure layout.
    fig = plt.figure(figsize=(18.5, 13.5), dpi=120)
    gs_main = GridSpec(
        2, 1, figure=fig, height_ratios=[2.3, 1.7], hspace=0.25,
        top=0.90, bottom=0.06, left=0.05, right=0.88,
    )
    gs_maps = gs_main[0].subgridspec(2, num_cols, hspace=0.30, wspace=0.06)
    gs_ts = gs_main[1].subgridspec(2, 1, hspace=0.35)

    prob_axes = [fig.add_subplot(gs_maps[0, i], projection=proj) for i in range(num_cols)]
    roti_axes = [fig.add_subplot(gs_maps[1, i], projection=proj) for i in range(num_cols)]
    ax_score = fig.add_subplot(gs_ts[0, 0])
    ax_roti = fig.add_subplot(gs_ts[1, 0], sharex=ax_score)

    def _style_map(ax):
        ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=proj)
        ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#e8f1fa", zorder=0)
        ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="white", zorder=0)
        ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.9, edgecolor="black", zorder=1)
        gl = ax.gridlines(draw_labels=False, linewidth=0.4, color="#111111", alpha=0.25, linestyle="--", zorder=1.5)
        gl.xlocator = mticker.MultipleLocator(2)
        gl.ylocator = mticker.MultipleLocator(2)
        ax.set_xticks([98, 102, 106, 110], crs=proj)
        ax.set_yticks([-6, -4, -2, 0, 2, 4, 6, 8], crs=proj)
        ax.xaxis.set_major_formatter(cartopy.mpl.ticker.LongitudeFormatter())
        ax.yaxis.set_major_formatter(cartopy.mpl.ticker.LatitudeFormatter())
        ax.tick_params(axis="both", which="major", labelsize=ticksz, colors="#111111", length=4, width=1.5)
        for spine in ax.spines.values():
            spine.set_linewidth(1.5)

    def _time_style(ax, show_xlabel=False):
        ax.set_xlim(ts_times[0], ts_times[-1])
        ax.xaxis.set_major_locator(mdates.HourLocator(interval=1))
        ax.xaxis.set_minor_locator(mdates.MinuteLocator(byminute=[30]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.tick_params(axis="x", which="major", length=5, labelsize=ticksz, colors="#111111")
        ax.tick_params(axis="x", which="minor", length=3, labelsize=0, colors="#888888")
        if show_xlabel:
            ax.set_xlabel("Local Time (SGT)", fontsize=subtitlesz, fontweight="bold", color="#111111")

    # Colorbars anchored to the last snapshot column.
    cax_prob = inset_axes(
        prob_axes[-1], width="5%", height="100%", loc="center right",
        bbox_to_anchor=(0.14, 0.0, 1.0, 1.0), bbox_transform=prob_axes[-1].transAxes, borderpad=0.5,
    )
    cax_roti = inset_axes(
        roti_axes[-1], width="5%", height="100%", loc="center right",
        bbox_to_anchor=(0.14, 0.0, 1.0, 1.0), bbox_transform=roti_axes[-1].transAxes, borderpad=0.5,
    )
    sm_prob = plt.cm.ScalarMappable(cmap="turbo", norm=prob_norm)
    sm_prob.set_array([])
    sm_roti = plt.cm.ScalarMappable(cmap="inferno", norm=roti_norm)
    sm_roti.set_array([])

    for ax, snap_t in zip(prob_axes, sample_times_resolved):
        _style_map(ax)
        lt = pd.Timestamp(snap_t) + sgt_offset
        ax.set_title(f'{lt.strftime("%H:%M")} LT', fontsize=subtitlesz, fontweight="semibold", color="#111111", pad=8)
    for ax, snap_t in zip(roti_axes, sample_times_resolved):
        _style_map(ax)
        lt = pd.Timestamp(snap_t) + sgt_offset
        ax.set_title(f'{lt.strftime("%H:%M")} LT', fontsize=subtitlesz, fontweight="semibold", color="#111111", pad=8)

    for ax, row_label in ((prob_axes[0], "Prediction"), (roti_axes[0], "ROTI")):
        ax.annotate(
            row_label, xy=(0, 0.5), xytext=(-35, 0), xycoords="axes fraction",
            textcoords="offset points", rotation=90, ha="right", va="center",
            fontsize=subtitlesz, fontweight="bold", color="#111111",
        )

    # Snapshot maps (frames come from the shared builder -> identical masking to MP4).
    for idx, snap_t in enumerate(sample_times_resolved):
        frame = build_snapshot_frame(anim_df, snap_t, lat_edges, lon_edges, k_edges=k_edges)
        if frame is None:
            continue
        lat, lon = frame["lat"], frame["lon"]
        prob, roti = frame["prob"], frame["roti"]
        is_nohist = frame["is_nohist"]
        old = ~is_nohist

        prob_axes[idx].pcolormesh(
            lon_edges, lat_edges, frame["grid_prob"], cmap="turbo", norm=prob_norm,
            transform=proj, alpha=0.75, zorder=2, shading="flat",
        )
        roti_axes[idx].pcolormesh(
            lon_edges, lat_edges, frame["grid_roti"], cmap="inferno", norm=roti_norm,
            transform=proj, alpha=0.75, zorder=2, shading="flat",
        )

        ei = frame["edges"]
        if ei.shape[1] > 0:
            segs = np.stack([
                np.column_stack([lon[ei[0]], lat[ei[0]]]),
                np.column_stack([lon[ei[1]], lat[ei[1]]]),
            ], axis=1)
            prob_axes[idx].add_collection(
                LineCollection(segs, colors=(0.10, 0.55, 0.10, 0.35), linewidths=1.0, transform=proj, zorder=3))
            roti_axes[idx].add_collection(
                LineCollection(segs, colors=(0.10, 0.55, 0.10, 0.35), linewidths=1.0, transform=proj, zorder=3))

        prob_axes[idx].scatter(lon[old], lat[old], c=prob[old], cmap="turbo", norm=prob_norm, s=80, edgecolors="black", linewidths=1.0, transform=proj, zorder=4)
        prob_axes[idx].scatter(lon[is_nohist], lat[is_nohist], c=prob[is_nohist], cmap="turbo", norm=prob_norm, s=100, marker="D", edgecolors="black", linewidths=1.0, transform=proj, zorder=5)
        roti_axes[idx].scatter(lon[old], lat[old], c=roti[old], cmap="inferno", norm=roti_norm, s=80, edgecolors="black", linewidths=1.0, transform=proj, zorder=4)
        roti_axes[idx].scatter(lon[is_nohist], lat[is_nohist], c=roti[is_nohist], cmap="inferno", norm=roti_norm, s=100, marker="D", edgecolors="black", linewidths=1.0, transform=proj, zorder=5)

        for slat, slon in sta_pos.values():
            prob_axes[idx].scatter([slon], [slat], s=80, c="red", marker="^", transform=proj, zorder=8, linewidths=0)
            roti_axes[idx].scatter([slon], [slat], s=80, c="red", marker="^", transform=proj, zorder=8, linewidths=0)

    # Sample-time markers on the timeseries panels (drawn once).
    for snap_t in sample_times_resolved:
        line_t = pd.Timestamp(snap_t) + sgt_offset
        ax_score.axvline(line_t, color="#555555", lw=1.6, ls="--", alpha=0.65)
        ax_roti.axvline(line_t, color="#555555", lw=1.6, ls="--", alpha=0.65)

    # Row 3: score bars + event lines.
    _score_bw = float(np.median(np.diff(ts_times_md))) * 0.80 if len(ts_times_md) > 1 else 1.0
    _score_ymax = float(np.nanmax(ts_tp + ts_tn + ts_fp + ts_fn)) * 1.15
    if _score_ymax == 0:
        _score_ymax = 10.0
    ax_score.set_ylim(0, _score_ymax)
    ax_score.set_ylabel("Number of LoS", fontsize=subtitlesz, fontweight="bold", color="#111111")
    ax_score.tick_params(axis="y", labelsize=ticksz, colors="#111111")
    ax_score.spines["top"].set_visible(False)
    ax_score.spines["right"].set_visible(False)
    ax_score.yaxis.grid(True, lw=0.4, color="0.85", zorder=0)
    ax_score.set_axisbelow(True)
    ax_score.xaxis_date()
    _time_style(ax_score, show_xlabel=False)

    layer_data = {
        "tp": (ts_tp, np.zeros_like(ts_tp), "#2d8a4e"),
        "tn": (ts_tn, ts_tp, "#378add"),
        "fp": (ts_fp, ts_tp + ts_tn, "#e24b4a"),
        "fn": (ts_fn, ts_tp + ts_tn + ts_fp, "#ef9f27"),
    }
    for values, bottoms, color in layer_data.values():
        ax_score.bar(ts_times_md, values, bottom=bottoms, width=_score_bw, color=color, edgecolor="none", zorder=3)

    ax_score.plot(ts_times_md, ts_pred_event, color="#111111", lw=1.8, marker="o", ms=3, zorder=5)
    ax_score.plot(ts_times_md, ts_truth_event, color="#555555", lw=1.8, marker="o", ms=3, ls="--", zorder=5)
    ax_score.legend(handles=[
        mpatches.Patch(color="#2d8a4e", label="TP (True Event)"),
        mpatches.Patch(color="#378add", label="TN (True Quiet)"),
        mpatches.Patch(color="#e24b4a", label="FP (False Alarm)"),
        mpatches.Patch(color="#ef9f27", label="FN (Missed Event)"),
        Line2D([0], [0], color="#111111", lw=1.8, marker="o", ms=3, label="Pred Events"),
        Line2D([0], [0], color="#555555", lw=1.8, marker="o", ms=3, ls="--", label="Real Events"),
    ], fontsize=legendsz, ncol=6, loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=False, handlelength=1.2, handletextpad=0.4, columnspacing=0.8)

    # Row 4: mean ROTI + band.
    _time_style(ax_roti, show_xlabel=True)
    ax_roti.set_ylabel("Mean ROTI (TECU/min)", fontsize=subtitlesz, fontweight="bold", color="#111111")
    ax_roti.tick_params(axis="y", labelsize=ticksz, colors="#111111")
    ax_roti.spines["top"].set_visible(False)
    ax_roti.spines["right"].set_visible(False)
    ax_roti.yaxis.grid(True, lw=0.4, color="0.85", zorder=0)
    ax_roti.set_axisbelow(True)

    ax_roti.fill_between(ts_times_md, ts_roti_band_lo, ts_roti_band_hi, facecolor="#e6a8a0", alpha=0.5, zorder=2)
    ax_roti.plot(ts_times_md, ts_roti_mean, color="#c0392b", lw=1.8, marker="o", ms=3, zorder=5)
    ax_roti.set_ylim(bottom=0)
    ax_roti.legend(handles=[
        Line2D([0], [0], color="#c0392b", lw=1.8, marker="o", ms=3, label="Mean ROTI"),
        mpatches.Patch(color="#e6a8a0", alpha=0.5, label=roti_band_label),
    ], fontsize=legendsz, loc="upper right", frameon=False)

    # Bold the hour tick labels that land on a snapshot time so the snapshots read
    # clearly on the timeseries axes.
    snap_lt_md = mdates.date2num([pd.Timestamp(s) + sgt_offset for s in sample_times_resolved])
    _tol = 1.0 / 24.0 / 60.0  # 1 minute in date units

    def _bold_snapshot_ticks(ax):
        for pos, lbl in zip(ax.get_xticks(), ax.get_xticklabels()):
            if np.any(np.abs(pos - snap_lt_md) < _tol):
                lbl.set_fontweight("bold")
                lbl.set_color("#111111")

    fig.canvas.draw()  # realize tick labels before restyling
    _bold_snapshot_ticks(ax_score)
    _bold_snapshot_ticks(ax_roti)

    # Titles, shared legend, colorbars.
    fig.text(0.5, 0.985, main_title, ha="center", va="top", fontsize=titlesz, fontweight="bold", color="#111111")
    fig.legend(handles=[
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#0C0A0A", markeredgecolor="black", markersize=10, label="Node"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="#0C0A0A", markeredgecolor="black", markersize=10, label="No-history Node"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="red", markeredgecolor="k", markersize=8, label="Station"),
        Line2D([0], [0], color=(0.10, 0.55, 0.10), lw=1.8, label="Edge"),
    ], loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=4, frameon=False, fontsize=legendsz, handletextpad=0.5, columnspacing=2.5)

    prob_cb = fig.colorbar(sm_prob, cax=cax_prob)
    prob_cb.ax.tick_params(labelsize=ticksz, width=1.5, length=4, colors="#111111")
    prob_cb.set_label("Probability of Event", fontsize=labelsz, color="#111111")
    prob_cb.outline.set_edgecolor("#111111")
    prob_cb.outline.set_linewidth(1.5)

    roti_cb = fig.colorbar(sm_roti, cax=cax_roti)
    roti_cb.ax.tick_params(labelsize=ticksz, width=1.5, length=4, colors="#111111")
    roti_cb.set_label("ROTI (TECU/min)", fontsize=labelsz, color="#111111")
    roti_cb.outline.set_edgecolor("#111111")
    roti_cb.outline.set_linewidth(1.5)

    # Save both an editable vector and a raster copy.
    if save_path is None:
        save_path = Path(f"ev{event_date}_summary.png")
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(save_path.with_suffix(".svg"), bbox_inches="tight")
    print(f"Saved editable vector summary to: {save_path.with_suffix('.svg')}")
    fig.savefig(save_path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    print(f"Saved raster image summary to: {save_path.with_suffix('.png')}")

    return fig

