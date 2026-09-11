"""
----------------------------------------------------
@file: anim_funs.py
@author: Mert-chan
@date: 2026-06-29 (Updated)
@brief: IonoDGNN animation functions (graph snapshots over time)
        and event-based prediction animations.
----------------------------------------------------
"""

from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize, LinearSegmentedColormap, PowerNorm
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from matplotlib.transforms import blended_transform_factory
from IPython.display import HTML, display

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.mpl.ticker
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER

import torch
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter
from tqdm import tqdm
import imageio_ffmpeg

from source.visual_fun import set_pltstyle

# Force Matplotlib to use the FFmpeg binary downloaded by pip
mpl.rcParams['animation.ffmpeg_path'] = imageio_ffmpeg.get_ffmpeg_exe()


# =============================================================================
# Helper Utilities (Geometry & Spatial)
# =============================================================================

def compute_frame_edges(lat, lon, k=2):
    """Computes KNN edges for visualization."""
    if len(lat) <= 1:
        return np.empty((2, 0), dtype=np.int64)
    coords = np.column_stack([lat, lon])
    tree = cKDTree(coords)
    k_act = min(k + 1, len(lat))
    _, idx = tree.query(coords, k=k_act)
    pairs = set()
    for i, row in enumerate(idx):
        for j in row[1:]:
            pairs.add((min(i, int(j)), max(i, int(j))))
    return np.array(sorted(pairs), dtype=np.int64).T if pairs else np.empty((2, 0), dtype=np.int64)


def make_nn_grid(lat, lon, values, lat_edges, lon_edges, sigma=2.0, grid_res=0.5):
    """Interpolates sparse points to a grid using Nearest Neighbor + Gaussian smoothing."""
    if len(lat) == 0:
        return np.ma.masked_all((len(lat_edges)-1, len(lon_edges)-1))
    lon_centers = 0.5 * (lon_edges[:-1] + lon_edges[1:])
    lat_centers = 0.5 * (lat_edges[:-1] + lat_edges[1:])
    glon, glat = np.meshgrid(lon_centers, lat_centers)
    tree = cKDTree(np.column_stack([lat, lon]))
    dist, idx = tree.query(np.column_stack([glat.ravel(), glon.ravel()]))
    nn_vals = values[idx].reshape(glat.shape)
    dist = dist.reshape(glat.shape)
    max_dist = 1.5 * grid_res
    raw = np.where(dist <= max_dist, nn_vals, np.nan)
    mask = np.isnan(raw)
    filled = np.where(mask, 0.0, raw)
    weight = (~mask).astype(float)
    smooth_val = gaussian_filter(filled, sigma=sigma)
    smooth_w = gaussian_filter(weight, sigma=sigma)
    result = np.where(smooth_w > 0.05, smooth_val / np.maximum(smooth_w, 1e-10), np.nan)
    return np.ma.masked_invalid(result)


def central_angle_for_elev(elev_deg, re_m, hion_km):
    e = np.deg2rad(elev_deg)
    Rs = re_m + hion_km * 1e3
    return float(max(np.arccos(np.clip((re_m / Rs) * np.cos(e), -1, 1)) - e, 0.0))


def circle_latlon(lat0, lon0, psi, n=361):
    lat0 = np.deg2rad(lat0)
    lon0 = np.deg2rad(lon0)
    az = np.linspace(0, 2 * np.pi, n)
    sl0, cl0 = np.sin(lat0), np.cos(lat0)
    sp, cp = np.sin(psi), np.cos(psi)
    lat = np.arcsin(sl0 * cp + cl0 * sp * np.cos(az))
    lon = lon0 + np.arctan2(np.sin(az) * sp * cl0, cp - sl0 * np.sin(lat))
    return np.rad2deg(lat), ((np.rad2deg(lon) + 540) % 360 - 180)


def tight_extent_from_masks(sta_pos, elev_min_deg=30.0, hion_km=450.0, pad=0.35):
    """Calculates map boundaries based on stations' elevation masks."""
    RE = 6371e3
    psi = central_angle_for_elev(elev_min_deg, RE, hion_km)
    lats, lons = [], []
    for slat, slon in sta_pos.values():
        a, b = circle_latlon(slat, slon, psi, 361)
        lats.append(a)
        lons.append(b)
    lats = np.concatenate(lats)
    lons = np.concatenate(lons)
    l360 = (lons + 360) % 360
    l360s = np.sort(l360)
    gaps = np.diff(np.r_[l360s, l360s[0] + 360])
    k = int(np.argmax(gaps))
    start = l360s[(k + 1) % len(l360s)]
    end = l360s[k] + 360
    lon_min = ((start + 540) % 360) - 180
    lon_max = ((end + 540) % 360) - 180
    return lon_min - pad, lon_max + pad, float(lats.min()) - pad, float(lats.max()) + pad, psi


def get_error_cmap(opaque=False):
    """Generates the piecewise OWR (Orange-White-Red) signed error colormap."""
    _n_err = 256
    _idx_neg_half = int(round(0.5 / 2.0 * (_n_err - 1)))   # v = -0.5
    _idx_pos_half = int(round(1.5 / 2.0 * (_n_err - 1)))   # v = +0.5
    _err_rgba = np.ones((_n_err, 4))
    _err_rgba[:, 3] = 1.0 if opaque else 0.0

    # Left ramp: orange (1.0, 0.55, 0.0, a=1) -> white (1,1,1, a=0)
    _n_left = _idx_neg_half + 1
    _err_rgba[:_n_left, 0] = 1.0
    _err_rgba[:_n_left, 1] = np.linspace(0.55, 1.0, _n_left)
    _err_rgba[:_n_left, 2] = np.linspace(0.0, 1.0, _n_left)
    if not opaque:
        _err_rgba[:_n_left, 3] = np.linspace(1.0, 0.0, _n_left)

    # Right ramp: white (1,1,1, a=0) -> red (1,0,0, a=1)
    _n_right = _n_err - _idx_pos_half
    _err_rgba[_idx_pos_half:, 0] = 1.0
    _err_rgba[_idx_pos_half:, 1] = np.linspace(1.0, 0.0, _n_right)
    _err_rgba[_idx_pos_half:, 2] = np.linspace(1.0, 0.0, _n_right)
    if not opaque:
        _err_rgba[_idx_pos_half:, 3] = np.linspace(0.0, 1.0, _n_right)

    name = "signed_err_owr_opaque" if opaque else "signed_err_owr"
    return LinearSegmentedColormap.from_list(name, _err_rgba)


def _style_cartopy_map(ax, proj, lon_min, lon_max, lat_min, lat_max, ticksz):
    """Common cartopy map styler."""
    ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=proj)
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#e8f1fa", zorder=0)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="white", zorder=0)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.9, edgecolor="black", zorder=1)
    
    gl = ax.gridlines(draw_labels=False, linewidth=0.4, color='#111111', alpha=0.25, linestyle='--', zorder=1.5)
    gl.xlocator = mticker.MultipleLocator(2)
    gl.ylocator = mticker.MultipleLocator(2)
    
    ax.set_xticks([98, 102, 106, 110], crs=proj)
    ax.set_yticks([-6, -4, -2, 0, 2, 4, 6, 8], crs=proj)
    ax.xaxis.set_major_formatter(cartopy.mpl.ticker.LongitudeFormatter())
    ax.yaxis.set_major_formatter(cartopy.mpl.ticker.LatitudeFormatter())
    ax.tick_params(axis='both', which='major', labelsize=ticksz, colors='#111111', length=4, width=1.5)
    
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)


# =============================================================================
# Graph Animation (Standard Feature Graph)
# =============================================================================

def make_graph_animation(
    features_list,
    node_metadata,
    edge_indices_list,
    normalizer,
    obs_feats,
    eph_feats,
    start_utc="2024-05-10 10:00:00",
    end_utc="2024-05-12 17:00:00",
    step=2,
    interval_ms=220,
    fontsize=12,
    base_path=None,
):
    sz = set_pltstyle(fontsize)
    labelsz = sz["labelsz"]
    ticksz  = sz["ticksz"]
    titlesz = sz["titlesz"]
    feature_vars = node_metadata.get("feature_vars", obs_feats + eph_feats)
    roti_fi = feature_vars.index("roti")
    dst_fi  = feature_vars.index("dst")

    def get_roti(feats):
        return normalizer.denormalize(feats[:, roti_fi], "roti")

    dt_arr = np.asarray(node_metadata["datetimes"])
    t0 = np.datetime64(pd.Timestamp(start_utc))
    t1 = np.datetime64(pd.Timestamp(end_utc))
    mask = (dt_arr >= t0) & (dt_arr <= t1)
    idx = np.where(mask)[0][::step]
    if idx.size == 0:
        raise ValueError("No snapshots in the requested time window.")

    roti_all = np.concatenate([get_roti(features_list[i]) for i in idx])
    roti_all = roti_all[np.isfinite(roti_all)]
    roti_vmin = max(0.0, float(roti_all.min()))
    roti_vmax = min(float(roti_all.max()), 1.0)
    if roti_vmax <= roti_vmin:
        roti_vmax = roti_vmin + 1e-6
    roti_norm = PowerNorm(gamma=1.0, vmin=roti_vmin, vmax=roti_vmax, clip=True)

    ts_times, ts_mean, ts_std, ts_dst = [], [], [], []
    for i in idx:
        roti_snap = get_roti(features_list[i])
        fin = roti_snap[np.isfinite(roti_snap)]
        ts_times.append(pd.Timestamp(dt_arr[i]))
        ts_mean.append(float(np.mean(fin)) if fin.size else np.nan)
        ts_std.append(float(np.std(fin))   if fin.size else np.nan)
        dst_norm = features_list[i][0, dst_fi]
        ts_dst.append(float(normalizer.denormalize(np.array([dst_norm]), "dst")[0]))

    ts_times    = np.array(ts_times)
    ts_mean     = np.array(ts_mean)
    ts_std      = np.array(ts_std)
    ts_dst      = np.array(ts_dst)
    ts_times_md = mdates.date2num(ts_times)

    all_pos = np.concatenate([node_metadata["positions"][i] for i in idx], axis=0)
    lat_min, lat_max = float(all_pos[:, 0].min()), float(all_pos[:, 0].max())
    lon_min, lon_max = float(all_pos[:, 1].min()), float(all_pos[:, 1].max())
    lat_mid = 0.5 * (lat_min + lat_max)
    lon_mid = 0.5 * (lon_min + lon_max)
    span = max(lat_max - lat_min, lon_max - lon_min)
    pad  = 0.8

    proj = ccrs.PlateCarree()
    fig  = plt.figure(figsize=(15.0, 7.5), dpi=100)

    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.1, 1.0],
                  left=0.05, right=0.97, bottom=0.18, top=0.94, wspace=0.38)
    gs_right = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], hspace=0.55)

    ax     = fig.add_subplot(gs[0, 0], projection=proj)
    ax_ts  = fig.add_subplot(gs_right[0])
    ax_dst = fig.add_subplot(gs_right[1])

    ax.set_extent([
        lon_mid - span / 2 - pad, lon_mid + span / 2 + pad,
        lat_mid - span / 2 - pad, lat_mid + span / 2 + pad,
    ], crs=proj)
    ax.add_feature(cfeature.OCEAN.with_scale("50m"),     facecolor="#e8f1fa", zorder=0)
    ax.add_feature(cfeature.LAND.with_scale("50m"),      facecolor="white",   zorder=0)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.9, edgecolor="black", zorder=1)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"),   linewidth=0.5, edgecolor="black", zorder=1)

    gl = ax.gridlines(crs=proj, draw_labels=False, linewidth=0.4,
                      color="#111111", alpha=0.25, linestyle="--")
    gl.xlocator = mticker.MultipleLocator(3)
    gl.ylocator = mticker.MultipleLocator(2)

    ax.set_xticks(np.arange(99, 112, 3), crs=proj)
    ax.set_yticks(np.arange(-6, 10, 2), crs=proj)
    ax.xaxis.set_major_formatter(LONGITUDE_FORMATTER)
    ax.yaxis.set_major_formatter(LATITUDE_FORMATTER)
    ax.tick_params(axis='both', labelsize=ticksz, colors='#111111', length=4, width=1.5)
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
    ax.set_title("Geodetic KNN Graph", fontsize=titlesz, color="#111111", pad=8)

    ann = ax.text(
        0.02, 0.98, "", transform=ax.transAxes, va="top", ha="left",
        fontsize=fontsize - 1, color="#111111",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="gray", alpha=0.85),
        zorder=10,
    )

    sc = ax.scatter([], [], s=100, c=[], cmap="jet", norm=roti_norm,
                    edgecolors="black", linewidths= 1.5,
                    transform=proj, zorder=6)

    cax  = inset_axes(ax, width="4%", height="100%", loc='center right',
                      bbox_to_anchor=(0.10, 0.0, 1.0, 1.0),
                      bbox_transform=ax.transAxes, borderpad=0.5)
    cbar = fig.colorbar(sc, cax=cax)
    cbar.ax.tick_params(labelsize=ticksz, width=1.5, length=4, colors="#111111")
    cbar.set_label("ROTI (TECU/min)", fontsize=labelsz, color="#111111")
    cbar.outline.set_edgecolor("#111111")
    cbar.outline.set_linewidth(1.5)

    ax.legend(
        handles=[
            Line2D([0], [0], marker='o', color='w',
                   markerfacecolor='#888888', markeredgecolor='black',
                   markersize=7, markeredgewidth=1.2, label='Node'),
            Line2D([0], [0], color=(0.10, 0.55, 0.10, 0.55), lw=1.75, label='KNN edge'),
        ],
        loc='lower left', frameon=False, fontsize=fontsize - 1, labelcolor='#111111',
    )

    def fmt_utc(x, pos):
        dt = mdates.num2date(x).replace(tzinfo=None)
        if dt.hour == 0 and dt.minute == 0:
            return f"{dt.strftime('%H:%M')}\nMay {dt.day}"
        return dt.strftime('%H:%M')

    _ts_yvals = np.concatenate([ts_mean - ts_std, ts_mean + ts_std])
    _ts_yvals = _ts_yvals[np.isfinite(_ts_yvals)]
    ax_ts.set_xlim(ts_times_md[0], ts_times_md[-1])
    _ts_ymin = max(0.0, float(_ts_yvals.min()) - 0.02)
    _ts_ymax = float(_ts_yvals.max()) + 0.02
    ax_ts.set_ylim(_ts_ymin, _ts_ymax + (_ts_ymax - _ts_ymin) * 0.22)
    ax_ts.set_ylabel("ROTI (TECU/min)", fontsize=labelsz - 1, color="#111111")
    ax_ts.tick_params(axis='both', labelsize=ticksz - 1, colors='#111111', length=4)
    ax_ts.yaxis.grid(True, lw=0.4, color='0.85', zorder=0)
    ax_ts.xaxis.grid(True, lw=0.4, color='0.85', zorder=0)
    ax_ts.set_axisbelow(True)
    ax_ts.spines['top'].set_visible(False)
    ax_ts.spines['right'].set_visible(False)
    ax_ts.xaxis.set_major_locator(mdates.HourLocator(interval=6))
    ax_ts.xaxis.set_major_formatter(mticker.FuncFormatter(fmt_utc))
    ax_ts.set_xlabel("UTC", fontsize=ticksz - 2, color='#111111', labelpad=4)
    ax_ts.legend(
        handles=[
            Line2D([0], [0], color='#c0392b', lw=2.0, marker='o', ms=4, label='Mean ROTI'),
            mpatches.Patch(facecolor='#e6a8a0', alpha=0.5, label='+/- 1 std (across LoS)'),
        ],
        fontsize=ticksz - 2, ncol=2, loc='lower center',
        bbox_to_anchor=(0.5, 1.01), frameon=False,
        handlelength=1.5, handletextpad=0.4, columnspacing=1.5,
    )

    ax_dst.set_xlim(ts_times_md[0], ts_times_md[-1])
    ax_dst.set_ylim(float(np.nanmin(ts_dst)) - 5, float(np.nanmax(ts_dst)) + 5)
    ax_dst.set_ylabel("Dst (nT)", fontsize=labelsz - 1, color="#111111")
    ax_dst.yaxis.grid(True, lw=0.4, color='0.85', zorder=0)
    ax_dst.xaxis.grid(True, lw=0.4, color='0.85', zorder=0)
    ax_dst.set_axisbelow(True)
    ax_dst.spines['top'].set_visible(False)
    ax_dst.spines['right'].set_visible(False)
    ax_dst.tick_params(axis='both', labelsize=ticksz - 1, colors='#111111', length=4)
    ax_dst.xaxis.set_major_locator(mdates.HourLocator(interval=6))
    ax_dst.xaxis.set_major_formatter(mticker.FuncFormatter(fmt_utc))
    ax_dst.set_xlabel("UTC", fontsize=ticksz - 2, color='#111111', labelpad=4)
    ax_dst.legend(
        handles=[Line2D([0], [0], color='tab:blue', lw=2.0, marker='o', ms=4, label='Dst Index')],
        fontsize=ticksz - 2, loc='lower center',
        bbox_to_anchor=(0.5, 1.01), frameon=False,
        handlelength=1.5, handletextpad=0.4,
    )

    ax_sgt = ax_dst.twiny()
    for sp in ['top', 'left', 'right']:
        ax_sgt.spines[sp].set_visible(False)
    ax_sgt.spines['bottom'].set_position(('outward', 48))
    ax_sgt.spines['bottom'].set_visible(False)
    ax_sgt.xaxis.set_ticks_position('bottom')
    ax_sgt.xaxis.set_label_position('bottom')
    ax_sgt.set_xlim(ts_times_md[0], ts_times_md[-1])
    ax_sgt.xaxis.set_major_locator(mdates.HourLocator(interval=6))

    def fmt_sgt(x, pos):
        dt = mdates.num2date(x).replace(tzinfo=None) + pd.Timedelta(hours=8)
        if dt.hour == 0 and dt.minute == 0:
            return f"{dt.strftime('%H:%M')}\nMay {dt.day}"
        return dt.strftime('%H:%M')

    ax_sgt.xaxis.set_major_formatter(mticker.FuncFormatter(fmt_sgt))
    ax_sgt.tick_params(axis='x', labelsize=ticksz - 2, colors='#555555', length=5)
    ax_sgt.set_xlabel("SGT (UTC+8)", fontsize=ticksz - 2, color='#555555', labelpad=4)

    fig.canvas.draw()
    ax_dst.plot([0, 1], [-0.32, -0.32], transform=ax_dst.transAxes,
                color='#cccccc', lw=0.8, clip_on=False)

    day_midnights = pd.date_range(
        start=pd.Timestamp(start_utc).ceil('D'),
        end=pd.Timestamp(end_utc),
        freq='D',
    )
    day_midnights_md = mdates.date2num(day_midnights)

    for ax_panel in [ax_ts, ax_dst]:
        for t_md in day_midnights_md:
            ax_panel.axvline(t_md, color='#aaaaaa', lw=1.0, ls='--', zorder=1, alpha=0.8)

    seg_bounds = np.concatenate([[ts_times_md[0]], day_midnights_md, [ts_times_md[-1]]])
    trans_ts = blended_transform_factory(ax_ts.transData, ax_ts.transAxes)
    for t_left, t_right in zip(seg_bounds[:-1], seg_bounds[1:]):
        t_mid = 0.5 * (t_left + t_right)
        day_num = mdates.num2date(t_left + 1e-6).replace(tzinfo=None).day
        ax_ts.text(
            t_mid, 0.93, f"May {day_num}",
            transform=trans_ts, ha='center', va='top',
            fontsize=ticksz - 2, color='#333333', fontweight='semibold',
        )

    roti_line, = ax_ts.plot([], [], color='#c0392b', lw=2.0, marker='o', ms=3, zorder=5)
    roti_vline = ax_ts.axvline(ts_times_md[0], color='#333333', lw=1.2, ls='--', alpha=0.7, zorder=6)
    roti_fill  = [None]
    dst_line,  = ax_dst.plot([], [], color='tab:blue', lw=2.0, marker='o', ms=3, zorder=5)
    dst_vline  = ax_dst.axvline(ts_times_md[0], color='#333333', lw=1.2, ls='--', alpha=0.7, zorder=6)
    edge_lines = []

    def update(k):
        nonlocal edge_lines
        snap_idx = int(idx[k])
        tstamp   = pd.to_datetime(dt_arr[snap_idx]).strftime("%Y-%m-%d %H:%M UTC")

        pos      = node_metadata["positions"][snap_idx]
        lat, lon = pos[:, 0], pos[:, 1]
        roti     = get_roti(features_list[snap_idx])
        ei       = edge_indices_list[snap_idx]

        for ln in edge_lines:
            ln.remove()
        edge_lines = []

        if ei.size > 0:
            for i, j in zip(ei[0], ei[1]):
                ln, = ax.plot([lon[i], lon[j]], [lat[i], lat[j]], transform=proj,
                              color=(0.10, 0.55, 0.10, 0.55), lw=1.75, ls="-", zorder=3)
                edge_lines.append(ln)

        sc.set_offsets(np.c_[lon, lat])
        sc.set_array(roti.astype(float))

        n_edges = ei.shape[1] if ei.ndim == 2 else 0
        ann.set_text(f"{tstamp}\nNodes: {lat.size} | Edges: {n_edges}")

        t_reveal = k + 1
        roti_line.set_data(ts_times_md[:t_reveal], ts_mean[:t_reveal])
        roti_vline.set_xdata([ts_times_md[k], ts_times_md[k]])
        dst_line.set_data(ts_times_md[:t_reveal], ts_dst[:t_reveal])
        dst_vline.set_xdata([ts_times_md[k], ts_times_md[k]])

        if roti_fill[0] is not None:
            roti_fill[0].remove()
            roti_fill[0] = None
        if t_reveal >= 2:
            roti_fill[0] = ax_ts.fill_between(
                ts_times_md[:t_reveal],
                ts_mean[:t_reveal] - ts_std[:t_reveal],
                ts_mean[:t_reveal] + ts_std[:t_reveal],
                facecolor='#e6a8a0', alpha=0.5, zorder=2,
            )

    mpl.rcParams["animation.embed_limit"] = 500
    ani = animation.FuncAnimation(fig, update, frames=len(idx),
                                   interval=interval_ms, blit=False)
    
    if base_path is not None:
        base_path = Path(base_path)
        anim_path = base_path / "visuals" / "anim" / "graph_animation_gannonsuperstorm.mp4"
        anim_path.parent.mkdir(parents=True, exist_ok=True)
        ani.save(str(anim_path), writer="ffmpeg", fps=max(1, 1000 // interval_ms))
        print(f"Animation saved to {anim_path} successfully.")
    else:
        display(HTML(ani.to_jshtml()))
        plt.close(fig)


# =============================================================================
# Event Prediction Inference & Animation
# =============================================================================

def run_event_inference(
    event, 
    gnn_target_model, 
    dataset, 
    metadata, 
    config, 
    device='cuda:0'
):
    """
    Runs model inference over a specific event window and returns a dataframe of predictions
    and an edge_cache for visualization.
    """
    from source.helpers.dataloaders import align_sample_nodes

    history_len = config['history_length']
    target_len = config['target_length']
    all_snaps = dataset['dataset'].snapshots
    datetimes = np.array(metadata['datetimes'], dtype='datetime64[m]')
    eph_start_idx = metadata['eph_start_idx']
    _denorm = metadata['normalizer']

    _kf = config['eph_feats']
    _lat_fi = _kf.index('ipp_lat')
    _lon_fi = _kf.index('ipp_lon')
    _roti_obs_idx = config['obs_feats'].index('roti')
    _dtec_obs_idx = config['obs_feats'].index('dtec')

    pad_left = np.timedelta64(history_len * 5, 'm')
    pad_right = np.timedelta64(target_len * 5, 'm')
    window_start = event['start'] - pad_left
    window_end = event['end'] + pad_right
    window_idx = np.where((datetimes >= window_start) & (datetimes <= window_end))[0]

    edge_cache = {}
    records = []

    with torch.no_grad():
        for tgt_idx in tqdm(window_idx, desc="  Inference", leave=False):
            hist_start = tgt_idx - history_len
            tgt_end = tgt_idx + target_len
            if hist_start < 0 or tgt_end > len(all_snaps):
                continue

            hist_indices = list(range(hist_start, tgt_idx))
            tgt_indices = list(range(tgt_idx, tgt_end))

            aligned = align_sample_nodes(
                history_snapshots=[all_snaps[i] for i in hist_indices],
                target_snapshots=[all_snaps[i] for i in tgt_indices],
                history_indices=hist_indices,
                target_indices=tgt_indices,
                eph_start_idx=eph_start_idx,
                identifiers_list=metadata['identifiers'],
            )

            tgt_ei = aligned['pred_edges'][0] if aligned['pred_edges'] else np.empty((2, 0), dtype=np.int64)
            edge_cache[tgt_indices[0]] = tgt_ei

            V_hist = torch.from_numpy(aligned['V_hist']).unsqueeze(0).to(device)
            hist_mask = torch.from_numpy(aligned['M_hist']).unsqueeze(0).to(device)

            E_hist = []
            for ei, ea in zip(aligned['hist_edges'], aligned['hist_edge_attrs']):
                ei_t = torch.from_numpy(ei).long().to(device)
                ea_t = torch.from_numpy(ea).float().to(device) if ea is not None else torch.empty(0, 0).to(device)
                E_hist.append((ei_t, ea_t))

            V_targ = torch.from_numpy(aligned['V_pred']).unsqueeze(0).to(device) if aligned['V_pred'] is not None else None

            E_targ = []
            for ei, ea in zip(aligned['pred_edges'], aligned['pred_edge_attrs']):
                ei_t = torch.from_numpy(ei).long().to(device)
                ea_t = torch.from_numpy(ea).float().to(device) if ea is not None else torch.empty(0, 0).to(device)
                E_targ.append((ei_t, ea_t))

            tgt_mask = torch.from_numpy(aligned['M_pred']).unsqueeze(0).to(device)
            _, probs = gnn_target_model(V_hist, E_hist, hist_mask, V_targ, E_targ, tgt_mask)

            hist_node_keys = aligned['hist_node_keys']
            node_key_to_unified_idx = aligned['node_key_to_unified_idx']

            is_nohist_node = np.zeros(aligned['N_union'], dtype=bool)
            for key, uidx in node_key_to_unified_idx.items():
                if key not in hist_node_keys:
                    is_nohist_node[uidx] = True

            V_targ_np = aligned['V_pred']

            for step in range(target_len):
                dt = datetimes[tgt_indices[step]]
                if dt < event['start'] or dt > event['end']:
                    continue

                probs_event = probs[0, step, :, 1].cpu().numpy()
                labels = aligned['target_labels'][step]
                ids = metadata['identifiers'][tgt_indices[step]]
                snap_x = all_snaps[tgt_indices[step]].x.detach().cpu().numpy()

                for n_local in range(ids.shape[0]):
                    key = (str(ids[n_local, 0]), str(ids[n_local, 1]), str(ids[n_local, 2]))
                    u = node_key_to_unified_idx.get(key)
                    if u is None:
                        continue

                    kf = V_targ_np[step, u]
                    lat = float(_denorm.denormalize(kf[_lat_fi:_lat_fi+1], 'ipp_lat')[0])
                    lon = float(_denorm.denormalize(kf[_lon_fi:_lon_fi+1], 'ipp_lon')[0])
                    roti_val = float(_denorm.denormalize(snap_x[n_local, _roti_obs_idx:_roti_obs_idx+1], 'roti')[0])
                    dtec_val = float(_denorm.denormalize(snap_x[n_local, _dtec_obs_idx:_dtec_obs_idx+1], 'dtec')[0])

                    records.append({
                        'datetime': pd.Timestamp(dt),
                        'station': key[0], 'constellation': key[1], 'sv': key[2],
                        'lat': lat, 'lon': lon,
                        'prob': float(probs_event[u]),
                        'label': int(labels[u]),
                        'lead_step': step,
                        'is_nohist': bool(is_nohist_node[u]),
                        'roti': roti_val, 'dtec': dtec_val,
                    })

    return pd.DataFrame(records), edge_cache


def build_event_timeseries(
    df_window,
    lead_step,
    sgt_offset=pd.Timedelta(hours=8),
    roti_band_mode='std',
    roti_vmax_cap=1.0,
    roti_gamma=1.0,
    threshold=0.5,
    roti_vmax_pct=98.0, # percentile for ROTI vmax clipping to make every event plot comparable with probability
):
    """
    Aggregate per-LoS predictions for one lead step into event-window timeseries arrays.

    Shared by make_event_prediction_animation and the paper summary figure so both use
    identical numbers. Only train-labelled nodes (label in {0, 1}) are counted, matching
    the maps. Times are shifted to local time by sgt_offset. A node is called an event
    when prob >= threshold; pass the tuned operating threshold to match the paper metrics
    (the default 0.5 is not the operating point).

    Returns a dict with the filtered anim_df, the local-time axis (as datetime64 and as
    Matplotlib date numbers), the stacked TP/TN/FP/FN counts, predicted/true event counts,
    the mean ROTI curve with its lower/upper band, the band label, and the ROTI PowerNorm.
    """
    anim_df = df_window[df_window['lead_step'] == lead_step].copy()
    df_ts_all = anim_df[anim_df['label'].isin([0, 1])].copy()
    df_ts_all['datetime_lt'] = df_ts_all['datetime'] + sgt_offset

    roti_all = df_ts_all['roti'].to_numpy()
    roti_all = roti_all[np.isfinite(roti_all)]
    if roti_all.size:
        roti_vmin = max(0.0, float(np.nanmin(roti_all)))
        roti_vmax = min(float(np.nanpercentile(roti_all, roti_vmax_pct)), roti_vmax_cap)
        if roti_vmax <= roti_vmin:
            roti_vmax = roti_vmin + 1e-6
    else:
        roti_vmin, roti_vmax = 0.0, roti_vmax_cap
    roti_norm = PowerNorm(gamma=roti_gamma, vmin=roti_vmin, vmax=roti_vmax, clip=True)

    ts = df_ts_all.groupby('datetime_lt').agg(n_event=('label', 'sum'), n_total=('label', 'count')).reset_index().sort_values('datetime_lt')

    def _score_group(g):
        pred = (g['prob'] >= threshold)
        lbl = g['label'] == 1
        r_vals = g['roti'].values
        r_fin = r_vals[np.isfinite(r_vals)]
        return pd.Series({
            'tp': int((pred & lbl).sum()), 'tn': int((~pred & ~lbl).sum()),
            'fp': int((pred & ~lbl).sum()), 'fn': int((~pred & lbl).sum()),
            'n_pred_event': int(pred.sum()),
            'roti_mean': float(np.mean(r_fin)) if r_fin.size else np.nan,
            'roti_std': float(np.std(r_fin)) if r_fin.size else np.nan,
            'roti_min': float(np.min(r_fin)) if r_fin.size else np.nan,
            'roti_max': float(np.max(r_fin)) if r_fin.size else np.nan,
        })

    score_ts = df_ts_all.groupby('datetime_lt').apply(_score_group, include_groups=False).reset_index()
    ts = ts.merge(score_ts, on='datetime_lt', how='left')

    ts_times = ts['datetime_lt'].values
    ts_times_md = mdates.date2num(ts_times.astype('datetime64[ms]').astype('O'))
    ts_roti_mean = ts['roti_mean'].values.astype(float)

    if roti_band_mode == 'minmax':
        band_lo, band_hi = ts['roti_min'].values.astype(float), ts['roti_max'].values.astype(float)
        band_label = 'min-max per LoS'
    else:
        band_lo = ts_roti_mean - ts['roti_std'].values.astype(float)
        band_hi = ts_roti_mean + ts['roti_std'].values.astype(float)
        band_label = '+/- 1 std (across LoS)'

    return dict(
        anim_df=anim_df,
        ts_times=ts_times,
        ts_times_md=ts_times_md,
        ts_tp=ts['tp'].values.astype(float),
        ts_tn=ts['tn'].values.astype(float),
        ts_fp=ts['fp'].values.astype(float),
        ts_fn=ts['fn'].values.astype(float),
        ts_pred_event=ts['n_pred_event'].values.astype(float),
        ts_truth_event=ts['n_event'].values.astype(float),
        ts_roti_mean=ts_roti_mean,
        ts_roti_band_lo=band_lo,
        ts_roti_band_hi=band_hi,
        roti_band_label=band_label,
        roti_norm=roti_norm,
    )


def build_snapshot_frame(anim_df, dt_target, lat_edges, lon_edges, k_edges=4):
    """
    Build the per-snapshot node and gridded arrays for one target time.

    This is the single source of truth for which IPPs a snapshot shows: keep only nodes
    with finite lat/lon and a train label (0 or 1), then IDW-grid prob/err/roti and build
    the KNN edges. make_event_prediction_animation and the paper summary figure both call
    this, so their snapshots can never disagree. Returns None if nothing is plottable.
    """
    lat_centers = 0.5 * (lat_edges[:-1] + lat_edges[1:])
    lon_centers = 0.5 * (lon_edges[:-1] + lon_edges[1:])
    dt_target = pd.Timestamp(dt_target)
    snap_df = anim_df[anim_df['datetime'].dt.floor('5min') == dt_target.floor('5min')]
    if snap_df.empty:
        return None

    lat, lon = snap_df['lat'].values.astype(float), snap_df['lon'].values.astype(float)
    prob, label = snap_df['prob'].values.astype(float), snap_df['label'].values.astype(int)
    is_nohist, roti = snap_df['is_nohist'].values.astype(bool), snap_df['roti'].values.astype(float)

    valid = np.isfinite(lat) & np.isfinite(lon)
    lat, lon, prob, label, is_nohist, roti = lat[valid], lon[valid], prob[valid], label[valid], is_nohist[valid], roti[valid]

    is_train = (label == 0) | (label == 1)
    lat, lon, prob, label, is_nohist, roti = lat[is_train], lon[is_train], prob[is_train], label[is_train], is_nohist[is_train], roti[is_train]

    if lat.size == 0:
        return None

    truth_binary = (label == 1).astype(float)
    err = prob - truth_binary

    grid_prob = make_nn_grid(lat, lon, prob, lat_edges, lon_edges)
    grid_err = make_nn_grid(lat, lon, err, lat_edges, lon_edges)
    rfin = np.isfinite(roti)
    grid_roti = make_nn_grid(lat[rfin], lon[rfin], roti[rfin], lat_edges, lon_edges) if rfin.any() else np.ma.masked_all((len(lat_centers), len(lon_centers)))
    edges = compute_frame_edges(lat, lon, k=k_edges)

    return dict(lat=lat, lon=lon, prob=prob, truth_binary=truth_binary, err=err, roti=roti,
                grid_prob=grid_prob, grid_err=grid_err, grid_roti=grid_roti, edges=edges, is_nohist=is_nohist)


def make_event_prediction_animation(
    df_window,
    edge_cache,
    datetimes,
    output_path,
    lead_step=11, 
    interval_ms=220, 
    sta_pos=None,
    sgt_offset=pd.Timedelta(hours=8),
    fontsize=12,
    grid_res=0.5,
    roti_band_mode='std',
    k_edges=4,
    threshold=0.5,
    map_aspect=None,
):
    """
    Renders a 2-panel Cartopy map (prediction and ROTI) + 2-panel timeseries grid
    for prediction animations and saves strictly as an MP4.

    A node counts as a predicted event when prob >= threshold (score bars and the
    predicted-event line). Pass the tuned operating threshold to match the paper.
    map_aspect below 1 stretches the maps zonally to fill the panel width; None keeps
    the 1:1 geographic aspect.
    """
    if sta_pos is None:
        sta_pos = {'ntus': (1.3458, 103.6788), 'sin1': (1.3408, 103.6675)}
        
    output_path = Path(output_path).with_suffix('.mp4')
    output_path.parent.mkdir(parents=True, exist_ok=True)

    sz = set_pltstyle(fontsize)
    titlesz, subtitlesz, labelsz, ticksz, legendsz = fontsize + 2.5, fontsize + 2, fontsize + 1, fontsize + 1, fontsize + 1

    # Colors & Configs
    K_EDGE, EDGE_COLOR, EDGE_LW, EDGE_LS = 2, (0.10, 0.55, 0.10, 0.55), 1, "--"
    NODE_SIZE, NODE_EDGE_COLOR, NODE_EDGE_LW, NODE_COLOR = 80, "black", 1.5, "#0C0A0A"
    CMAP_NODES, NODE_NORM = "inferno", Normalize(vmin=0.0, vmax=1.0)
    
    CMAP_ROTI, ROTI_VMAX_CAP, ROTI_GAMMA = "viridis", 1.0, 1
    STA_COLOR, STA_MARKER, STA_SIZE = "red", "^", 80
    ROTI_COLOR, ROTI_FILL = '#c0392b', '#e6a8a0'
    GRID_ALPHA = 0.75

    proj = ccrs.PlateCarree()
    LON_MIN, LON_MAX, LAT_MIN, LAT_MAX, _ = tight_extent_from_masks(sta_pos, pad=1.5)
    lat_edges = np.arange(LAT_MIN, LAT_MAX + grid_res, grid_res)
    lon_edges = np.arange(LON_MIN, LON_MAX + grid_res, grid_res)
    lon_centers = 0.5 * (lon_edges[:-1] + lon_edges[1:])
    lat_centers = 0.5 * (lat_edges[:-1] + lat_edges[1:])
    LON_GRID, LAT_GRID = np.meshgrid(lon_centers, lat_centers)

    _target_dts = df_window[df_window['lead_step'] == lead_step]['datetime'].drop_duplicates().sort_values().values
    _dt_to_idx = {dt: i for i, dt in enumerate(datetimes)}
    win_idx = np.array([
        _dt_to_idx[np.datetime64(pd.Timestamp(dt), 'm')]
        for dt in _target_dts if np.datetime64(pd.Timestamp(dt), 'm') in _dt_to_idx
    ], dtype=int)
    win_idx = np.array([i for i in win_idx if i in edge_cache], dtype=int)

    if win_idx.size == 0:
        print(f"Skipping render: no valid frames found.")
        return False

    _ts = build_event_timeseries(
        df_window, lead_step, sgt_offset=sgt_offset, roti_band_mode=roti_band_mode,
        roti_vmax_cap=ROTI_VMAX_CAP, roti_gamma=ROTI_GAMMA, threshold=threshold,
    )
    _anim_df = _ts['anim_df']
    ROTI_NORM = _ts['roti_norm']
    ts_times, ts_times_md = _ts['ts_times'], _ts['ts_times_md']
    ts_tp, ts_tn, ts_fp, ts_fn = _ts['ts_tp'], _ts['ts_tn'], _ts['ts_fp'], _ts['ts_fn']
    ts_pred_event, ts_truth_event = _ts['ts_pred_event'], _ts['ts_truth_event']
    ts_roti_mean = _ts['ts_roti_mean']
    ts_roti_band_lo, ts_roti_band_hi = _ts['ts_roti_band_lo'], _ts['ts_roti_band_hi']
    roti_band_label = _ts['roti_band_label']

    _C_TP, _C_TN, _C_FP, _C_FN = '#1b5e34', '#378add', '#f28c8b', '#f7c46b'

    def _style_time_ax(ax, show_labels=True, show_xlabel=False):
        ax.set_xlim(ts_times[0], ts_times[-1])
        ax.xaxis.set_major_locator(mdates.HourLocator(interval=1))
        ax.xaxis.set_minor_locator(mdates.MinuteLocator(byminute=[30]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M') if show_labels else mdates.DateFormatter(''))
        ax.tick_params(axis='x', which='major', length=5, labelsize=ticksz - 1, colors='#111111')
        ax.tick_params(axis='x', which='minor', length=3, labelsize=0, colors='#888888')
        if show_xlabel: ax.set_xlabel("Local Time (SGT)", fontsize=labelsz - 1, color='#111111')

    fig = plt.figure(figsize=(12.0, 10.5), dpi=100)
    _right = 0.97 if map_aspect is None else 0.935
    gs_main = GridSpec(3, 1, height_ratios=[2.0, 1.0, 1.0], left=0.055, right=_right, bottom=0.07, top=0.87, hspace=0.55)
    gs_map = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_main[0], width_ratios=[1, 1], wspace=0.18)

    axPred = fig.add_subplot(gs_map[0, 0], projection=proj)
    axRotiMap = fig.add_subplot(gs_map[0, 1], projection=proj)
    axScore = fig.add_subplot(gs_main[1])
    axRoti = fig.add_subplot(gs_main[2], sharex=axScore)

    def _make_cax(ax):
        return inset_axes(ax, width="4%", height="100%", loc='center right', bbox_to_anchor=(0.10, 0.0, 1.0, 1.0), bbox_transform=ax.transAxes, borderpad=0.5)

    caxPred, caxRotiMap = _make_cax(axPred), _make_cax(axRotiMap)

    for _ax in (axPred, axRotiMap):
        _style_cartopy_map(_ax, proj, LON_MIN, LON_MAX, LAT_MIN, LAT_MAX, ticksz)
        if map_aspect is not None:
            _ax.set_aspect(map_aspect)

    axPred.set_title("Probability of Event", fontsize=subtitlesz, color='#111111', pad=8)
    axRotiMap.set_title("ROTI", fontsize=subtitlesz, color='#111111', pad=8)

    legend_handles = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=NODE_COLOR, markeredgecolor=NODE_EDGE_COLOR, markersize=10, label='Node'),
        Line2D([0], [0], marker='D', color='w', markerfacecolor=NODE_COLOR, markeredgecolor=NODE_EDGE_COLOR, markersize=10, label='No-history Node'),
        Line2D([0], [0], marker='^', color='w', markerfacecolor=STA_COLOR, markeredgecolor='k', markersize=8, label='Station'),
        Line2D([0], [0], color=EDGE_COLOR[:3], lw=1.8, label='Edge'),
    ]
    fig.legend(handles=legend_handles, loc='upper center', bbox_to_anchor=(0.5, 0.945), ncol=4, frameon=False, fontsize=legendsz - 1, handletextpad=0.5, columnspacing=2.5)

    sup_title = fig.text(0.5, 0.985, "", ha='center', va='top', fontsize=titlesz, fontweight='bold', color='#111111')
    _ann_box = dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="gray", alpha=0.85)
    annPred = axPred.text(0.98, 0.03, "", transform=axPred.transAxes, va="bottom", ha="right", fontsize=fontsize - 2, color='#111111', bbox=_ann_box, zorder=10)

    for slat, slon in sta_pos.values():
        for _ax in (axPred, axRotiMap):
            _ax.scatter([slon], [slat], s=STA_SIZE, c=STA_COLOR, marker=STA_MARKER, transform=proj, zorder=8, linewidths=0)

    sm_pred = plt.cm.ScalarMappable(cmap=CMAP_NODES, norm=NODE_NORM)
    sm_pred.set_array([])
    cb_pred = fig.colorbar(sm_pred, cax=caxPred)
    cb_pred.ax.tick_params(labelsize=ticksz, width=1.5, length=4, colors='#111111')
    cb_pred.set_label("Probability of Event", fontsize=labelsz, color='#111111')
    cb_pred.outline.set_edgecolor('#111111'); cb_pred.outline.set_linewidth(1.5)

    sm_roti = plt.cm.ScalarMappable(cmap=CMAP_ROTI, norm=ROTI_NORM)
    sm_roti.set_array([])
    cb_roti = fig.colorbar(sm_roti, cax=caxRotiMap)
    cb_roti.ax.tick_params(labelsize=ticksz, width=1.5, length=4, colors='#111111')
    cb_roti.set_label("ROTI (TECU/min)", fontsize=labelsz, color='#111111')
    cb_roti.outline.set_edgecolor('#111111'); cb_roti.outline.set_linewidth(1.5)

    _score_bw = float(np.median(np.diff(ts_times_md))) * 0.80 if len(ts_times_md) > 1 else 1.0
    _score_ymax = float(np.nanmax(ts_tp + ts_tn + ts_fp + ts_fn)) * 1.15
    if _score_ymax == 0: _score_ymax = 10.0
    axScore.set_ylim(0, _score_ymax)
    axScore.set_ylabel("# LoS nodes", fontsize=labelsz - 1, color='#111111')
    axScore.tick_params(axis='y', labelsize=ticksz - 1, colors='#111111')
    axScore.spines['top'].set_visible(False)
    axScore.spines['right'].set_visible(False)
    axScore.yaxis.grid(True, lw=0.4, color='0.85', zorder=0)
    axScore.set_axisbelow(True)
    axScore.xaxis_date()
    _style_time_ax(axScore, show_labels=False, show_xlabel=False)

    _score_legend = [
        mpatches.Patch(color=_C_TP, label='TP (True Event)'),
        mpatches.Patch(color=_C_TN, label='TN (True Quiet)'),
        mpatches.Patch(color=_C_FP, label='FP (False Alarm)'),
        mpatches.Patch(color=_C_FN, label='FN (Missed Event)'),
        Line2D([0], [0], color='#111111', lw=2.6, marker='s', ms=6, label='Pred Events'),
        Line2D([0], [0], color='#555555', lw=2.6, marker='^', ms=7, ls='--', label='Real Events'),
    ]
    axScore.legend(handles=_score_legend, fontsize=ticksz - 2, ncol=6, loc='upper left', bbox_to_anchor=(0.0, 1.3), frameon=False, handlelength=1.2, handletextpad=0.4, columnspacing=0.8)

    _n_ts = len(ts_times_md)
    _bar_rects = {}
    _layers_data = {
        'tp': (ts_tp, np.zeros(_n_ts), _C_TP),
        'tn': (ts_tn, ts_tp, _C_TN),
        'fp': (ts_fp, ts_tp + ts_tn, _C_FP),
        'fn': (ts_fn, ts_tp + ts_tn + ts_fp, _C_FN),
    }
    for _layer, (_hts, _bots, _color) in _layers_data.items():
        rects = []
        for _i in range(_n_ts):
            r = mpatches.Rectangle((ts_times_md[_i] - _score_bw / 2, _bots[_i]), _score_bw, _hts[_i], facecolor=_color, edgecolor='none', zorder=3, visible=False)
            axScore.add_patch(r)
            rects.append(r)
        _bar_rects[_layer] = rects

    _score_pred_line, = axScore.plot([], [], color='#111111', lw=2.6, marker='s', ms=6, markevery=4, zorder=5)
    _score_truth_line, = axScore.plot([], [], color='#555555', lw=2.6, marker='^', ms=7, markevery=(2, 4), ls='--', zorder=5)
    axScore.set_xlim(ts_times_md[0] - _score_bw, ts_times_md[-1] + _score_bw)
    _score_vline = axScore.axvline(ts_times_md[0], color='#333333', lw=1.2, ls='--', alpha=0.7, zorder=6)

    _roti_lo, _roti_hi = ts_roti_band_lo, ts_roti_band_hi
    _roti_finite = np.isfinite(_roti_hi) & np.isfinite(_roti_lo)
    if _roti_finite.any():
        _roti_ymin = float(np.nanmin(_roti_lo[_roti_finite]))
        _roti_ymax = float(np.nanmax(_roti_hi[_roti_finite]))
        pad_r = 0.01 * (_roti_ymax - _roti_ymin) if _roti_ymax > _roti_ymin else 0.1
        axRoti.set_ylim(_roti_ymin - pad_r, _roti_ymax + pad_r)
    else:
        axRoti.set_ylim(0, 1)

    axRoti.set_ylabel("ROTI (TECU/min)", fontsize=labelsz - 1, color='#111111')
    axRoti.tick_params(axis='y', labelsize=ticksz - 1, colors='#111111')
    axRoti.spines['top'].set_visible(False)
    axRoti.spines['right'].set_visible(False)
    axRoti.yaxis.grid(True, lw=0.4, color='0.85', zorder=0)
    axRoti.set_axisbelow(True)
    axRoti.xaxis_date()
    axRoti.set_xlim(ts_times_md[0] - _score_bw, ts_times_md[-1] + _score_bw)

    _roti_line, = axRoti.plot([], [], color=ROTI_COLOR, lw=2.6, marker='o', ms=6, markevery=4, zorder=5)
    _roti_fill = [None]
    _roti_vline = axRoti.axvline(ts_times_md[0], color='#333333', lw=1.2, ls='--', alpha=0.7, zorder=6)

    axRoti.legend(handles=[
        Line2D([0], [0], color=ROTI_COLOR, lw=2.6, marker='o', ms=6, label='Mean ROTI'),
        mpatches.Patch(facecolor=ROTI_FILL, alpha=0.5, label=roti_band_label),
    ], fontsize=ticksz - 2, ncol=2, loc='lower center', bbox_to_anchor=(0.5, 1.02), frameon=False, handlelength=1.5, handletextpad=0.4, columnspacing=1.5)
    _style_time_ax(axRoti, show_labels=True, show_xlabel=True)

    # Scatters & Meshes
    scP_old = axPred.scatter([], [], s=NODE_SIZE, c=[], cmap=CMAP_NODES, norm=NODE_NORM, marker='o', edgecolors=NODE_EDGE_COLOR, linewidths=NODE_EDGE_LW, transform=proj, zorder=7)
    scP_new = axPred.scatter([], [], s=NODE_SIZE, c=[], cmap=CMAP_NODES, norm=NODE_NORM, marker='D', edgecolors=NODE_EDGE_COLOR, linewidths=NODE_EDGE_LW, transform=proj, zorder=7)
    scR_old = axRotiMap.scatter([], [], s=NODE_SIZE, c=[], cmap=CMAP_ROTI, norm=ROTI_NORM, marker='o', edgecolors=NODE_EDGE_COLOR, linewidths=NODE_EDGE_LW, transform=proj, zorder=7)
    scR_new = axRotiMap.scatter([], [], s=NODE_SIZE, c=[], cmap=CMAP_ROTI, norm=ROTI_NORM, marker='D', edgecolors=NODE_EDGE_COLOR, linewidths=NODE_EDGE_LW, transform=proj, zorder=7)

    _init_grid = np.ma.masked_all((len(lat_centers), len(lon_centers)))
    mesh_P_obj = axPred.pcolormesh(LON_GRID, LAT_GRID, _init_grid, cmap=CMAP_NODES, norm=NODE_NORM, transform=proj, zorder=2, alpha=GRID_ALPHA, shading='nearest')
    mesh_R_obj = axRotiMap.pcolormesh(LON_GRID, LAT_GRID, _init_grid, cmap=CMAP_ROTI, norm=ROTI_NORM, transform=proj, zorder=2, alpha=GRID_ALPHA, shading='nearest')

    edge_lc_P = LineCollection([], colors=[EDGE_COLOR], linewidths=EDGE_LW, linestyles=EDGE_LS, transform=proj, zorder=5)
    edge_lc_R = LineCollection([], colors=[EDGE_COLOR], linewidths=EDGE_LW, linestyles=EDGE_LS, transform=proj, zorder=5)
    axPred.add_collection(edge_lc_P)
    axRotiMap.add_collection(edge_lc_R)

    # Precompute frames (shared frame builder keeps this in sync with the paper figure)
    _precomputed = {}
    for _k, _gi in enumerate(win_idx):
        dt_target = pd.Timestamp(datetimes[int(_gi)])
        _precomputed[_k] = build_snapshot_frame(_anim_df, dt_target, lat_edges, lon_edges, k_edges=k_edges)

    def update(k):
        _gi = int(win_idx[k])
        dt_utc = pd.Timestamp(datetimes[_gi])
        dt_lt = dt_utc + sgt_offset
        lt_str = dt_lt.strftime("%Y-%m-%d %H:%M LT")

        dt_lt_np = dt_lt.to_datetime64().astype('datetime64[m]')
        ts_k = int(np.argmin(np.abs(ts_times.astype('datetime64[m]') - dt_lt_np)))

        _score_vline.set_xdata([ts_times_md[ts_k], ts_times_md[ts_k]])
        _roti_vline.set_xdata([ts_times_md[ts_k], ts_times_md[ts_k]])

        t_reveal = min(ts_k + 1, _n_ts)
        for _layer, _rects in _bar_rects.items():
            for _i, r in enumerate(_rects): r.set_visible(_i < t_reveal)
        _score_pred_line.set_data(ts_times_md[:t_reveal], ts_pred_event[:t_reveal])
        _score_truth_line.set_data(ts_times_md[:t_reveal], ts_truth_event[:t_reveal])

        _roti_line.set_data(ts_times_md[:t_reveal], ts_roti_mean[:t_reveal])
        if _roti_fill[0] is not None:
            _roti_fill[0].remove()
            _roti_fill[0] = None
        if t_reveal >= 2:
            _roti_fill[0] = axRoti.fill_between(ts_times_md[:t_reveal], ts_roti_band_lo[:t_reveal], ts_roti_band_hi[:t_reveal], facecolor=ROTI_FILL, alpha=0.5, zorder=2)

        frame = _precomputed.get(k)
        lead_min = (lead_step + 1) * 5
        empty = np.empty((0, 2))

        if frame is None:
            for _mesh in (mesh_P_obj, mesh_R_obj): _mesh.set_array(_init_grid.ravel())
            for _lc in (edge_lc_P, edge_lc_R): _lc.set_segments([])
            for sc in (scP_old, scP_new, scR_old, scR_new): sc.set_offsets(empty); sc.set_array(np.array([]))
            sup_title.set_text(f"{lt_str}  [+{lead_min}min]  |  IPPs=0")
            annPred.set_text("")
            return

        lat, lon = frame['lat'], frame['lon']
        prob, truth_binary = frame['prob'], frame['truth_binary']
        roti = frame['roti']
        is_nohist = frame['is_nohist']
        old = ~is_nohist
        n_event, n_quiet, n_nohist = int(truth_binary.sum()), int((truth_binary == 0).sum()), int(is_nohist.sum())

        mesh_P_obj.set_array(frame['grid_prob'].ravel())
        mesh_R_obj.set_array(frame['grid_roti'].ravel())

        ei = frame['edges']
        if ei.shape[1] > 0:
            segs = np.stack([np.column_stack([lon[ei[0]], lat[ei[0]]]), np.column_stack([lon[ei[1]], lat[ei[1]]])], axis=1)
            for _lc in (edge_lc_P, edge_lc_R): _lc.set_segments(segs)
        else:
            for _lc in (edge_lc_P, edge_lc_R): _lc.set_segments([])

        # Scatters Update
        for sc_o, sc_n, values in [(scP_old, scP_new, prob), (scR_old, scR_new, roti)]:
            fin_mask = np.isfinite(values)
            m_old, m_nohist = old & fin_mask, is_nohist & fin_mask
            if m_old.any(): sc_o.set_offsets(np.c_[lon[m_old], lat[m_old]]); sc_o.set_array(values[m_old].astype(float))
            else: sc_o.set_offsets(empty); sc_o.set_array(np.array([]))
            if m_nohist.any(): sc_n.set_offsets(np.c_[lon[m_nohist], lat[m_nohist]]); sc_n.set_array(values[m_nohist].astype(float))
            else: sc_n.set_offsets(empty); sc_n.set_array(np.array([]))

        sup_title.set_text(f"{lt_str}  [+{lead_min}min]  |  IPPs={lat.size} (nohist: {n_nohist})  (event: {n_event}, quiet: {n_quiet})")
        annPred.set_text(f"Mean Prob: {float(np.nanmean(prob)):.2f}")

    mpl.rcParams["animation.embed_limit"] = 500
    n_frames = len(win_idx)
    pbar = tqdm(total=n_frames, desc="  Rendering", leave=False)

    def progress_cb(current, total): pbar.update(1)

    ani = animation.FuncAnimation(fig, update, frames=n_frames, interval=interval_ms, blit=False)
    
    # Strictly MP4
    writer = animation.FFMpegWriter(
        fps=max(1, 1000 // interval_ms * 2),
        extra_args=['-vcodec', 'libx264', '-pix_fmt', 'yuv420p'],
    )
    
    ani.save(str(output_path), writer=writer, dpi=150, progress_callback=progress_cb)
    pbar.close()
    plt.close(fig)
    return True