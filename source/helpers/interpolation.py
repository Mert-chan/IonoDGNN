"""
----------------------------------------------------
@file: interpolation.py
@brief: CPU interpolation kernels (IDW + ordinary kriging) for the dropout baseline.
@note: "target" here refers to the prediction window (t+1 to t+24), the paper's
       prediction module: targets are the labels over that window.
----------------------------------------------------
"""
import os
import warnings

# Cap BLAS threads
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from scipy.spatial import cKDTree
from pykrige.ok import OrdinaryKriging

# Same as best IonoDGNN model (k_neighbors:14) for fair comparison
IDW_K = 14              
# distance power: 2 is a common choice for geospatial data
IDW_P = 2.0             

def idw_interpolate(src_latlon, src_vals, dst_latlon, k=IDW_K, p=IDW_P):
    """Inverse-distance weighted interpolation from src to dst positions."""
    if len(src_latlon) == 0 or len(dst_latlon) == 0:
        return np.full(len(dst_latlon), np.nan)

    k_act = min(k, len(src_latlon))
    tree = cKDTree(src_latlon)
    dist, idx = tree.query(dst_latlon, k=k_act)

    if k_act == 1:
        dist = dist[:, np.newaxis]
        idx = idx[:, np.newaxis]

    eps = 1e-10
    w = 1.0 / (dist ** p + eps)
    w_norm = w / w.sum(axis=1, keepdims=True)
    return (w_norm * src_vals[idx]).sum(axis=1)

def kriging_interpolate(src_latlon, src_vals, dst_latlon, variogram_model="spherical"):
    """Ordinary kriging interpolation from src to dst positions."""
    if len(src_latlon) < 3 or len(dst_latlon) == 0:
        return idw_interpolate(src_latlon, src_vals, dst_latlon)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            ok = OrdinaryKriging(
                src_latlon[:, 1], src_latlon[:, 0], src_vals,
                variogram_model=variogram_model,
                verbose=False, enable_plotting=False,
            )
            z, _ = ok.execute("points", dst_latlon[:, 1], dst_latlon[:, 0])
            return np.clip(np.asarray(z), 0.0, 1.0)
        except Exception:
            return idw_interpolate(src_latlon, src_vals, dst_latlon)

def interp_snapshot(src_latlon, src_vals, dst_latlon, run_kriging):
    """IDW (and optionally kriging) for one dropped-node snapshot."""
    p_idw = idw_interpolate(src_latlon, src_vals, dst_latlon)
    p_krig = kriging_interpolate(src_latlon, src_vals, dst_latlon) if run_kriging else None
    return p_idw, p_krig


# ---------------------------------------------------------------------------
# Coverage-dropout evaluation
# Drops a fraction of the real history nodes (zeroing their history, keeping
# ephemeris and graph edges) and compares IonoDGNN against IDW / ordinary
# kriging built from the RETAINED nodes' model predictions at the same horizon.
# Both the model and the interpolators use only past-derived forecasts, so there
# is no leakage of target-time truth.
#
# Interpolation always sources from the model's predictions at the retained
# real nodes, not the ground truth, since those predictions are the only
# information available at inference time. This keeps the comparison fair.
#
# No-history nodes (present in the target window but never in history) are
# handled separately by evaluate_nohist_node_interp, since that comparison is
# independent of the injected dropout.
# ---------------------------------------------------------------------------

# Pool names returned per dropout fraction.
_POOLS = ("model_ret", "model_drp", "idw", "krig")


def _single_process_loader(loader):
    """Rebuild a loader with num_workers=0 for use inside a joblib loky pool.

    The pipeline loaders use persistent DataLoader worker subprocesses, which
    conflict with the loky worker pool and crash ("DataLoader worker exited
    unexpectedly") when the loader is iterated inside the Parallel context. Here
    the joblib parallelism is on the CPU interpolation, not the data loading, so
    loading single-process is fine.
    """
    from torch.utils.data import DataLoader
    return DataLoader(
        loader.dataset,
        batch_size=loader.batch_size,
        shuffle=False,
        collate_fn=loader.collate_fn,
        num_workers=0,
        pin_memory=False,
    )


def evaluate_coverage_dropout(
    model, dataset, cfg, device,
    split="test",
    drop_fractions=(0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0),
    run_kriging=True,
    n_jobs=24,
    seed=42,
    threshold=0.5,
    max_batches=None,
    verbose=True,
):
    """Run the coverage-dropout sweep and return per-fraction metrics.

    Drops a fraction of the real history nodes (zeroing their history, keeping
    ephemeris and edges) and compares IonoDGNN against IDW / ordinary kriging
    built from the retained nodes' predictions. No-history nodes are not handled
    here; see evaluate_nohist_node_interp.

    Args:
        model:    trained IonoDGNN (already on `device`, in eval mode).
        dataset:  the dict returned by prepare_pydg_pipeline (provides the
                  data loaders and metadata).
        cfg:      the run config (provides eph_feats for the lat/lon indices).
        device:   torch device the model lives on.
        split:    which loader to evaluate ("test" by default).
        drop_fractions: history-node dropout fractions to sweep.
        run_kriging:    also evaluate ordinary kriging (the sweep bottleneck).
        n_jobs:   joblib worker processes for the interpolators (shared-server
                  default 24).
        seed, threshold, max_batches: as in the standalone baseline.

    Returns:
        results: dict keyed by dropout fraction. Each value is a dict over
                 `_POOLS`; entries are metric dicts (from _compute_metrics) or
                 None where the pool is undefined for that fraction.
    """
    import torch
    from tqdm import tqdm
    from joblib import Parallel, delayed
    from source.helpers.testing import _unpack_eval_batch, _compute_metrics

    loader = _single_process_loader(dataset["loaders"][split])
    metadata = dataset["metadata"]
    denorm = metadata["normalizer"]
    clim_rate = metadata["climatology"]["event_rate"]
    kf = cfg["eph_feats"]
    lat_fi = kf.index("ipp_lat")
    lon_fi = kf.index("ipp_lon")

    def _eval_one(drop_fraction):
        """One forward pass per batch on the dropped graph for a fraction."""
        rng = np.random.default_rng(seed)
        model.eval()

        pools = {name: {"p": [], "t": [], "w": []} for name in _POOLS}
        retained = pools["model_ret"]
        drp_model, drp_idw, drp_krig = pools["model_drp"], pools["idw"], pools["krig"]

        with torch.no_grad(), Parallel(n_jobs=n_jobs, backend="loky") as parallel:
            for bi, batch in enumerate(
                tqdm(loader, desc=f"drop={drop_fraction:.0%}", ncols=80, disable=not verbose)
            ):
                if max_batches is not None and bi >= max_batches:
                    break
                (V_hist, E_hist, M_hist, V_pred, E_pred,
                 targets, M_pred, loss_weights, _M_nohist) = _unpack_eval_batch(batch, device)

                B, _, N, _ = V_hist.shape
                H = targets.shape[1]

                # Real nodes = ever present in history.
                real_node_mask = M_hist.any(dim=1).cpu().numpy()  # (B, N)

                drop_mask = torch.zeros(B, N, dtype=torch.bool, device=device)
                for b in range(B):
                    valid_idx = real_node_mask[b].nonzero()[0]
                    n_drop = int(np.floor(drop_fraction * len(valid_idx)))
                    if n_drop > 0:
                        chosen = rng.choice(len(valid_idx), size=n_drop, replace=False)
                        drop_mask[b, valid_idx[chosen]] = True

                V_hist = V_hist.clone()
                V_hist[drop_mask.unsqueeze(1).unsqueeze(-1).expand_as(V_hist)] = 0.0
                M_hist = M_hist.clone()
                M_hist[drop_mask.unsqueeze(1).expand_as(M_hist)] = False

                _, probs = model(V_hist, E_hist, M_hist, V_pred, E_pred, M_pred)
                probs_event = probs[..., 1].cpu().numpy()        # (B, H, N)

                t_cpu = targets.cpu().numpy()
                w_cpu = loss_weights.cpu().numpy()
                tm_cpu = (M_pred > 0).cpu().numpy()
                dm_cpu = drop_mask.cpu().numpy()                 # (B, N)
                V_pred_np = V_pred.cpu().numpy() if V_pred is not None else None

                labelled = tm_cpu & ((t_cpu == 0) | (t_cpu == 1))  # (B, H, N)

                def _latlon(b, h, sel):
                    return np.column_stack([
                        denorm.denormalize(V_pred_np[b, h, sel, lat_fi:lat_fi + 1], "ipp_lat").ravel(),
                        denorm.denormalize(V_pred_np[b, h, sel, lon_fi:lon_fi + 1], "ipp_lon").ravel(),
                    ])

                # Collect interpolation tasks (one per dropped-node snapshot),
                # then run IDW + kriging for the whole batch in parallel.
                batch_tasks = []   # (src_latlon, src_vals, dst_latlon)
                for b in range(B):
                    ret_node = real_node_mask[b] & ~dm_cpu[b]     # (N,)
                    drp_node = real_node_mask[b] & dm_cpu[b]      # (N,)
                    for h in range(H):
                        lab_h = labelled[b, h]
                        ret_sel = ret_node & lab_h
                        drp_sel = drp_node & lab_h

                        if ret_sel.any():
                            retained["p"].append(probs_event[b, h, ret_sel])
                            retained["t"].append(t_cpu[b, h, ret_sel])
                            retained["w"].append(w_cpu[b, h, ret_sel])

                        if not drp_sel.any():
                            continue

                        # Interpolation source = retained real nodes present at
                        # horizon h (any label). Absent nodes have zero-padded
                        # V_pred, so their denormalized positions all stack at
                        # one fake point with meaningless probabilities.
                        src_node = ret_node & tm_cpu[b, h]
                        if src_node.any():
                            src_latlon = _latlon(b, h, src_node)
                            src_vals = probs_event[b, h, src_node]
                        else:
                            src_latlon = np.empty((0, 2))
                            src_vals = np.empty(0)

                        drp_model["p"].append(probs_event[b, h, drp_sel])
                        drp_model["t"].append(t_cpu[b, h, drp_sel])
                        drp_model["w"].append(w_cpu[b, h, drp_sel])
                        batch_tasks.append((src_latlon, src_vals, _latlon(b, h, drp_sel)))
                        drp_idw["t"].append(t_cpu[b, h, drp_sel])
                        drp_idw["w"].append(w_cpu[b, h, drp_sel])
                        if run_kriging:
                            drp_krig["t"].append(t_cpu[b, h, drp_sel])
                            drp_krig["w"].append(w_cpu[b, h, drp_sel])

                if batch_tasks:
                    out = parallel(
                        delayed(interp_snapshot)(s, v, d, run_kriging)
                        for s, v, d in batch_tasks
                    )
                    for p_idw, p_krig in out:
                        drp_idw["p"].append(p_idw)
                        if run_kriging:
                            drp_krig["p"].append(p_krig)

        def _agg(acc):
            if not acc["p"]:
                return None
            p = np.concatenate(acc["p"])
            t = np.concatenate(acc["t"])
            w = np.concatenate(acc["w"])
            # No-source snapshots yield NaN; fall back to climatology so they
            # contribute BSS 0 (no information) instead of a 0.5 coin flip.
            p = np.clip(np.where(np.isfinite(p), p, clim_rate), 0.0, 1.0)
            return _compute_metrics(p, t, w, clim_rate, threshold)

        return {name: _agg(pools[name]) for name in _POOLS}

    results = {}
    if verbose:
        print(f"Climatology event rate (fixed for all BSS): {clim_rate:.4f}")
        print(f"\n{'-' * 92}")
        print(f"{'drop':>6} {'pool':>10} {'n':>8} {'BSS':>9} {'PR-AUC':>9} {'ROC-AUC':>9} {'CSI':>9}")
        print(f"{'-' * 92}")
    for f in drop_fractions:
        results[f] = _eval_one(f)
        if verbose:
            for name in _POOLS:
                m = results[f][name]
                if m is None:
                    print(f"{f:>6.0%} {name:>10} {'--':>8}")
                else:
                    print(f"{f:>6.0%} {name:>10} {m['n_samples']:>8d} {m['bss']:>9.4f} "
                          f"{m['pr_auc']:>9.4f} {m['roc_auc']:>9.4f} {m['csi']:>9.4f}")
            print(f"{'-' * 92}")
    return results


def evaluate_nohist_node_interp(
    model, dataset, cfg, device,
    split="test",
    run_kriging=True,
    n_jobs=24,
    threshold=0.5,
    max_batches=None,
    verbose=True,
):
    """No-history node baseline at full coverage: IonoDGNN vs IDW vs ordinary kriging.

    No-history nodes appear in the target window but never in history. The model
    predicts them from ephemeris and message passing; the interpolators source
    from the real nodes' model predictions at the same horizon. No dropout is
    applied. This is the comparison for the no-history node table, where the
    no-conditioning and persistence variants cannot produce a no-history
    forecast.

    Returns:
        dict keyed by method ("ionodgnn", "idw", "kriging") -> metric dict from
        _compute_metrics (or None when a pool is empty / kriging is off).
    """
    import torch
    from tqdm import tqdm
    from joblib import Parallel, delayed
    from source.helpers.testing import _unpack_eval_batch, _compute_metrics

    loader = _single_process_loader(dataset["loaders"][split])
    metadata = dataset["metadata"]
    denorm = metadata["normalizer"]
    clim_rate = metadata["climatology"]["event_rate"]
    kf = cfg["eph_feats"]
    lat_fi = kf.index("ipp_lat")
    lon_fi = kf.index("ipp_lon")

    model.eval()
    nohist_model = {"p": [], "t": [], "w": []}
    nohist_idw = {"p": [], "t": [], "w": []}
    nohist_krig = {"p": [], "t": [], "w": []}

    with torch.no_grad(), Parallel(n_jobs=n_jobs, backend="loky") as parallel:
        for bi, batch in enumerate(
            tqdm(loader, desc="nohist-node", ncols=80, disable=not verbose)
        ):
            if max_batches is not None and bi >= max_batches:
                break
            (V_hist, E_hist, M_hist, V_pred, E_pred,
             targets, M_pred, loss_weights, M_nohist) = _unpack_eval_batch(batch, device)

            B, _, N, _ = V_hist.shape
            H = targets.shape[1]

            real_node_mask = M_hist.any(dim=1).cpu().numpy()  # (B, N)

            _, probs = model(V_hist, E_hist, M_hist, V_pred, E_pred, M_pred)
            probs_event = probs[..., 1].cpu().numpy()         # (B, H, N)

            t_cpu = targets.cpu().numpy()
            w_cpu = loss_weights.cpu().numpy()
            tm_cpu = (M_pred > 0).cpu().numpy()
            nm_cpu = (M_nohist > 0).cpu().numpy()             # (B, H, N) no-history nodes
            V_pred_np = V_pred.cpu().numpy() if V_pred is not None else None

            labelled = tm_cpu & ((t_cpu == 0) | (t_cpu == 1))

            def _latlon(b, h, sel):
                return np.column_stack([
                    denorm.denormalize(V_pred_np[b, h, sel, lat_fi:lat_fi + 1], "ipp_lat").ravel(),
                    denorm.denormalize(V_pred_np[b, h, sel, lon_fi:lon_fi + 1], "ipp_lon").ravel(),
                ])

            batch_tasks = []
            for b in range(B):
                real_node = real_node_mask[b]
                for h in range(H):
                    nohist_sel = nm_cpu[b, h] & labelled[b, h]
                    if not nohist_sel.any():
                        continue
                    # Interpolation source = real nodes present at horizon h.
                    # Absent nodes have zero-padded V_pred, so their positions
                    # stack at one fake point with meaningless probabilities.
                    src_node = real_node & tm_cpu[b, h]
                    if src_node.any():
                        src_latlon = _latlon(b, h, src_node)
                        src_vals = probs_event[b, h, src_node]
                    else:
                        src_latlon = np.empty((0, 2))
                        src_vals = np.empty(0)

                    nohist_model["p"].append(probs_event[b, h, nohist_sel])
                    nohist_model["t"].append(t_cpu[b, h, nohist_sel])
                    nohist_model["w"].append(w_cpu[b, h, nohist_sel])
                    batch_tasks.append((src_latlon, src_vals, _latlon(b, h, nohist_sel)))
                    nohist_idw["t"].append(t_cpu[b, h, nohist_sel])
                    nohist_idw["w"].append(w_cpu[b, h, nohist_sel])
                    if run_kriging:
                        nohist_krig["t"].append(t_cpu[b, h, nohist_sel])
                        nohist_krig["w"].append(w_cpu[b, h, nohist_sel])

            if batch_tasks:
                interp_out = parallel(
                    delayed(interp_snapshot)(s, v, d, run_kriging)
                    for s, v, d in batch_tasks
                )
                for p_idw, p_krig in interp_out:
                    nohist_idw["p"].append(p_idw)
                    if run_kriging:
                        nohist_krig["p"].append(p_krig)

    def _agg(acc):
        if not acc["p"]:
            return None
        p = np.concatenate(acc["p"])
        t = np.concatenate(acc["t"])
        w = np.concatenate(acc["w"])
        # No-source snapshots yield NaN; fall back to climatology so they
        # contribute BSS 0 (no information) instead of a 0.5 coin flip.
        p = np.clip(np.where(np.isfinite(p), p, clim_rate), 0.0, 1.0)
        return _compute_metrics(p, t, w, clim_rate, threshold)

    out = {
        "ionodgnn": _agg(nohist_model),
        "idw": _agg(nohist_idw),
        "kriging": _agg(nohist_krig),
    }

    if verbose:
        print(f"\n{'-' * 70}")
        print(f"No-history node baseline (full coverage)   clim={clim_rate:.4f}")
        print(f"{'method':>10} {'n':>8} {'BSS':>9} {'PR-AUC':>9} {'ROC-AUC':>9} {'CSI':>9}")
        print(f"{'-' * 70}")
        for name, m in out.items():
            if m is None:
                print(f"{name:>10} {'--':>8}")
            else:
                print(f"{name:>10} {m['n_samples']:>8d} {m['bss']:>9.4f} "
                      f"{m['pr_auc']:>9.4f} {m['roc_auc']:>9.4f} {m['csi']:>9.4f}")
        print(f"{'-' * 70}")

    return out


# ---------------------------------------------------------------------------
# Station-dropout evaluation
# Structured variant of the coverage dropout: instead of removing a random
# fraction of history nodes, remove ALL history nodes of one station. This
# measures the single-receiver outage scenario inside the same pipeline.
#
# Station identity is not an input feature. It is recovered from the node
# identity tuple (station, constellation, sv) used by align_sample_nodes. The
# unified node ordering per sample is deterministic (sorted union of history
# and target node keys), so the (batch, node) -> station map is rebuilt here
# without touching the loader code.
# ---------------------------------------------------------------------------


def _sample_station_map(ts_dataset, idx, stations):
    """Rebuild the unified node ordering of sample `idx` and its station map.

    Replays align_sample_nodes: unified keys are the sorted union of the
    (station, constellation, sv) tuples over history and target snapshots.

    Returns:
        station_id: (N_union,) int array, index into `stations`.
        in_hist:    (N_union,) bool, node appears in the history window.
    """
    sample = ts_dataset[idx]

    hist_keys = set()
    for snap in sample["history_snapshots"]:
        ids = snap.node_ids
        for i in range(ids.shape[0]):
            hist_keys.add((str(ids[i, 0]), str(ids[i, 1]), str(ids[i, 2])))

    all_keys = set(hist_keys)
    for snap in sample["target_snapshots"]:
        ids = snap.node_ids
        for i in range(ids.shape[0]):
            all_keys.add((str(ids[i, 0]), str(ids[i, 1]), str(ids[i, 2])))

    unified = sorted(all_keys)
    st2i = {s: i for i, s in enumerate(stations)}

    n = len(unified)
    station_id = np.full(n, -1, dtype=np.int64)
    in_hist = np.zeros(n, dtype=bool)
    for u, key in enumerate(unified):
        station_id[u] = st2i[key[0]]
        in_hist[u] = key in hist_keys
    return station_id, in_hist


def evaluate_station_dropout(
    model, dataset, cfg, device, drop_station,
    split="test",
    run_kriging=True,
    n_jobs=24,
    threshold=0.5,
    max_batches=None,
    verbose=True,
):
    """One-station-dark evaluation, mirroring evaluate_coverage_dropout.

    Drops every history node of `drop_station` (zero x_obs, history mask
    false, edges kept). Scores forecast nodes of the dark station ("dropped")
    and of the other stations ("retained") separately, with IDW / kriging
    from the retained nodes' predictions as baselines for the dropped pool.

    Args:
        model:    trained IonoDGNN (already on `device`, in eval mode).
        dataset:  the dict returned by prepare_pydg_pipeline.
        cfg:      the run config (provides eph_feats for the lat/lon indices).
        device:   torch device the model lives on.
        drop_station: station name whose history nodes are removed.
        split, run_kriging, n_jobs, threshold, max_batches, verbose: as in
                  evaluate_coverage_dropout.

    Returns:
        results: dict over `_POOLS` -> metric dict (or None where empty).
        stats:   realized dropout fraction (share of real history nodes
                 removed per sample, mean and std).
    """
    import torch
    from tqdm import tqdm
    from joblib import Parallel, delayed
    from source.helpers.testing import _unpack_eval_batch, _compute_metrics

    loader = _single_process_loader(dataset["loaders"][split])
    ts_dataset = loader.dataset
    bs = loader.batch_size
    metadata = dataset["metadata"]
    denorm = metadata["normalizer"]
    clim_rate = metadata["climatology"]["event_rate"]
    stations = sorted(set(np.concatenate(
        [ids[:, 0] for ids in ts_dataset.metadata["identifiers"]]).astype(str)))
    assert drop_station in stations, f"{drop_station} not in {stations}"
    kf = cfg["eph_feats"]
    lat_fi = kf.index("ipp_lat")
    lon_fi = kf.index("ipp_lon")
    drop_idx = stations.index(drop_station)

    model.eval()
    pools = {name: {"p": [], "t": [], "w": []} for name in _POOLS}
    retained = pools["model_ret"]
    drp_model, drp_idw, drp_krig = pools["model_drp"], pools["idw"], pools["krig"]

    realized_fracs = []   # per-sample share of real history nodes dropped

    with torch.no_grad(), Parallel(n_jobs=n_jobs, backend="loky") as parallel:
        for bi, batch in enumerate(
            tqdm(loader, desc=f"{drop_station}-dark", ncols=80, disable=not verbose)
        ):
            if max_batches is not None and bi >= max_batches:
                break
            (V_hist, E_hist, M_hist, V_pred, E_pred,
             targets, M_pred, loss_weights, _M_nohist) = _unpack_eval_batch(batch, device)

            B, _, N, _ = V_hist.shape
            H = targets.shape[1]

            # Real nodes = ever present in history.
            real_node_mask = M_hist.any(dim=1).cpu().numpy()  # (B, N)

            # Per-sample station identity from the deterministic unified node
            # ordering (loader is not shuffled).
            drop_mask = torch.zeros(B, N, dtype=torch.bool, device=device)
            for b in range(B):
                station_id, in_hist = _sample_station_map(
                    ts_dataset, bi * bs + b, stations)
                n_u = len(station_id)
                assert np.array_equal(in_hist, real_node_mask[b, :n_u]), \
                    f"node ordering mismatch at batch {bi} sample {b}"
                sel = (station_id == drop_idx) & in_hist
                drop_mask[b, :n_u] = torch.from_numpy(sel).to(device)

                n_real = int(in_hist.sum())
                if n_real > 0:
                    realized_fracs.append(sel.sum() / n_real)

            V_hist = V_hist.clone()
            V_hist[drop_mask.unsqueeze(1).unsqueeze(-1).expand_as(V_hist)] = 0.0
            M_hist = M_hist.clone()
            M_hist[drop_mask.unsqueeze(1).expand_as(M_hist)] = False

            _, probs = model(V_hist, E_hist, M_hist, V_pred, E_pred, M_pred)
            probs_event = probs[..., 1].cpu().numpy()        # (B, H, N)

            t_cpu = targets.cpu().numpy()
            w_cpu = loss_weights.cpu().numpy()
            tm_cpu = (M_pred > 0).cpu().numpy()
            dm_cpu = drop_mask.cpu().numpy()                 # (B, N)
            V_pred_np = V_pred.cpu().numpy() if V_pred is not None else None

            labelled = tm_cpu & ((t_cpu == 0) | (t_cpu == 1))  # (B, H, N)

            def _latlon(b, h, sel):
                return np.column_stack([
                    denorm.denormalize(V_pred_np[b, h, sel, lat_fi:lat_fi + 1], "ipp_lat").ravel(),
                    denorm.denormalize(V_pred_np[b, h, sel, lon_fi:lon_fi + 1], "ipp_lon").ravel(),
                ])

            batch_tasks = []   # (src_latlon, src_vals, dst_latlon)
            for b in range(B):
                ret_node = real_node_mask[b] & ~dm_cpu[b]     # (N,)
                drp_node = real_node_mask[b] & dm_cpu[b]      # (N,)
                for h in range(H):
                    lab_h = labelled[b, h]
                    ret_sel = ret_node & lab_h
                    drp_sel = drp_node & lab_h

                    if ret_sel.any():
                        retained["p"].append(probs_event[b, h, ret_sel])
                        retained["t"].append(t_cpu[b, h, ret_sel])
                        retained["w"].append(w_cpu[b, h, ret_sel])

                    if not drp_sel.any():
                        continue

                    # Interpolation source = retained real nodes present at
                    # horizon h (any label). Absent nodes have zero-padded
                    # V_pred, so their denormalized positions all stack at
                    # one fake point with meaningless probabilities.
                    src_node = ret_node & tm_cpu[b, h]
                    if src_node.any():
                        src_latlon = _latlon(b, h, src_node)
                        src_vals = probs_event[b, h, src_node]
                    else:
                        src_latlon = np.empty((0, 2))
                        src_vals = np.empty(0)

                    drp_model["p"].append(probs_event[b, h, drp_sel])
                    drp_model["t"].append(t_cpu[b, h, drp_sel])
                    drp_model["w"].append(w_cpu[b, h, drp_sel])
                    batch_tasks.append((src_latlon, src_vals, _latlon(b, h, drp_sel)))
                    drp_idw["t"].append(t_cpu[b, h, drp_sel])
                    drp_idw["w"].append(w_cpu[b, h, drp_sel])
                    if run_kriging:
                        drp_krig["t"].append(t_cpu[b, h, drp_sel])
                        drp_krig["w"].append(w_cpu[b, h, drp_sel])

            if batch_tasks:
                out = parallel(
                    delayed(interp_snapshot)(s, v, d, run_kriging)
                    for s, v, d in batch_tasks
                )
                for p_idw, p_krig in out:
                    drp_idw["p"].append(p_idw)
                    if run_kriging:
                        drp_krig["p"].append(p_krig)

    def _agg(acc):
        if not acc["p"]:
            return None
        p = np.concatenate(acc["p"])
        t = np.concatenate(acc["t"])
        w = np.concatenate(acc["w"])
        # No-source snapshots yield NaN; fall back to climatology so they
        # contribute BSS 0 (no information) instead of a 0.5 coin flip.
        p = np.clip(np.where(np.isfinite(p), p, clim_rate), 0.0, 1.0)
        return _compute_metrics(p, t, w, clim_rate, threshold)

    results = {name: _agg(pools[name]) for name in _POOLS}
    stats = {
        "drop_station": drop_station,
        "realized_fraction_mean": float(np.mean(realized_fracs)) if realized_fracs else 0.0,
        "realized_fraction_std": float(np.std(realized_fracs)) if realized_fracs else 0.0,
    }

    if verbose:
        print(f"\n{'-' * 92}")
        print(f"{drop_station}-dark   (climatology event rate {clim_rate:.4f})")
        print(f"{'pool':>10} {'n':>8} {'BSS':>9} {'PR-AUC':>9} {'ROC-AUC':>9} {'CSI':>9}")
        print(f"{'-' * 92}")
        for name in _POOLS:
            m = results[name]
            if m is None:
                print(f"{name:>10} {'--':>8}")
            else:
                print(f"{name:>10} {m['n_samples']:>8d} {m['bss']:>9.4f} "
                      f"{m['pr_auc']:>9.4f} {m['roc_auc']:>9.4f} {m['csi']:>9.4f}")
        print(f"{'-' * 92}")
        print(f"realized dropout fraction: {stats['realized_fraction_mean']:.4f} "
              f"± {stats['realized_fraction_std']:.4f}")

    return results, stats


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
# IonoDGNN in two purple shades; interpolators distinct.
C_RET, C_DRP = "#3F007D", "#9E7FC6"   # dark / light purple
C_IDW, C_KRIG = "#1B9E77", "#E6820A"  # teal-green / orange
_METRICS = [("bss", "BSS"), ("pr_auc", "PR-AUC")]


def _light_style(fontsize=12):
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": fontsize,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 1.0,
        "axes.edgecolor": "#111111",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
    })


def _xy(results, pool, mk):
    """Sorted (x%, y) arrays for one pool/metric, skipping undefined fractions."""
    xs, ys = [], []
    for f in sorted(results):
        m = results[f].get(pool)
        if m is not None:
            xs.append(f * 100.0)
            ys.append(m[mk])
    return np.array(xs, dtype=float), np.array(ys, dtype=float)
def plot_coverage_dropout(results, save_path=None, fontsize=14):
    """Two-panel BSS / PR-AUC over dropout fractions (retained/dropped/IDW/krig).

    Each curve spans only the fractions where its pool is defined.
    """
    import matplotlib.pyplot as plt
    
    # Define font sizes consistent with the reference style
    labelsz = fontsize
    titlesz = fontsize
    ticksz = fontsize - 2
    legendsz = fontsize - 3

    # Slightly increased height to accommodate top title and horizontal legend comfortably
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    
    for ax, (mk, ylab) in zip(axes, _METRICS):
        x, y = _xy(results, "model_ret", mk)
        ax.plot(x, y, "o-", color=C_RET, label="IonoDGNN (Retained)")
        
        x, y = _xy(results, "model_drp", mk)
        ax.plot(x, y, "s-", color=C_DRP, label="IonoDGNN (Dropped)")
        
        partial_results = {f: results[f] for f in results if results[f]["model_ret"] is not None}
        x, y = _xy(partial_results, "idw", mk)
        ax.plot(x, y, "^-", color=C_IDW, label="IDW (Dropped)")
        
        x, y = _xy(partial_results, "krig", mk)
        if x.size:
            ax.plot(x, y, "v-", color=C_KRIG, label="Kriging (Dropped)")
        
        # Style axes and grid
        ax.set_xlabel("History dropped (%)", fontsize=labelsz, fontweight="bold", color="#111111", labelpad=10)
        ax.set_ylabel(ylab, fontsize=labelsz, fontweight="bold", color="#111111", labelpad=10)
        ax.set_xticks([f * 100.0 for f in sorted(results)])
        ax.tick_params(labelsize=ticksz, length=4, colors="#111111")
        ax.grid(True, ls="--", alpha=0.25, color="#111111")

    # Figure level title
    fig.suptitle("Coverage Dropout", fontsize=titlesz, fontweight="bold", color="#111111", y=0.98)
    
    # Retrieve handles and labels for a single centered horizontal legend
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4,
               fontsize=legendsz, frameon=False, columnspacing=1.5, handletextpad=0.5, bbox_to_anchor=(0.5, 0.91))
    
    # Adjust tight_layout boundaries to leave proper vertical clearance for title and legend
    plt.tight_layout(rect=[0, 0, 1, 0.84])
    
    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"saved {save_path}")
    plt.show()
    return fig


def plot_station_dropout(station_results, metric="bss", save_path=None, fontsize=14):
    """Grouped bars of retained vs dropped model scores per dark station.

    Args:
        station_results: dict keyed by station name; each value holds
            {"metrics": pools} as returned by evaluate_station_dropout.
        metric: metric key from _compute_metrics ("bss" by default).
    """
    import matplotlib.pyplot as plt

    labelsz = fontsize
    ticksz = fontsize - 2
    legendsz = fontsize - 3

    stations = list(station_results)
    ret = [station_results[s]["metrics"]["model_ret"][metric] for s in stations]
    drp = [station_results[s]["metrics"]["model_drp"][metric] for s in stations]

    ylab = dict(_METRICS).get(metric, metric.upper())
    x = np.arange(len(stations))
    width = 0.32

    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    b_ret = ax.bar(x - 0.18, ret, width, color=C_RET, label="IonoDGNN (Retained)")
    b_drp = ax.bar(x + 0.18, drp, width, color=C_DRP, label="IonoDGNN (Dropped)")
    for bars in (b_ret, b_drp):
        ax.bar_label(bars, fmt="%.3f", fontsize=ticksz, color="#111111", padding=3)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{s.upper()} dropped" for s in stations],
                       fontsize=labelsz, fontweight="bold", color="#111111")
    ax.set_ylabel(ylab, fontsize=labelsz, fontweight="bold", color="#111111", labelpad=10)
    ax.tick_params(labelsize=ticksz, length=4, colors="#111111")
    ax.grid(True, axis="y", ls="--", alpha=0.25, color="#111111")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(0, max(ret + drp) * 1.15)

    fig.suptitle("Station Dropout", fontsize=labelsz, fontweight="bold",
                 color="#111111", y=0.98)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2,
               fontsize=legendsz, frameon=False, columnspacing=1.5,
               handletextpad=0.5, bbox_to_anchor=(0.5, 0.92))
    plt.tight_layout(rect=[0, 0, 1, 0.86])

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"saved {save_path}")
    plt.show()
    return fig

