#!/usr/bin/env python
"""
----------------------------------------------------
@file: run.py
@author: Mert-chan
@date: 2026-05-07 (Updated)
@brief: IonoDGNN training and evaluation entry point.
----------------------------------------------------
Usage:
    python run.py --model_type ionodgnn --run_name full
    python run.py --model_type ionodgnn_nograph --epochs 10
    python run.py --eval_only --checkpoint exp_runs/run_XXXX_ionodgnn/best_model.pt
    python run.py --config exp_runs/run_XXXX_ionodgnn/config.json --run_name rerun
"""
import os
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve()
SOURCE_DIR = SCRIPT_DIR.parent
PROJECT_ROOT = SOURCE_DIR.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
sys.path.insert(0, str(PROJECT_ROOT))
print(f"Project root: {PROJECT_ROOT}")
import torch
from config import get_args, save_config
from model.IonoDGNN import IonoDGNN
from helpers.dataprep import prepare_pydg_pipeline
from helpers.training import train_model, make_deterministic, reset_gpu_state, initialize_weights
from helpers.testing import evaluate_model


def build_model(args, metadata=None):
    """Build model from args. Uses metadata dims if available, else falls back to saved _dims."""
    if metadata is not None:
        dims = metadata['dims']
    elif hasattr(args, '_dims'):
        dims = tuple(args._dims)
    else:
        raise ValueError("No dims available. Provide metadata or load from saved config.")

    target_length = args.target_length

    # Use saved _model_config if available (eval mode), otherwise build from args
    if hasattr(args, '_model_config') and args._model_config is not None:
        mc = args._model_config
        model_config = dict(
            dims=dims,
            output=(target_length, 2),
            hidden=mc['hidden'],
            dropout=mc['dropout'],
            gnn_layers=tuple(mc['gnn_layers']),
            num_heads=mc['num_heads'],
            temporal_heads=mc['temporal_heads'],
            history_module=tuple(mc['history_module']),
            prediction_module=tuple(mc['prediction_module']),
        )
    else:
        model_config = dict(
            dims=dims,
            output=(target_length, 2),
            hidden=args.hidden,
            dropout=args.dropout,
            gnn_layers=tuple(args.gnn_layers),
            num_heads=args.num_heads,
            temporal_heads=args.temporal_heads,
            history_module=tuple(args.history_module),
            prediction_module=tuple(args.prediction_module),
        )

    return IonoDGNN(**model_config), model_config

def main():
    args = get_args()
    reset_gpu_state()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    if torch.cuda.is_available():
        torch.cuda.set_device(device)
    print(f"Device: {device}")

    make_deterministic(args.seed)
    dataset_path = Path(args.dataset)
    if not dataset_path.is_absolute():
        dataset_path = DATASET_DIR / dataset_path
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    result = prepare_pydg_pipeline(
        dataset_path=dataset_path,
        obs_feats=args.obs_feats,
        eph_feats=args.eph_feats,
        target_var=args.target_var,
        edge_feats=args.edge_feats,
        graph_mode=args.graph_mode,
        k_neighbors=args.k_neighbors,
        mode='multi',
        history_length=args.history_length,
        target_length=args.target_length,
        horizon=args.horizon,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        verbose=True,
    )

    loaders = result['loaders']
    metadata = result['metadata']
    climatology_rate = metadata['climatology']['event_rate']

    model, model_config = build_model(args, metadata)
    model = model.to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel: {args.model_type}  Params: {n_params:,}")

    if args.eval_only:
        print(f"\nLoading checkpoint: {args.checkpoint}")
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'], strict=True)
        print(f"  Loaded from epoch {ckpt.get('epoch', '?')}")
    else:
        save_config(args, args.save_dir, model_config=model_config, metadata=metadata)

        config = {
            '_model_name': args.model_type,
            '_model_config': model_config,
            '_settings': {k: v for k, v in vars(args).items() if not k.startswith('_')},
            'climatology_rate': climatology_rate,
        }

        model, history = train_model(
            model=model,
            loaders=loaders,
            device=device,
            climatology_rate=climatology_rate,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            warmup_epochs=args.warmup_epochs,
            min_lr=args.min_lr,
            save_dir=args.save_dir,
            save_every=args.save_every,
            use_amp=args.use_amp,
            config=config,
        )

        best_path = os.path.join(args.save_dir, "best_model.pt")
        if os.path.exists(best_path):
            ckpt = torch.load(best_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt['model_state_dict'])
            print(f"\nLoaded best model from epoch {ckpt['epoch']}")

    test_results = evaluate_model(
        model=model,
        loader=loaders['test'],
        device=device,
        climatology_rate=climatology_rate,
        threshold=args.threshold,
        save_dir=args.save_dir,
        split_name="Test",
    )

    r = test_results
    print(f"\n{'='*70}")
    print(f"TEST RESULTS ({args.model_type})")
    print(f"{'='*70}")
    print(f"  Loss: {r['loss']:.4f}  BSS: {r['bss']:.4f}  Brier: {r['brier']:.4f}")
    print(f"  ROC-AUC: {r['roc_auc']:.4f}  PR-AUC: {r['pr_auc']:.4f}")
    print(f"  POD: {r['pod']:.4f}  FAR: {r['far']:.4f}  CSI: {r['csi']:.4f}  TSS: {r['tss']:.4f}")
    print(f"  Samples: {r['total_samples']:,}  Events: {r['event_samples']:,}")

    if r.get('nohist_node', r.get('new_node')) is not None:
        n = r.get('nohist_node', r.get('new_node'))
        print(f"  No-history nodes: BSS={n['bss']:.4f}  AUC={n['roc_auc']:.4f}  CSI={n['csi']:.4f}  (n={n['n_samples']:,})")

    print(f"\nDone. Results in: {args.save_dir}")


if __name__ == "__main__":
    main()