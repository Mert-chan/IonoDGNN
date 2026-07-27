"""
----------------------------------------------------
@file: config.py
@author: Mert-chan
@date: 2026-05-07 (Updated)
@brief: Configuration for IonoDGNN experiments.
----------------------------------------------------
"""
import json
import sys
import argparse
from pathlib import Path
from datetime import datetime
from argparse import Namespace

try:
    from IPython import get_ipython
except ImportError:
    get_ipython = None


def is_notebook() -> bool:
    try:
        if get_ipython is None:
            return False
        shell = get_ipython().__class__.__name__
        return shell == 'ZMQInteractiveShell' or 'google.colab' in str(get_ipython())
    except Exception:
        return False


def get_args(parse_cli=True):
    parser = argparse.ArgumentParser(description='IonoDGNN')

    parser.add_argument('--dataset', type=str, default=None)
    parser.add_argument('--obs_feats', type=str, nargs='+', default=None)
    parser.add_argument('--eph_feats', type=str, nargs='+', default=None)
    parser.add_argument('--edge_feats', type=str, nargs='+', default=None)
    parser.add_argument('--target_var', type=str, default=None)
    parser.add_argument('--graph_mode', type=str, default=None)
    parser.add_argument('--k_neighbors', type=int, default=None)
    parser.add_argument('--history_length', type=int, default=None)
    parser.add_argument('--target_length', type=int, default=None)
    parser.add_argument('--horizon', type=int, default=None)
    parser.add_argument('--batch_size', type=int, default=None)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--num_workers', type=int, default=None)
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--weight_decay', type=float, default=None)
    parser.add_argument('--warmup_epochs', type=int, default=None)
    parser.add_argument('--min_lr', type=float, default=None)
    parser.add_argument('--save_every', type=int, default=None)
    parser.add_argument('--use_amp', type=lambda x: x.lower() == 'true', default=None)
    parser.add_argument('--threshold', type=float, default=None)
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--model_type', type=str, default=None)
    parser.add_argument('--hidden', type=int, default=None)
    parser.add_argument('--dropout', type=float, default=None)
    parser.add_argument('--gnn_layers', type=int, nargs=2, default=None)
    parser.add_argument('--num_heads', type=int, default=None)
    parser.add_argument('--temporal_heads', type=int, default=None)
    parser.add_argument('--save_dir', type=str, default=None)
    parser.add_argument('--run_name', type=str, default=None)
    parser.add_argument('--eval_only', action='store_true')
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--config', type=str, default=None)

    if not parse_cli or is_notebook():
        args = parser.parse_args([])
    else:
        args = parser.parse_args()

    # Auto-load config from checkpoint directory
    if args.checkpoint is not None and args.config is None:
        checkpoint_dir = Path(args.checkpoint).parent
        config_json = checkpoint_dir / 'config.json'
        if config_json.exists():
            print(f"[config] Auto-loading from checkpoint dir: {config_json}")
            args.config = str(config_json)

    if args.config is not None:
        config_path = Path(args.config)
        if not config_path.exists():
            raise FileNotFoundError(f"Config not found: {config_path}")

        with open(config_path) as f:
            config = json.load(f)

        for key, value in vars(args).items():
            if key != 'config' and value is not None:
                if key in config and config[key] != value:
                    print(f"[config] Override {key}: {config[key]} -> {value}")
                config[key] = value

        if args.checkpoint:
            config['checkpoint'] = args.checkpoint
            config['save_dir'] = str(Path(args.checkpoint).parent)
        if args.eval_only:
            config['eval_only'] = True

        return Namespace(**config)

    config_dir = Path(__file__).parent / "configs"
    settings_path = config_dir / "settings.json"
    models_path = config_dir / "models.json"

    with open(settings_path) as f:
        config = json.load(f)
    with open(models_path) as f:
        models = json.load(f)

    if args.model_type is None:
        args.model_type = 'ionodgnn'
        print(f"[config] Defaulting to model_type='ionodgnn'")
    if args.device is None:
        args.device = 'cuda:0'

    if args.model_type not in models:
        raise ValueError(f"Model '{args.model_type}' not found. Available: {list(models.keys())}")

    config['_settings'] = config.copy()
    config['_model_config'] = models[args.model_type].copy()
    config['_model_name'] = args.model_type

    config.update(models[args.model_type])

    for key, value in vars(args).items():
        if value is not None:
            config[key] = value


    if '{timestamp}' in config.get('save_dir', ''):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        config['save_dir'] = config['save_dir'].replace('{timestamp}', ts)
        if config.get('run_name'):
            config['save_dir'] += f"_{config['run_name']}"
        config['save_dir'] += f"_{config['model_type']}"

    return Namespace(**config)


def save_config(args, save_dir: str, model_config: dict = None, metadata: dict = None):
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    config_dict = {}
    for key, value in vars(args).items():
        if not key.startswith('_'):
            try:
                json.dumps(value)
                config_dict[key] = value
            except (TypeError, ValueError):
                config_dict[key] = str(value)

    if model_config is not None:
        config_dict['_model_config'] = {
            k: list(v) if isinstance(v, tuple) else v
            for k, v in model_config.items()
        }

    if metadata is not None:
        config_dict['_climatology'] = metadata.get('climatology', {})
        config_dict['_dims'] = list(metadata.get('dims', ()))
    with open(Path(save_dir) / 'config.json', 'w') as f:
        json.dump(config_dict, f, indent=2)
    print(f"[config] Saved to {Path(save_dir) / 'config.json'}")