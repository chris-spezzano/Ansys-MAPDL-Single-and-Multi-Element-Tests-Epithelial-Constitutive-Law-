"""
PINN Constitutive Parameter Identification — Top-level Runner
==============================================================

Usage
-----
Full training run (uses extensions/pinn/configs/pinn_defaults.yaml):
    python -m extensions.pinn.run_pinn

Override config values on the command line:
    python -m extensions.pinn.run_pinn --stride 5 --n-epochs-adam 10000

Quick smoke-test (stride=50 → 6 frames, 200 Adam epochs):
    python -m extensions.pinn.run_pinn --stride 50 --n-epochs-adam 200 --n-epochs-lbfgs 20

Export params from existing checkpoint without re-training:
    python -m extensions.pinn.run_pinn --export-only extensions/pinn/checkpoints/pinn_checkpoint.pt

Pipeline stages
---------------
  1. vtu_parser   → load VTU frames (PyVista)
  2. vm_stress    → compute NH virial stress per frame
  3. dataset      → assemble (X, y) corpus
  4. pinn_model   → InputEncoder + NHConstitutiveModule
  5. physics_loss → data + equilibrium + thermodynamic terms
  6. train_pinn   → Adam + L-BFGS
  7. export_params→ fitted params → defaults_extended.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def _load_config(cfg_path: str | Path) -> dict:
    with open(cfg_path) as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description='PINN parameter identification')

    # Config file
    parser.add_argument(
        '--config',
        default=str(Path(__file__).parent / 'configs' / 'pinn_defaults.yaml'),
        help='Path to YAML config (default: pinn_defaults.yaml)',
    )

    # Quick overrides
    parser.add_argument('--stride',         type=int,   default=None)
    parser.add_argument('--conditions',     type=str,   default=None,
                        choices=['adhesion', 'proliferation', 'both', 'all'])
    parser.add_argument('--n-epochs-adam',  type=int,   default=None)
    parser.add_argument('--n-epochs-lbfgs', type=int,   default=None)
    parser.add_argument('--device',         type=str,   default=None)
    parser.add_argument('--n-hidden',       type=int,   default=None,
                        help='Encoder hidden layer width (default: from config, usually 64)')
    parser.add_argument('--init-K',         type=float, default=None,
                        help='Initial guess for K_mod (default: from config, usually 5.0)')
    parser.add_argument('--w-thermo',       type=float, default=None,
                        help='Thermodynamic loss weight (default: from config)')
    parser.add_argument('--val-condition-ids', type=int, nargs='+', default=None,
                        metavar='ID',
                        help='Condition IDs to hold out as validation (e.g. --val-condition-ids 1)')
    parser.add_argument('--freeze-K', action='store_true', default=False,
                        help='Freeze K_mod at its init value; only fit gamma0, kappa0, Lambda0')
    parser.add_argument('--synthetic-aug', action='store_true', default=False,
                        help='Augment training set with synthetic orthogonal-mode stress samples'
                             ' (pins identifiability of K_mod, gamma0, kappa0 independently)')
    parser.add_argument('--run-tag',  type=str, default=None,
                        help='Override the auto-generated checkpoint subdirectory name')

    # Export-only mode
    parser.add_argument(
        '--export-only',
        type=str, default=None,
        metavar='CHECKPOINT',
        help='Skip training; just export params from this checkpoint',
    )

    args = parser.parse_args()
    cfg  = _load_config(args.config)

    # Apply command-line overrides
    if args.stride              is not None: cfg['data']['stride']                    = args.stride
    if args.conditions          is not None: cfg['data']['conditions']                = args.conditions
    if args.n_epochs_adam       is not None: cfg['training']['n_epochs_adam']         = args.n_epochs_adam
    if args.n_epochs_lbfgs      is not None: cfg['training']['n_epochs_lbfgs']        = args.n_epochs_lbfgs
    if args.device              is not None: cfg['training']['device']                = args.device
    if args.n_hidden            is not None: cfg['model']['n_hidden']                 = args.n_hidden
    if args.init_K              is not None: cfg['model']['init_K']                   = args.init_K
    if args.w_thermo            is not None: cfg['training']['w_thermo']              = args.w_thermo
    if args.val_condition_ids   is not None: cfg['training']['val_condition_ids']     = args.val_condition_ids
    cfg['training']['freeze_K']      = args.freeze_K
    cfg['training']['synthetic_aug'] = args.synthetic_aug

    # ------------------------------------------------------------------
    # Build a descriptive checkpoint subdirectory so sequential runs
    # never overwrite each other.
    # ------------------------------------------------------------------
    if args.run_tag:
        run_tag = args.run_tag
    else:
        parts = [
            f'adam{cfg["training"]["n_epochs_adam"]}',
            f'lbfgs{cfg["training"]["n_epochs_lbfgs"]}',
            f'h{cfg["model"]["n_hidden"]}',
            f'wt{cfg["training"]["w_thermo"]}',
        ]
        val_ids = cfg['training'].get('val_condition_ids')
        if val_ids:
            parts.append('val' + '-'.join(str(v) for v in val_ids))
        if args.freeze_K:
            parts.append('freezeK')
        if args.synthetic_aug:
            parts.append('synth')
        run_tag = '_'.join(parts)

    cfg['output']['checkpoint_dir'] = str(Path(cfg['output']['checkpoint_dir']) / run_tag)
    print(f'[run_pinn] Run tag: {run_tag}')
    print(f'[run_pinn] Checkpoint dir: {cfg["output"]["checkpoint_dir"]}')

    defaults_yaml = Path(cfg['output']['defaults_yaml'])

    # ------------------------------------------------------------------
    # Export-only path
    # ------------------------------------------------------------------
    if args.export_only:
        from extensions.pinn.export_params import load_checkpoint, export_yaml, write_report
        model, meta = load_checkpoint(args.export_only)
        params = export_yaml(model, defaults_yaml)
        if meta.get('history'):
            rpt = Path(args.export_only).parent / 'pinn_report.txt'
            write_report(params, meta['history'], rpt)
        return

    # ------------------------------------------------------------------
    # Full training path
    # ------------------------------------------------------------------
    from extensions.pinn.train_pinn   import train, plot_history
    from extensions.pinn.export_params import export_yaml, write_report
    from extensions.pinn.dataset       import plot_corpus_overview

    d  = cfg['data']
    m  = cfg['model']
    t  = cfg['training']
    o  = cfg['output']

    model, history = train(
        data_root       = d['root'],
        conditions      = d['conditions'],
        stride          = d['stride'],
        cache_csv       = d.get('cache_csv'),
        n_epochs_adam   = t['n_epochs_adam'],
        n_epochs_lbfgs  = t['n_epochs_lbfgs'],
        lr_adam         = t['lr_adam'],
        n_hidden        = m['n_hidden'],
        init_K          = m['init_K'],
        init_g          = m['init_g'],
        init_k          = m['init_k'],
        init_lam        = m['init_lam'],
        w_data          = t['w_data'],
        w_eq_max        = t['w_eq_max'],
        w_thermo        = t['w_thermo'],
        log_every           = t['log_every'],
        checkpoint_dir      = o['checkpoint_dir'],
        device_str          = t['device'],
        val_condition_ids   = t.get('val_condition_ids'),
        freeze_K            = t.get('freeze_K', False),
        use_synthetic_aug   = t.get('synthetic_aug', False),
    )

    # Export parameters to defaults_extended.yaml
    if defaults_yaml.exists():
        params = export_yaml(
            model, defaults_yaml,
            condition_label=d['conditions'],
        )
        ckpt_dir = Path(o['checkpoint_dir'])
        write_report(params, history, ckpt_dir / 'pinn_report.txt',
                     condition_label=d['conditions'])
    else:
        print(f'[run_pinn] defaults_yaml not found at {defaults_yaml}; skipping export.')
        print(f'           Fitted params: {model.param_summary()}')

    # Save loss curves
    ckpt_dir = Path(o['checkpoint_dir'])
    plot_history(history, save_path=ckpt_dir / 'loss_curves.png')
    print(f'[run_pinn] All outputs in: {ckpt_dir}')
    print(f'[run_pinn] Loss curves saved to {ckpt_dir}/loss_curves.png')


if __name__ == '__main__':
    main()
