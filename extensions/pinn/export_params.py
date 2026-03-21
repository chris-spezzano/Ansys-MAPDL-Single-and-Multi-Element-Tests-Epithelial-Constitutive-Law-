"""
PINN Pipeline — Step 7: Export Fitted Parameters to YAML
==========================================================

Teaching note — Closing the loop
----------------------------------
After training, the PINN holds four scalars in its nn.Parameter objects:
    K_mod, γ₀, κ₀, Λ₀

These are the continuum constitutive parameters that best reproduce the
Nagai-Honda vertex model mechanics.  This module exports them to the
``defaults_extended.yaml`` file that the MAPDL solver reads at run time.

The export pipeline:
    1. Load checkpoint (from train_pinn.py)
    2. Read constitutive parameter values
    3. Load existing defaults_extended.yaml
    4. Update K_mod, gamma0, kappa0, Lambda0 entries
    5. Write back YAML (preserving all other settings)

Additionally we export a human-readable report so you have a record of
how the parameters were derived and from which dataset.
"""

from __future__ import annotations

from pathlib import Path
from datetime import datetime

import torch
import yaml

from .pinn_model import EpithelialPINN


# ---------------------------------------------------------------------------
# Load checkpoint
# ---------------------------------------------------------------------------

def load_checkpoint(checkpoint_path: str | Path) -> tuple[EpithelialPINN, dict]:
    """
    Restore a trained EpithelialPINN from a .pt checkpoint file.

    Returns
    -------
    model   : EpithelialPINN with weights restored
    meta    : dict containing normaliser, param_summary, history, feature_names
    """
    ckpt = torch.load(str(checkpoint_path), map_location='cpu',
                      weights_only=False)

    # Infer architecture from state dict key shapes
    enc_w = ckpt['model_state_dict']['encoder.net.0.weight']
    n_inputs = enc_w.shape[1]
    n_hidden  = enc_w.shape[0]

    model = EpithelialPINN(n_inputs=n_inputs, n_hidden=n_hidden)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    meta = {
        'normaliser'   : ckpt.get('normaliser'),
        'param_summary': ckpt.get('param_summary'),
        'history'      : ckpt.get('history'),
        'feature_names': ckpt.get('feature_names'),
    }
    return model, meta


# ---------------------------------------------------------------------------
# YAML writer
# ---------------------------------------------------------------------------

def export_yaml(
    model_or_checkpoint: 'EpithelialPINN | str | Path',
    defaults_yaml_path: str | Path,
    *,
    condition_label: str = 'pinn_fitted',
    dry_run:         bool = False,
) -> dict:
    """
    Write the four PINN-fitted constitutive parameters into defaults_extended.yaml.

    Parameters
    ----------
    model_or_checkpoint : a trained EpithelialPINN *or* path to .pt checkpoint
    defaults_yaml_path  : path to ``extensions/configs/defaults_extended.yaml``
    condition_label     : short label written to the YAML comment
    dry_run             : if True, print the update dict but do NOT write file

    Returns
    -------
    params : dict  { K_mod, gamma0, kappa0, Lambda0 }
    """
    # Load model if checkpoint path given
    if isinstance(model_or_checkpoint, (str, Path)):
        model, _ = load_checkpoint(model_or_checkpoint)
    else:
        model = model_or_checkpoint

    params = model.param_summary()

    # Read existing YAML
    yaml_path = Path(defaults_yaml_path)
    with open(yaml_path, 'r') as f:
        cfg = yaml.safe_load(f)

    # Map PINN param names → YAML material property keys
    # These must match the prop() indices in usermat_extended.F
    PINN_TO_YAML = {
        'K_mod'  : 'K_mod',
        'gamma0' : 'gamma0',
        'kappa0' : 'kappa0',
        'Lambda0': 'Lambda0',
    }

    old_vals = {}
    for pinn_key, yaml_key in PINN_TO_YAML.items():
        if yaml_key in cfg.get('material', {}):
            old_vals[yaml_key] = cfg['material'][yaml_key]
            if not dry_run:
                cfg['material'][yaml_key] = round(params[pinn_key], 6)

    if dry_run:
        print('[export] DRY RUN — would update:')
        for pinn_key, yaml_key in PINN_TO_YAML.items():
            print(f'  {yaml_key}: {old_vals.get(yaml_key, "N/A")} → {params[pinn_key]:.6f}')
        return params

    # Write updated YAML
    # Prepend a comment (YAML roundtrip doesn't preserve comments by default,
    # so we insert a brief provenance header at the top of the file)
    header = (
        f'# Auto-updated by export_params.py on {datetime.now():%Y-%m-%d %H:%M}\n'
        f'# Source: PINN fit  condition={condition_label}\n'
        f'# K_mod={params["K_mod"]:.4f}  gamma0={params["gamma0"]:.4f}'
        f'  kappa0={params["kappa0"]:.4f}  Lambda0={params["Lambda0"]:.4f}\n'
    )

    with open(yaml_path, 'w') as f:
        f.write(header)
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)

    print(f'[export] Updated {yaml_path}')
    for pinn_key, yaml_key in PINN_TO_YAML.items():
        print(f'  {yaml_key}: {old_vals.get(yaml_key, "N/A")} → {params[pinn_key]:.6f}')

    return params


# ---------------------------------------------------------------------------
# Standalone report writer
# ---------------------------------------------------------------------------

def write_report(
    params: dict,
    history: dict | None,
    output_path: str | Path,
    condition_label: str = 'unknown',
):
    """
    Write a plain-text provenance report describing the fitted parameters.

    Useful for reproducibility — paste into a lab notebook or commit message.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    final_loss_adam  = history['adam_loss'][-1]  if history and history.get('adam_loss')  else 'N/A'
    final_loss_lbfgs = history['lbfgs_loss'][-1] if history and history.get('lbfgs_loss') else 'N/A'

    lines = [
        '=' * 60,
        'PINN Constitutive Parameter Identification Report',
        '=' * 60,
        f'Date        : {datetime.now():%Y-%m-%d %H:%M}',
        f'Condition   : {condition_label}',
        '',
        'Fitted parameters',
        '-' * 40,
        f'  K_mod    = {params.get("K_mod",   "?"):.6f}',
        f'  gamma0   = {params.get("gamma0",  "?"):.6f}',
        f'  kappa0   = {params.get("kappa0",  "?"):.6f}',
        f'  Lambda0  = {params.get("Lambda0", "?"):.6f}',
        '',
        'Training convergence',
        '-' * 40,
        f'  Final Adam loss   : {final_loss_adam}',
        f'  Final L-BFGS loss : {final_loss_lbfgs}',
        '',
        'Physics interpretation',
        '-' * 40,
        '  K_mod  → bulk-like area modulus; compare to K_NH = 50 (NH units)',
        '  gamma0 → shear modulus; compare to Gamma_NH = 1',
        '  kappa0 → shape-index stiffness (≈ κ₀ in USERMAT)',
        '  Lambda0→ effective line-tension offset (≈ Λ_cc at continuum scale)',
        '=' * 60,
    ]

    with open(output_path, 'w') as f:
        f.write('\n'.join(lines) + '\n')

    print(f'[export] Report saved: {output_path}')


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Export PINN params to YAML')
    parser.add_argument('checkpoint',   help='Path to pinn_checkpoint.pt')
    parser.add_argument('defaults_yaml', help='Path to defaults_extended.yaml')
    parser.add_argument('--label',      default='pinn_fitted',
                        help='Condition label for provenance comment')
    parser.add_argument('--dry-run',    action='store_true',
                        help='Print update without writing file')
    args = parser.parse_args()

    model, meta = load_checkpoint(args.checkpoint)
    params = export_yaml(
        model, args.defaults_yaml,
        condition_label=args.label,
        dry_run=args.dry_run,
    )

    if not args.dry_run and meta.get('history'):
        report_path = Path(args.checkpoint).parent / 'pinn_report.txt'
        write_report(params, meta['history'], report_path, condition_label=args.label)
