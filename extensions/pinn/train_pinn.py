"""
PINN Pipeline — Step 6: Training Loop
=======================================

Teaching note — Why two optimisers?
-------------------------------------
Phase 1 — Adam (stochastic gradient descent with momentum)
  Adam is robust, handles saddle points well, and converges quickly to a
  neighbourhood of the minimum.  It's the right choice for the first few
  thousand iterations because it can escape poor initial conditions.

  Downside: Adam never fully converges; it keeps oscillating around the
  minimum.  For constitutive parameter identification we want the *exact*
  minimum, not just a neighbourhood.

Phase 2 — L-BFGS (limited-memory quasi-Newton)
  L-BFGS approximates the Hessian and takes Newton-like steps.  For smooth,
  low-dimensional problems (we have only 4 constitutive params + ~8 500
  encoder weights) it converges to machine precision in O(100) iterations.

  Requirement: L-BFGS needs to evaluate the loss (and gradient) *multiple
  times per step* inside a closure.  This means we pass a closure function
  rather than just calling loss.backward() directly.

Training schedule
-----------------
  Epoch 1–5000   Adam        lr = 1e-3
  Epoch 5001–6000 L-BFGS     max_iter=20 per step, tolerance=1e-9

Loss weight schedule
--------------------
  We start with w_eq = 0 (pure data fit) and gradually increase it.
  This prevents the equilibrium constraint from dominating early when
  the model is still far from the data manifold.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.optim as optim

from .pinn_model    import EpithelialPINN
from .physics_loss  import total_loss
from .dataset       import build_dataset, to_tensors


# ---------------------------------------------------------------------------
# Data normaliser  (z-score per feature)
# ---------------------------------------------------------------------------

class Normaliser:
    """
    Compute mean/std from a numpy array and apply z-score scaling.

    Teaching note
    -------------
    Neural networks train much better when all inputs are O(1).  Our raw
    features span very different scales:
        J      ≈  0.7–1.3
        M_ij   ≈  0.0–1.0
        mean_q ≈  3.5–4.5
        t_norm ≈  0.0–1.0
        lambda_cc ≈ 0.0–1.15

    After z-scoring, each feature has mean ≈ 0 and std ≈ 1.  This makes
    the gradient magnitudes similar across all inputs and speeds up training
    by ~10×.
    """

    def __init__(self, X: np.ndarray):
        self.mean = X.mean(axis=0)
        self.std  = X.std(axis=0).clip(min=1e-6)

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / self.std

    def to_dict(self) -> dict:
        return {'mean': self.mean.tolist(), 'std': self.std.tolist()}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _forward_loss(model, X, y, w_data, w_eq, w_thermo):
    """Single forward + loss computation, returns (sigma_pred, loss, info)."""
    sigma_pred = model(X)
    loss, info = total_loss(
        model, sigma_pred, y,
        centroids=None,
        w_data=w_data, w_eq=w_eq, w_thermo=w_thermo,
    )
    return sigma_pred, loss, info


# ---------------------------------------------------------------------------
# Training function
# ---------------------------------------------------------------------------

def _condition_split(
    df: pd.DataFrame,
    val_condition_ids: list[int] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Split row indices into train/val sets by holding out entire conditions.

    Splitting by condition (not randomly by row) avoids data leakage:
    consecutive frames within one condition are nearly identical, so a
    random 80/20 split would give unrealistically low val loss.

    Holding out one full condition tests genuine generalisation —
    "can the model predict mechanics for an adhesion strength it never saw?"

    If val_condition_ids is None, the highest condition_id is held out.
    """
    if val_condition_ids is None:
        val_condition_ids = [int(df['condition_id'].max())]
    val_mask   = df['condition_id'].isin(val_condition_ids).to_numpy()
    train_idx  = np.where(~val_mask)[0]
    val_idx    = np.where(val_mask)[0]
    return train_idx, val_idx


def train(
    data_root: str | Path,
    *,
    conditions:          str        = 'adhesion',
    stride:              int        = 10,
    cache_csv:           str | Path | None = None,
    val_condition_ids:   list[int] | None  = None,
    n_epochs_adam:       int        = 5_000,
    n_epochs_lbfgs:      int        = 500,
    lr_adam:             float      = 1e-3,
    n_hidden:            int        = 64,
    init_K:              float      = 5.0,
    init_g:              float      = 1.0,
    init_k:              float      = 0.5,
    init_lam:            float      = 0.5,
    w_data:              float      = 1.0,
    w_eq_max:            float      = 0.1,
    w_thermo:            float      = 1.0,
    log_every:           int        = 200,
    checkpoint_dir:      str | Path | None = None,
    device_str:          str        = 'cpu',
    freeze_K:            bool       = False,
    use_synthetic_aug:   bool       = False,
) -> tuple[EpithelialPINN, dict]:
    """
    Full training pipeline: load data → condition-split → normalise → Adam → L-BFGS.

    Parameters
    ----------
    data_root          : path to the data root directory
    conditions         : 'adhesion', 'proliferation', or 'both'
    stride             : VTU sub-sampling stride (10 = fast debug)
    cache_csv          : path to cache the parsed dataset as CSV
    val_condition_ids  : list of condition_id ints to hold out as validation.
                         Default: hold out the highest condition_id.
                         e.g. [2] holds out the 1.15 adhesion condition.
    n_epochs_adam      : number of Adam steps
    n_epochs_lbfgs     : number of L-BFGS steps (each does multiple inner evals)

    Returns
    -------
    model   : trained EpithelialPINN
    history : dict with keys:
                'adam_train'    list[float]   per-epoch training loss
                'adam_val'      list[float]   per-epoch validation loss
                'adam_data'     list[float]   data-only term (no physics weights)
                'lbfgs_loss'    list[float]   per-step L-BFGS loss
                'param_log'     dict          param history at log_every steps
                'params'        dict          final constitutive params
                'val_conds'     list[int]     which condition_ids were held out
                'train_conds'   list[int]
    """
    import pandas as pd
    device = torch.device(device_str)

    # ------------------------------------------------------------------
    # 1. Load and prepare data
    # ------------------------------------------------------------------
    print('\n=== PINN Training ===')
    print('[1/6] Loading dataset...')
    df = build_dataset(
        data_root, conditions=conditions, stride=stride,
        cache_csv=cache_csv, verbose=True,
    )

    # Condition split BEFORE augmentation so synthetic points always go to
    # train — they must never leak into val (val should be real data only).
    # ------------------------------------------------------------------
    # 2. Condition-stratified train/val split
    # ------------------------------------------------------------------
    train_idx, val_idx = _condition_split(df, val_condition_ids)
    train_conds = sorted(df.iloc[train_idx]['condition_id'].unique().tolist())
    val_conds   = sorted(df.iloc[val_idx]['condition_id'].unique().tolist())
    print(f'      Train conditions: {train_conds}  ({len(train_idx)} samples)')
    print(f'      Val   conditions: {val_conds}    ({len(val_idx)} samples)')

    # Optionally augment the TRAINING split with synthetic orthogonal samples.
    # Augmentation is appended AFTER the split so val remains real-data-only.
    # The extra column '_aug_mode' is dropped before to_tensors.
    if use_synthetic_aug:
        from .synthetic_data import make_augmentation_df, augmentation_summary
        df_aug = make_augmentation_df()
        augmentation_summary(df_aug)
        # Drop diagnostic column before concatenating
        df_aug = df_aug.drop(columns=['_aug_mode'], errors='ignore')
        df_train_real = df.iloc[train_idx].copy()
        df_train_aug  = pd.concat([df_train_real, df_aug], ignore_index=True)
        df_val        = df.iloc[val_idx].copy()
        X_tr_np, y_tr_np, feat_names = to_tensors(df_train_aug)
        X_va_np, y_va_np, _          = to_tensors(df_val)
        print(f'      [aug] Train: {len(df_train_real)} real + {len(df_aug)} synthetic = {len(df_train_aug)} total')
    else:
        X_np, y_np, feat_names = to_tensors(df)
        X_tr_np = X_np[train_idx]
        y_tr_np = y_np[train_idx]
        X_va_np = X_np[val_idx]
        y_va_np = y_np[val_idx]

    print(f'      Features: {feat_names}')
    print(f'      X_train: {X_tr_np.shape},  X_val: {X_va_np.shape}')

    # ------------------------------------------------------------------
    # 3. Normalise inputs  (fit on TRAIN only — no val leakage)
    # ------------------------------------------------------------------
    print('[2/6] Normalising inputs...')
    norm      = Normaliser(X_tr_np)
    X_norm_tr = norm.transform(X_tr_np)
    X_norm_va = norm.transform(X_va_np)

    X_tr = torch.tensor(X_norm_tr, dtype=torch.float32, device=device)
    y_tr = torch.tensor(y_tr_np,   dtype=torch.float32, device=device)
    X_va = torch.tensor(X_norm_va, dtype=torch.float32, device=device)
    y_va = torch.tensor(y_va_np,   dtype=torch.float32, device=device)

    # ------------------------------------------------------------------
    # 4. Build model
    # ------------------------------------------------------------------
    print('[3/6] Building model...')
    model = EpithelialPINN(
        n_inputs=X_tr.shape[1],
        n_hidden=n_hidden,
        init_K=init_K, init_g=init_g, init_k=init_k, init_lam=init_lam,
    ).to(device)

    if freeze_K:
        model.constitutive.log_K.requires_grad = False
        print(f'      K_mod FROZEN at {model.constitutive.K_mod:.4f} (will not be updated)')

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'      Trainable parameters: {n_params}')
    print(f'      Initial constitutive params: {model.param_summary()}')

    # ------------------------------------------------------------------
    # 5. Phase 1: Adam
    # ------------------------------------------------------------------
    print(f'\n[4/6] Phase 1: Adam  ({n_epochs_adam} epochs)...')
    optimizer_adam = optim.Adam(model.parameters(), lr=lr_adam)

    history: dict = {
        'adam_train': [], 'adam_val': [], 'adam_data': [],
        'lbfgs_loss': [],
        'param_log' : {'epoch': [], 'K_mod': [], 'gamma0': [], 'kappa0': [], 'Lambda0': []},
        'params'    : {},
        'train_conds': train_conds,
        'val_conds'  : val_conds,
    }
    t0 = time.time()

    for epoch in range(1, n_epochs_adam + 1):
        # Ramp equilibrium weight from 0 over first 20 % of Adam epochs
        w_eq = w_eq_max * min(1.0, epoch / (0.2 * n_epochs_adam))

        # --- train step ---
        model.train()
        optimizer_adam.zero_grad()
        sigma_pred_tr, loss_tr, info_tr = _forward_loss(
            model, X_tr, y_tr, w_data, w_eq, w_thermo)
        loss_tr.backward()
        optimizer_adam.step()

        # --- val evaluation (no gradient) ---
        model.eval()
        with torch.no_grad():
            _, loss_va, _ = _forward_loss(
                model, X_va, y_va, w_data, 0.0, w_thermo)

        history['adam_train'].append(info_tr['loss_total'])
        history['adam_val'].append(float(loss_va))
        history['adam_data'].append(info_tr['loss_data'])

        if epoch % log_every == 0 or epoch == 1:
            elapsed = time.time() - t0
            p = model.param_summary()
            # Record parameter trajectory
            history['param_log']['epoch'].append(epoch)
            history['param_log']['K_mod'].append(p['K_mod'])
            history['param_log']['gamma0'].append(p['gamma0'])
            history['param_log']['kappa0'].append(p['kappa0'])
            history['param_log']['Lambda0'].append(p['Lambda0'])
            print(f'  epoch {epoch:5d}  '
                  f'train={info_tr["loss_total"]:.4e}  '
                  f'val={float(loss_va):.4e}  '
                  f'K={p["K_mod"]:.3f}  g={p["gamma0"]:.3f}  '
                  f'k={p["kappa0"]:.3f}  L={p["Lambda0"]:.3f}  '
                  f'({elapsed:.1f}s)')

    # ------------------------------------------------------------------
    # 6. Phase 2: L-BFGS  (train set only)
    # ------------------------------------------------------------------
    print(f'\n[5/6] Phase 2: L-BFGS  ({n_epochs_lbfgs} steps)...')
    optimizer_lbfgs = optim.LBFGS(
        model.parameters(),
        lr=1.0,
        max_iter=20,
        tolerance_grad=1e-9,
        tolerance_change=1e-12,
        history_size=50,
        line_search_fn='strong_wolfe',
    )

    for step in range(1, n_epochs_lbfgs + 1):
        def closure():
            optimizer_lbfgs.zero_grad()
            sp, loss, _ = _forward_loss(model, X_tr, y_tr, w_data, 0.0, w_thermo)
            loss.backward()
            return loss

        model.train()
        loss_val = optimizer_lbfgs.step(closure)
        lv = loss_val.item() if hasattr(loss_val, 'item') else float(loss_val)
        history['lbfgs_loss'].append(lv)

        if step % 50 == 0 or step == 1:
            p = model.param_summary()
            print(f'  step  {step:4d}  loss={lv:.4e}'
                  f'  K={p["K_mod"]:.4f}  g={p["gamma0"]:.4f}'
                  f'  k={p["kappa0"]:.4f}  L={p["Lambda0"]:.4f}')

    history['params'] = model.param_summary()

    # Append final post-L-BFGS params to param_log so plots show the true final values
    p_final = model.param_summary()
    last_epoch = history['param_log']['epoch'][-1] if history['param_log']['epoch'] else n_epochs_adam
    history['param_log']['epoch'].append(last_epoch)  # same x as last Adam point (L-BFGS is a separate phase)
    for key in ('K_mod', 'gamma0', 'kappa0', 'Lambda0'):
        history['param_log'][key].append(p_final[key])

    # ------------------------------------------------------------------
    # 7. Save checkpoint
    # ------------------------------------------------------------------
    print('\n[6/6] Saving checkpoint...')
    if checkpoint_dir is not None:
        ckpt_dir = Path(checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / 'pinn_checkpoint.pt'
        torch.save({
            'model_state_dict': model.state_dict(),
            'normaliser'      : norm.to_dict(),
            'param_summary'   : model.param_summary(),
            'history'         : history,
            'feature_names'   : feat_names,
            'X_tr'            : X_tr.cpu().numpy(),
            'y_tr'            : y_tr.cpu().numpy(),
            'X_va'            : X_va.cpu().numpy(),
            'y_va'            : y_va.cpu().numpy(),
        }, ckpt_path)
        print(f'      Checkpoint saved: {ckpt_path}')

    print(f'\n=== Training complete ===')
    print(f'Final constitutive parameters:')
    for k, v in model.param_summary().items():
        print(f'  {k:10s} = {v:.6f}')

    return model, history


# ---------------------------------------------------------------------------
# Loss history plot (kept for backwards compat; evaluate_pinn has full suite)
# ---------------------------------------------------------------------------

def plot_history(history: dict, save_path: str | Path | None = None):
    """
    Quick loss-curve plot (train + val Adam, and L-BFGS). Log-scale y axis.
    For the full evaluation dashboard use evaluate_pinn.py instead.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    n_panels = sum([
        bool(history.get('adam_train')),
        bool(history.get('lbfgs_loss')),
    ])
    if n_panels == 0:
        return

    fig, axes = plt.subplots(1, max(n_panels, 1), figsize=(6 * n_panels, 4))
    if n_panels == 1:
        axes = [axes]

    ax_idx = 0
    if history.get('adam_train'):
        epochs = range(1, len(history['adam_train']) + 1)
        axes[ax_idx].semilogy(epochs, history['adam_train'], label='train', color='steelblue')
        if history.get('adam_val'):
            axes[ax_idx].semilogy(epochs, history['adam_val'], label='val',
                                  color='darkorange', linestyle='--')
        axes[ax_idx].set(xlabel='Adam epoch', ylabel='Loss', title='Phase 1: Adam')
        axes[ax_idx].legend()
        axes[ax_idx].grid(True, which='both', alpha=0.3)
        ax_idx += 1

    if history.get('lbfgs_loss'):
        axes[ax_idx].semilogy(history['lbfgs_loss'], color='seagreen')
        axes[ax_idx].set(xlabel='L-BFGS step', ylabel='Loss', title='Phase 2: L-BFGS')
        axes[ax_idx].grid(True, which='both', alpha=0.3)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    else:
        plt.show()
    plt.close(fig)

