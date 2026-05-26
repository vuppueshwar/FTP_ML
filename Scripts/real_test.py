"""
infer_real.py
─────────────────────────────────────────────────────
Run the trained FPP model on a REAL .mat input file.

Two modes:
  A) With depth (.npy)  → full evaluation (GT k, GT phase, error maps)
  B) Without depth      → prediction only (no GT comparison)

Usage A — with GT depth:
    python infer_real.py \
        --mat   path/to/X_0.mat \
        --depth path/to/depth_X_0.npy \
        --network UHRNet \
        --weights best_model_UHRNet.pth \
        --config config.yaml

Usage B — prediction only (no depth):
    python infer_real.py \
        --mat   path/to/X_0.mat \
        --network UHRNet \
        --weights best_model_UHRNet.pth \
        --config config.yaml
"""

import os
import math
import argparse

import h5py
import numpy as np
import torch
import yaml
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from types import SimpleNamespace
from scipy.ndimage import median_filter
from matplotlib.patches import Patch

from Networks import fpp_networks

PI = np.pi


# ─────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────
def load_config(config_path="config.yaml"):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    def dict_to_obj(d):
        for k, v in d.items():
            if isinstance(v, dict):
                d[k] = dict_to_obj(v)
        return SimpleNamespace(**d)

    return dict_to_obj(cfg)


# ─────────────────────────────────────────────────────
# STEP 1: LOAD & PREPROCESS  (mirrors KDataset exactly)
# ─────────────────────────────────────────────────────
def load_sample(mat_path, depth_path=None, crop_size=512):
    """
    Reproduces KDataset.__getitem__ preprocessing so the
    model sees exactly the same input it was trained on.

    Returns
    -------
    tensor   : (1, 3, H, W) float32  — ready for model
    raw      : dict of numpy arrays   — for visualization
    has_gt   : bool                   — True if depth was provided
    """

    # ── Load .mat ────────────────────────────────────
    with h5py.File(mat_path, "r") as f:
        data = f["input_tensor"][:]

    data = np.squeeze(data)

    # Move channels to front + fix orientation (same as dataset)
    if data.shape[0] != 2:
        data = np.transpose(data, (2, 0, 1))
    data = np.flip(data, axis=2)
    data = np.rot90(data, k=1, axes=(1, 2))
    x = data.astype(np.float32)                    # (2, H, W)

    # ── Load depth (optional) ────────────────────────
    if depth_path is not None and os.path.exists(depth_path):
        depth = np.load(depth_path).astype(np.float32)
        has_gt = True
    else:
        depth = None
        has_gt = False

    # ── Center crop ──────────────────────────────────
    _, H, W = x.shape
    start_y = max(0, (H - crop_size) // 2)
    start_x = max(0, (W - crop_size) // 2)

    x = x[:, start_y:start_y + crop_size,
              start_x:start_x + crop_size]

    if depth is not None:
        depth = depth[start_y:start_y + crop_size,
                      start_x:start_x + crop_size]

    # ── Channels ──────────────────────────────────────
    phi_wrapped = x[0]                             # ch0

    # ── Mask ──────────────────────────────────────────
    if has_gt:
        mask = (depth > 0).astype(np.float32)
    else:
        # Estimate mask from wrapped phase energy when no depth available
        energy = np.abs(phi_wrapped)
        thresh = np.percentile(energy[energy > 0], 5) if energy.max() > 0 else 0.01
        mask = (energy > thresh).astype(np.float32)
        print("  ⚠  No depth file → mask estimated from wrapped phase energy.")

    # ── GT k (only if depth available) ───────────────
    if has_gt:
        depth_inv  = depth.max() - depth
        depth_norm = depth_inv / (depth_inv.max() + 1e-8)
        phi_true   = depth_norm * (2 * PI * 5)

        k_gt = np.floor(
            (phi_true - phi_wrapped) / (2 * PI)
        ).astype(np.int64)
        k_gt[k_gt == -1] = 0
        k_gt = median_filter(k_gt.astype(np.float32), size=3).astype(np.int64)
        k_gt[depth == 0] = 0

        gt_phase = phi_wrapped + 2 * PI * k_gt.astype(np.float32)
    else:
        depth_inv  = None
        k_gt       = None
        gt_phase   = None

    # ── Build 3-channel tensor ────────────────────────
    mask_exp = np.expand_dims(mask, axis=0)              # (1, H, W)
    x_3ch    = np.concatenate([x, mask_exp], axis=0)    # (3, H, W)

    tensor = torch.from_numpy(x_3ch.copy()).unsqueeze(0).float()  # (1,3,H,W)

    raw = {
        "phi_wrapped": phi_wrapped,
        "grad"       : x[1],
        "mask"       : mask,
        "depth"      : depth,
        "depth_inv"  : depth_inv,
        "k_gt"       : k_gt,
        "gt_phase"   : gt_phase,
    }

    return tensor, raw, has_gt


# ─────────────────────────────────────────────────────
# STEP 2: AUTO-DETECT num_classes FROM WEIGHTS
# ─────────────────────────────────────────────────────
def load_weights(weights_path, device):
    sd = torch.load(weights_path, map_location=device)

    # Strip DataParallel prefix
    if list(sd.keys())[0].startswith("module."):
        sd = {k[7:]: v for k, v in sd.items()}

    # Peek at final conv to get num_classes
    num_classes = None
    for k, v in reversed(list(sd.items())):
        if "weight" in k and v.ndim == 4:
            num_classes = v.shape[0]
            print(f"  → num_classes={num_classes}  (from layer '{k}')")
            break

    if num_classes is None:
        num_classes = int(input("Cannot auto-detect num_classes. Enter manually: "))

    return sd, num_classes


# ─────────────────────────────────────────────────────
# STEP 3: INFERENCE
# ─────────────────────────────────────────────────────
def run_inference(model, tensor, device, num_classes):
    tensor = tensor.to(device)

    with torch.no_grad():
        out = model(tensor)

    logits  = out[0] if isinstance(out, (list, tuple)) else out
    reg_out = out[1] if isinstance(out, (list, tuple)) and len(out) > 1 else None

    # Hard prediction
    k_pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()

    # Soft (expected value) prediction
    probs   = torch.softmax(logits, dim=1)
    classes = torch.arange(num_classes, device=device, dtype=torch.float32)\
                   .view(1, num_classes, 1, 1)
    k_soft  = (probs * classes).sum(dim=1).squeeze(0).cpu().numpy()

    reg_np = reg_out.squeeze().cpu().numpy() if reg_out is not None else None

    return k_pred, k_soft, reg_np


# ─────────────────────────────────────────────────────
# STEP 4: METRICS
# ─────────────────────────────────────────────────────
def compute_metrics(k_pred, k_gt, pred_phase, gt_phase, mask):
    valid = mask > 0
    total = np.sum(valid)

    correct = np.sum((k_pred == k_gt) & valid)
    accuracy = 100 * correct / (total + 1e-8)

    intersection = np.sum((k_pred == k_gt) & valid)
    dice = 2 * intersection / (2 * total + 1e-8)

    diff = (pred_phase - gt_phase)
    rmse = np.sqrt(np.mean(diff[valid]**2) + 1e-8)

    return {"accuracy": accuracy, "dice": dice, "rmse": rmse}


# ─────────────────────────────────────────────────────
# STEP 5A: 2D VISUALIZATION — WITH GT
# ─────────────────────────────────────────────────────
def save_2d_with_gt(raw, k_pred, pred_phase, num_classes, metrics, save_path):
    mask     = raw["mask"]
    phi_w    = raw["phi_wrapped"].copy()
    grad     = raw["grad"].copy()
    k_gt     = raw["k_gt"].copy()
    gt_phase = raw["gt_phase"].copy()

    k_pred_m  = k_pred.copy();    k_pred_m[mask == 0]   = 0
    pred_ph_m = pred_phase.copy();pred_ph_m[mask == 0]  = 0
    gt_ph_m   = gt_phase.copy();  gt_ph_m[mask == 0]    = 0
    phi_w[mask == 0] = 0
    k_gt[mask == 0]  = 0

    k_err      = (k_pred_m != k_gt).astype(np.float32)
    phase_diff = np.abs(pred_ph_m - gt_ph_m)
    phase_diff[mask == 0] = 0

    fig, axes = plt.subplots(2, 4, figsize=(22, 11))
    fig.suptitle(
        f"FPP Inference  |  Acc={metrics['accuracy']:.1f}%  "
        f"Dice={metrics['dice']:.4f}  RMSE={metrics['rmse']:.4f} rad",
        fontsize=13
    )

    def _show(ax, img, title, cmap="jet", **kw):
        im = ax.imshow(img, cmap=cmap, **kw)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    _show(axes[0,0], phi_w,  "Wrapped Phase",  cmap="hsv", vmin=-PI, vmax=PI)
    _show(axes[0,1], grad,   "Gradient (ch1)", cmap="gray")

    for ax, img, title in [
        (axes[0,2], k_gt,    "GT k"),
        (axes[0,3], k_pred_m,"Pred k"),
    ]:
        im = ax.imshow(img, cmap="gist_ncar", interpolation="nearest",
                       vmin=0, vmax=num_classes-1)
        ax.set_title(title, fontsize=9); ax.axis("off")
        clrs = [im.cmap(im.norm(i)) for i in range(num_classes)]
        ax.legend(handles=[Patch(facecolor=clrs[i], label=f"k={i}")
                            for i in range(num_classes)],
                  bbox_to_anchor=(1.05,1), loc="upper left", fontsize=6)

    _show(axes[1,0], k_err,     "k Error Map",          cmap="hot")
    _show(axes[1,1], gt_ph_m,   "GT Unwrapped Phase",   cmap="jet")
    _show(axes[1,2], pred_ph_m, "Pred Unwrapped Phase", cmap="jet")
    _show(axes[1,3], phase_diff,"Phase Diff (abs)",     cmap="hot")

    plt.tight_layout()
    plt.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"Saved 2D viz : {save_path}")


# ─────────────────────────────────────────────────────
# STEP 5B: 2D VISUALIZATION — NO GT
# ─────────────────────────────────────────────────────
def save_2d_no_gt(raw, k_pred, k_soft, pred_phase, num_classes, save_path):
    mask      = raw["mask"]
    phi_w     = raw["phi_wrapped"].copy()
    grad      = raw["grad"].copy()

    k_pred_m  = k_pred.copy();    k_pred_m[mask == 0]  = 0
    k_soft_m  = k_soft.copy();    k_soft_m[mask == 0]  = 0
    pred_ph_m = pred_phase.copy();pred_ph_m[mask == 0] = 0
    phi_w[mask == 0] = 0

    fig, axes = plt.subplots(2, 4, figsize=(22, 11))
    fig.suptitle("FPP Inference — Prediction Only (No GT)", fontsize=13)

    def _show(ax, img, title, cmap="jet", **kw):
        im = ax.imshow(img, cmap=cmap, **kw)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    _show(axes[0,0], phi_w,   "Wrapped Phase",  cmap="hsv", vmin=-PI, vmax=PI)
    _show(axes[0,1], grad,    "Gradient (ch1)", cmap="gray")
    _show(axes[0,2], mask,    "Mask",           cmap="gray")

    ax = axes[0,3]
    im = ax.imshow(k_pred_m, cmap="gist_ncar", interpolation="nearest",
                   vmin=0, vmax=num_classes-1)
    ax.set_title("Pred k (hard)", fontsize=9); ax.axis("off")
    clrs = [im.cmap(im.norm(i)) for i in range(num_classes)]
    ax.legend(handles=[Patch(facecolor=clrs[i], label=f"k={i}")
                        for i in range(num_classes)],
              bbox_to_anchor=(1.05,1), loc="upper left", fontsize=6)

    _show(axes[1,0], k_soft_m,  "Pred k (soft/expected)",  cmap="gist_ncar",
          vmin=0, vmax=num_classes-1)
    _show(axes[1,1], pred_ph_m, "Pred Unwrapped Phase",    cmap="jet")

    valid = pred_ph_m[mask > 0]
    axes[1,2].hist(valid, bins=80, color="steelblue", edgecolor="k", linewidth=0.3)
    axes[1,2].set_title(f"Phase histogram  μ={valid.mean():.2f}  σ={valid.std():.2f}")

    axes[1,3].axis("off")
    axes[1,3].text(0.5, 0.5,
        f"num_classes  : {num_classes}\n"
        f"k range pred : {int(k_pred_m.min())} – {int(k_pred_m.max())}\n"
        f"Phase range  : {pred_ph_m[mask>0].min():.2f} – {pred_ph_m[mask>0].max():.2f} rad",
        ha="center", va="center", fontsize=11,
        transform=axes[1,3].transAxes)

    plt.tight_layout()
    plt.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"Saved 2D viz : {save_path}")


# ─────────────────────────────────────────────────────
# STEP 6: 3D INTERACTIVE HTML
# ─────────────────────────────────────────────────────
def save_3d_html(pred_phase, gt_phase, mask, save_path, title="3D Reconstruction"):
    def _prep(ph):
        s = ph.copy().astype(np.float32)
        s[mask == 0] = np.nan
        return s

    pred_surf = _prep(pred_phase)
    h, w = pred_surf.shape
    X, Y = np.meshgrid(np.arange(w), np.arange(h))

    has_gt = gt_phase is not None

    if has_gt:
        gt_surf = _prep(gt_phase)
        fig = make_subplots(
            rows=1, cols=2,
            specs=[[{"type": "surface"}, {"type": "surface"}]],
            subplot_titles=("Predicted Phase Surface", "GT Phase Surface")
        )
        zmin = float(np.nanmin([pred_surf, gt_surf]))
        zmax = float(np.nanmax([pred_surf, gt_surf]))
    else:
        fig = make_subplots(
            rows=1, cols=1,
            specs=[[{"type": "surface"}]],
            subplot_titles=("Predicted Phase Surface",)
        )
        zmin = float(np.nanmin(pred_surf))
        zmax = float(np.nanmax(pred_surf))

    camera = dict(eye=dict(x=1.8, y=1.8, z=1.2))

    fig.add_trace(
        go.Surface(z=pred_surf, x=X, y=Y,
                   surfacecolor=pred_surf, colorscale="Jet",
                   showscale=True,
                   colorbar=dict(title="Phase (rad)", x=0.46 if has_gt else 1.0)),
        row=1, col=1
    )

    scene_cfg = dict(
        camera=camera,
        aspectmode="manual",
        aspectratio=dict(x=1, y=1, z=0.5),
        xaxis_title="X (px)", yaxis_title="Y (px)",
        zaxis_title="Phase (rad)",
        zaxis=dict(range=[zmin, zmax])
    )

    if has_gt:
        fig.add_trace(
            go.Surface(z=gt_surf, x=X, y=Y,
                       surfacecolor=gt_surf, colorscale="Jet",
                       showscale=True,
                       colorbar=dict(title="Phase (rad)", x=1.0)),
            row=1, col=2
        )
        fig.update_layout(scene=scene_cfg, scene2=scene_cfg)
    else:
        fig.update_layout(scene=scene_cfg)

    fig.update_layout(title=title, height=750, width=1400 if has_gt else 900)
    fig.write_html(save_path)
    print(f"Saved 3D HTML: {save_path}")


# ─────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mat",     required=True,
                        help="Path to input .mat file  (e.g. X_0.mat)")
    parser.add_argument("--depth",   default=None,
                        help="Path to depth .npy file (optional — for GT comparison)")
    parser.add_argument("--network", required=True,
                        help="Network name  (e.g. UHRNet)")
    parser.add_argument("--weights", required=True,
                        help="Path to .pth weights file")
    parser.add_argument("--config",  default="config.yaml")
    parser.add_argument("--crop",    type=int, default=512,
                        help="Center crop size (default 512)")
    parser.add_argument("--out_dir", default="./results")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    cfg    = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"\nDevice  : {device}")
    print(f"Mat     : {args.mat}")
    print(f"Depth   : {args.depth or '(none — prediction only)'}")

    # ── Preprocess (same as KDataset) ───────────────────
    tensor, raw, has_gt = load_sample(args.mat, args.depth, crop_size=args.crop)
    print(f"Input   : {tuple(tensor.shape)}")

    # ── Load weights & auto-detect num_classes ───────────
    state_dict, num_classes = load_weights(args.weights, device)

    # ── Build model ─────────────────────────────────────
    kwargs = vars(cfg.N_kwargs) if cfg.N_kwargs else {}
    if "TransUNet" in args.network:
        kwargs["n_classes"] = num_classes
    else:
        kwargs["out_channels"] = num_classes

    model = fpp_networks[args.network](**kwargs).to(device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    print(f"Model   : {args.network}  |  num_classes={num_classes}")

    # ── Inference ───────────────────────────────────────
    k_pred, k_soft, reg_np = run_inference(model, tensor, device, num_classes)

    phi_wrapped = raw["phi_wrapped"]

    if reg_np is not None:
        pred_phase = reg_np
        print("Phase source: regression decoder output.")
    else:
        pred_phase = phi_wrapped + 2 * PI * k_pred.astype(np.float32)
        print("Phase source: hard-k recovery.")

    # ── Save outputs ────────────────────────────────────
    stem = os.path.splitext(os.path.basename(args.mat))[0]

    if has_gt:
        metrics = compute_metrics(
            k_pred, raw["k_gt"], pred_phase, raw["gt_phase"], raw["mask"]
        )
        print(f"\n📊 Results:")
        print(f"   Accuracy : {metrics['accuracy']:.2f}%")
        print(f"   Dice     : {metrics['dice']:.4f}")
        print(f"   RMSE     : {metrics['rmse']:.4f} rad")

        save_2d_with_gt(
            raw, k_pred, pred_phase, num_classes, metrics,
            save_path=os.path.join(args.out_dir, f"{stem}_result.png")
        )
    else:
        save_2d_no_gt(
            raw, k_pred, k_soft, pred_phase, num_classes,
            save_path=os.path.join(args.out_dir, f"{stem}_result.png")
        )

    save_3d_html(
        pred_phase, raw["gt_phase"], raw["mask"],
        save_path=os.path.join(args.out_dir, f"{stem}_3d.html"),
        title=f"{stem} — 3D Phase Reconstruction"
    )

    print(f"\n✅ Done. Results in: {args.out_dir}")


if __name__ == "__main__":
    main()