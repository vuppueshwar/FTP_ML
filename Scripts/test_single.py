# """
# test_single.py  –  Stand-alone single-sample tester for Phase Depth Regression
# ================================================================================
# Usage
# -----
#   python test_single.py \
#       --image   /path/to/ref_0.tif \
#       --depth   /path/to/depth_X_0.npy \
#       --weights /path/to/model_best.pth \
#       --config  /path/to/config.yaml \
#       [--output  ./result.html]       # optional; defaults to same dir as image

# What it does
# ------------
#   1. Loads and pre-processes the image and depth the same way as training.
#   2. Runs a forward pass through the loaded model.
#   3. Prints MAE and RMSE on this sample.
#   4. Saves an interactive HTML visualisation (fringe | GT depth | predicted depth).
# """

# 


# """
# test_single.py  –  Stand-alone single-sample tester for Phase Depth Regression
# ================================================================================
# Usage
# -----
#   python test_single.py \
#       --image   /path/to/ref_0.tif \
#       --depth   /path/to/depth_X_0.npy \
#       --weights /path/to/model_best.pth \
#       --config  /path/to/config.yaml \
#       [--output  ./result.html]       # optional; defaults to same dir as image

# What it does
# ------------
#   1. Loads and pre-processes the image and depth the same way as training.
#   2. Runs a forward pass through the loaded model.
#   3. Prints MAE and RMSE on this sample.
#   4. Saves an interactive HTML visualisation (fringe | GT depth | predicted depth).
# """

# import argparse
# import os
# import sys
# import cv2
# import numpy as np
# import torch
# import torchvision.transforms as T
# import matplotlib.pyplot as plt
# from omegaconf import OmegaConf
# from pathlib import Path

# sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
# from Networks import fpp_networks


# # ─────────────────────────────────────────────────────────────────────────────
# # Pre-processing
# # ─────────────────────────────────────────────────────────────────────────────
# def preprocess_image(img_path: str, h: int, w: int) -> torch.Tensor:
#     ext = Path(img_path).suffix.lower()
#     if ext == ".npy":
#         img = np.load(img_path).astype(np.float32)
#         if img.ndim == 3 and img.shape[0] == 1:
#             img = img[0]
#         elif img.ndim == 3 and img.shape[2] > 1:
#             img = img.mean(axis=2)
#         elif img.ndim == 3:
#             img = img[0]
#     else:
#         img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
#         if img is None:
#             raise FileNotFoundError(f"Cannot read image: {img_path}")
#         img = img.astype(np.float32)
#         if img.ndim == 3:
#             img = img.mean(axis=2)

#     img = img[None, :, :]
#     tf = T.Compose([
#         T.Lambda(lambda x: torch.from_numpy(x).float()),
#         T.Resize((h, w), antialias=True),
#     ])
#     return tf(img).unsqueeze(0)   # (1,1,H,W)


# def preprocess_depth(depth_path: str, h: int, w: int) -> torch.Tensor:
#     depth = np.load(depth_path).astype(np.float32)
#     if depth.ndim == 3:
#         depth = depth[0]
#     depth = depth[None, :, :]

#     tf = T.Compose([
#         T.Lambda(lambda x: torch.from_numpy(x).float()),
#         T.Lambda(lambda x: x.max() - x + x.min()),   # invert
#         T.Resize((h, w), antialias=True),
#     ])
#     d1 = tf(depth)
#     d2 = d1.max() - d1            # double inversion → d - d.min()
#     return d2.unsqueeze(0)        # (1,1,H,W)


# # ─────────────────────────────────────────────────────────────────────────────
# # Metrics
# # ─────────────────────────────────────────────────────────────────────────────
# def compute_metrics(pred: np.ndarray, gt: np.ndarray):
#     diff = pred.ravel() - gt.ravel()
#     mae  = float(np.abs(diff).mean())
#     rmse = float(np.sqrt((diff ** 2).mean()))
#     return mae, rmse


# # ─────────────────────────────────────────────────────────────────────────────
# # Visualisation helpers
# # ─────────────────────────────────────────────────────────────────────────────
# def _array_to_colormap_b64(arr: np.ndarray, cmap_name: str = "turbo") -> str:
#     import base64
#     lo, hi = arr.min(), arr.max()
#     norm = ((arr - lo) / max(hi - lo, 1e-6) * 255).astype(np.uint8)
#     cmap_codes = {"turbo": cv2.COLORMAP_TURBO, "jet": cv2.COLORMAP_JET, "hot": cv2.COLORMAP_HOT}
#     coloured = cv2.applyColorMap(norm, cmap_codes.get(cmap_name, cv2.COLORMAP_TURBO))
#     _, buf = cv2.imencode(".png", coloured)
#     return base64.b64encode(buf.tobytes()).decode()


# def _grey_to_b64(arr: np.ndarray) -> str:
#     import base64
#     lo, hi = arr.min(), arr.max()
#     norm = ((arr - lo) / max(hi - lo, 1e-6) * 255).astype(np.uint8)
#     _, buf = cv2.imencode(".png", norm)
#     return base64.b64encode(buf.tobytes()).decode()


# # ─────────────────────────────────────────────────────────────────────────────
# # HTML save
# # ─────────────────────────────────────────────────────────────────────────────
# def save_html_visualisation(fringe_np, gt_np, pred_np, mae, rmse, title, save_path):
#     fringe_b64 = _grey_to_b64(fringe_np)
#     gt_b64     = _array_to_colormap_b64(gt_np)
#     pred_b64   = _array_to_colormap_b64(pred_np)
#     err_np     = np.abs(pred_np - gt_np)
#     err_b64    = _array_to_colormap_b64(err_np, "hot")

#     html = f"""<!DOCTYPE html>
# <html>
# <head>
#   <meta charset="utf-8">
#   <title>{title}</title>
#   <style>
#     body     {{ font-family:Arial,sans-serif; background:#1a1a2e; color:#eee;
#                margin:0; padding:20px; }}
#     h1       {{ text-align:center; font-size:1.4rem; margin-bottom:6px; }}
#     .metrics {{ text-align:center; font-size:1.1rem; margin-bottom:20px; color:#a0cfff; }}
#     .grid    {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; }}
#     .card    {{ background:#16213e; border-radius:8px; padding:10px;
#                box-shadow:0 2px 8px #0008; }}
#     .card h3 {{ margin:0 0 8px; font-size:.9rem; color:#8ecfff; }}
#     .card img {{ width:100%; border-radius:4px; display:block; }}
#     .stats   {{ margin-top:8px; font-size:.75rem; color:#aaa; }}
#   </style>
# </head>
# <body>
#   <h1>{title}</h1>
#   <div class="metrics">MAE = {mae:.6f} &nbsp;|&nbsp; RMSE = {rmse:.6f}</div>
#   <div class="grid">
#     <div class="card">
#       <h3>Fringe Image (input)</h3>
#       <img src="data:image/png;base64,{fringe_b64}" alt="fringe">
#     </div>
#     <div class="card">
#       <h3>GT Depth</h3>
#       <img src="data:image/png;base64,{gt_b64}" alt="gt_depth">
#       <div class="stats">
#         min={gt_np.min():.4f} &nbsp; max={gt_np.max():.4f}<br>
#         mean={gt_np.mean():.4f} &nbsp; std={gt_np.std():.4f}
#       </div>
#     </div>
#     <div class="card">
#       <h3>Predicted Depth</h3>
#       <img src="data:image/png;base64,{pred_b64}" alt="pred_depth">
#       <div class="stats">
#         min={pred_np.min():.4f} &nbsp; max={pred_np.max():.4f}<br>
#         mean={pred_np.mean():.4f} &nbsp; std={pred_np.std():.4f}
#       </div>
#     </div>
#     <div class="card">
#       <h3>Absolute Error Map</h3>
#       <img src="data:image/png;base64,{err_b64}" alt="error_map">
#       <div class="stats">
#         MAE={mae:.4f} &nbsp; RMSE={rmse:.4f}<br>
#         max_err={err_np.max():.4f}
#       </div>
#     </div>
#   </div>
# </body>
# </html>"""

#     with open(save_path, "w") as f:
#         f.write(html)


# # ─────────────────────────────────────────────────────────────────────────────
# # PNG save
# # ─────────────────────────────────────────────────────────────────────────────
# def save_png_visualisation(fringe_np, gt_np, pred_np, mae, rmse, title, save_path):
#     err_np     = np.abs(pred_np - gt_np)
#     global_min = min(gt_np.min(), pred_np.min())
#     global_max = max(gt_np.max(), pred_np.max())

#     fig, axes = plt.subplots(1, 4, figsize=(20, 5))
#     fig.suptitle(f"{title}  |  MAE={mae:.4f}  RMSE={rmse:.4f}", fontsize=11)

#     axes[0].imshow(fringe_np, cmap="gray")
#     axes[0].set_title("Fringe Image (input)")
#     axes[0].axis("off")

#     im1 = axes[1].imshow(gt_np, cmap="jet", vmin=global_min, vmax=global_max)
#     axes[1].set_title(f"GT Depth\nmin={gt_np.min():.3f}  max={gt_np.max():.3f}")
#     axes[1].axis("off")
#     plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

#     im2 = axes[2].imshow(pred_np, cmap="jet", vmin=global_min, vmax=global_max)
#     axes[2].set_title(f"Predicted Depth\nmin={pred_np.min():.3f}  max={pred_np.max():.3f}")
#     axes[2].axis("off")
#     plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

#     im3 = axes[3].imshow(err_np, cmap="hot")
#     axes[3].set_title(f"Absolute Error Map\nMAE={mae:.4f}  max_err={err_np.max():.4f}")
#     axes[3].axis("off")
#     plt.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04)

#     plt.tight_layout()
#     plt.savefig(save_path, dpi=300, bbox_inches="tight")
#     plt.close()


# # ─────────────────────────────────────────────────────────────────────────────
# # Main
# # ─────────────────────────────────────────────────────────────────────────────
# def main():
#     parser = argparse.ArgumentParser(description="Single-sample inference + error + visualisation")
#     parser.add_argument("--image",   "-i", required=True,  help="Path to input fringe image (.npy/.tif/.png)")
#     parser.add_argument("--depth",   "-d", required=True,  help="Path to GT depth file (.npy)")
#     parser.add_argument("--weights", "-w", required=True,  help="Path to pretrained weights (.pth)")
#     parser.add_argument("--config",  "-c", required=True,  help="Path to YAML config")
#     parser.add_argument("--output",  "-o", default=None,   help="Output dir (default: same dir as image)")
#     args = parser.parse_args()

#     # ── config & device ───────────────────────────────────────────────────────
#     cfg    = OmegaConf.load(args.config)
#     h, w   = cfg.ds.height, cfg.ds.width
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     print(f"Device  : {device}")
#     print(f"Network : {cfg.network}  |  target size: {h}x{w}")

#     # ── build & load model ────────────────────────────────────────────────────
#     model = fpp_networks[cfg.network](**dict(cfg.get("N_kwargs", {})))
#     state_dict = torch.load(args.weights, map_location=device)
#     if any(k.startswith("module.") for k in state_dict):
#         state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
#     model.load_state_dict(state_dict, strict=False)
#     model.to(device).eval()
#     print(f"Weights : {args.weights}")

#     # ── pre-process ───────────────────────────────────────────────────────────
#     img_tensor   = preprocess_image(args.image, h, w).to(device)
#     depth_tensor = preprocess_depth(args.depth, h, w).to(device)
#     print(f"Image   : {args.image}  ->  {tuple(img_tensor.shape)}")
#     print(f"Depth   : {args.depth}  ->  {tuple(depth_tensor.shape)}")

#     # ── inference ─────────────────────────────────────────────────────────────
#     with torch.no_grad():
#         raw  = model(img_tensor)
#         pred = raw[0] if isinstance(raw, (list, tuple)) else raw

#     pred_np   = pred.squeeze().cpu().float().numpy()
#     gt_np     = depth_tensor.squeeze().cpu().float().numpy()
#     fringe_np = img_tensor.squeeze().cpu().float().numpy()

#     # ── metrics ───────────────────────────────────────────────────────────────
#     mae, rmse = compute_metrics(pred_np, gt_np)

#     print("\n" + "─" * 44)
#     print(f"  MAE  : {mae:.6f}")
#     print(f"  RMSE : {rmse:.6f}")
#     print("─" * 44)
#     print(f"\n  GT   ->  min={gt_np.min():.4f}  max={gt_np.max():.4f}  mean={gt_np.mean():.4f}  std={gt_np.std():.4f}")
#     print(f"  Pred ->  min={pred_np.min():.4f}  max={pred_np.max():.4f}  mean={pred_np.mean():.4f}  std={pred_np.std():.4f}")

#     # ── output paths  (<network>_<stem>.html / .png) ──────────────────────────
#     stem     = Path(args.image).stem
#     out_dir  = Path(args.output) if args.output else Path(args.image).parent
#     out_dir.mkdir(parents=True, exist_ok=True)

#     title     = f"{cfg.network} | {stem}"
#     file_stem = f"{cfg.network}_{stem}"

#     html_path = str(out_dir / f"{file_stem}.html")
#     png_path  = str(out_dir / f"{file_stem}.png")

#     # ── save ──────────────────────────────────────────────────────────────────
#     save_html_visualisation(fringe_np, gt_np, pred_np, mae, rmse, title, html_path)
#     save_png_visualisation( fringe_np, gt_np, pred_np, mae, rmse, title, png_path)

#     print(f"\n  HTML -> {html_path}")
#     print(f"  PNG  -> {png_path}")


# if __name__ == "__main__":
#     main()