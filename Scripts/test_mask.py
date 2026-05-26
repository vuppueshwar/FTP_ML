
# # """
# # test_single.py  -  Stand-alone single-sample tester for Phase Depth Regression
# # ================================================================================
# # Usage
# # -----
# #   python test_single.py \
# #       --image   /path/to/ref_0.tif \
# #       --depth   /path/to/depth_X_0.npy \
# #       --weights /path/to/model_best.pth \
# #       --config  /path/to/config.yaml \
# #       [--output  ./results/]   # optional directory; defaults to same dir as image

# # What it does
# # ------------
# #   1. Loads and pre-processes the image and depth the same way as training.
# #   2. Runs a forward pass through the loaded model.
# #   3. Prints MAE and RMSE on the full image AND on the object region only.
# #   4. Saves outputs named after the network from config:
# #        <network>_<stem>_result.html
# #        <network>_<stem>_result.png   (with colorbars on every colour panel)
# # """

# # import argparse
# # import base64
# # import os
# # import sys
# # from typing import Optional, Tuple
# # import cv2
# # import numpy as np
# # import torch
# # import torchvision.transforms as T
# # from omegaconf import OmegaConf
# # from pathlib import Path

# # # -- allow imports from the project root --------------------------------------
# # sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
# # from Networks import fpp_networks


# # # =============================================================================
# # # Pre-processing  (must exactly mirror training)
# # # =============================================================================
# # def preprocess_image(img_path: str, h: int, w: int) -> torch.Tensor:
# #     """Load a fringe image and return a (1, 1, H, W) float tensor."""
# #     img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
# #     if img is None:
# #         raise FileNotFoundError(f"Cannot read image: {img_path}")
# #     img = img.astype(np.float32)
# #     if img.ndim == 3:
# #         img = img.mean(axis=2)
# #     img = img[None, :, :]
# #     tf = T.Compose([
# #         T.Lambda(lambda x: torch.from_numpy(x).float()),
# #         T.Resize((h, w), antialias=True),
# #     ])
# #     return tf(img).unsqueeze(0)


# # def preprocess_depth(depth_path: str, h: int, w: int) -> torch.Tensor:
# #     """
# #     Load a .npy depth map and apply the same double-inversion used in
# #     PhaseDepthDataset.__getitem__:

# #         step-1 (depth_transform) : d1 = d.max() - d + d.min()
# #         step-2 (__getitem__)     : d2 = d1.max() - d1

# #     Net result: d2 = d - d.min()  (depth shifted so minimum = 0)
# #     """
# #     depth = np.load(depth_path).astype(np.float32)
# #     if depth.ndim == 3:
# #         depth = depth[0]
# #     depth = depth[None, :, :]
# #     tf = T.Compose([
# #         T.Lambda(lambda x: torch.from_numpy(x).float()),
# #         T.Lambda(lambda x: x.max() - x + x.min()),
# #         T.Resize((h, w), antialias=True),
# #     ])
# #     d1 = tf(depth)
# #     d2 = d1.max() - d1
# #     return d2.unsqueeze(0)


# # # =============================================================================
# # # Object mask  (derived from RAW depth before any transforms)
# # # =============================================================================
# # def create_object_mask(
# #     depth_path: str,
# #     target_h: int,
# #     target_w: int,
# # ) -> np.ndarray:
# #     """
# #     Build a boolean (H, W) object mask from the raw .npy depth file using
# #     Otsu binarisation on the original depth values, then keep only the
# #     largest connected component.

# #     Raw depth is used because after the double-inversion the background
# #     collapses to zero, making it indistinguishable from shallow object areas.
# #     """
# #     raw = np.load(depth_path).astype(np.float32)
# #     if raw.ndim == 3:
# #         raw = raw[0]

# #     lo, hi = raw.min(), raw.max()
# #     norm = ((raw - lo) / max(hi - lo, 1e-6) * 255).astype(np.uint8)

# #     _, mask_u8 = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

# #     # if Otsu picked the background (> 50% pixels are white) invert
# #     if mask_u8.mean() > 127:
# #         mask_u8 = 255 - mask_u8

# #     # keep only the largest connected component
# #     n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
# #         mask_u8, connectivity=8
# #     )
# #     if n_labels > 1:
# #         largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
# #         mask_u8 = np.where(labels == largest, np.uint8(255), np.uint8(0))

# #     mask_resized = cv2.resize(mask_u8, (target_w, target_h),
# #                               interpolation=cv2.INTER_NEAREST)
# #     return mask_resized > 0


# # # =============================================================================
# # # Metrics
# # # =============================================================================
# # def compute_metrics(
# #     pred: np.ndarray,
# #     gt: np.ndarray,
# #     mask: Optional[np.ndarray] = None,
# # ) -> Tuple[float, float]:
# #     """Return (MAE, RMSE). If mask provided, only those pixels are used."""
# #     if mask is not None:
# #         pred = pred[mask]
# #         gt   = gt[mask]
# #     diff = pred.ravel() - gt.ravel()
# #     mae  = float(np.abs(diff).mean())
# #     rmse = float(np.sqrt((diff ** 2).mean()))
# #     return mae, rmse


# # # =============================================================================
# # # Visualisation helpers  (shared by PNG and HTML)
# # # =============================================================================
# # def _normalise_uint8(arr: np.ndarray) -> np.ndarray:
# #     lo, hi = arr.min(), arr.max()
# #     return ((arr - lo) / max(hi - lo, 1e-6) * 255).astype(np.uint8)


# # def _array_to_colormap_b64(arr: np.ndarray, cmap_name: str = "turbo") -> str:
# #     cmap_codes = {
# #         "turbo": cv2.COLORMAP_TURBO,
# #         "jet":   cv2.COLORMAP_JET,
# #         "hot":   cv2.COLORMAP_HOT,
# #     }
# #     coloured = cv2.applyColorMap(
# #         _normalise_uint8(arr), cmap_codes.get(cmap_name, cv2.COLORMAP_TURBO)
# #     )
# #     _, buf = cv2.imencode(".png", coloured)
# #     return base64.b64encode(buf.tobytes()).decode()


# # def _grey_to_b64(arr: np.ndarray) -> str:
# #     _, buf = cv2.imencode(".png", _normalise_uint8(arr))
# #     return base64.b64encode(buf.tobytes()).decode()


# # def _mask_to_b64(mask: np.ndarray) -> str:
# #     _, buf = cv2.imencode(".png", mask.astype(np.uint8) * 255)
# #     return base64.b64encode(buf.tobytes()).decode()


# # # =============================================================================
# # # PNG-specific helpers
# # # =============================================================================
# # def _to_colormap_uint8(arr: np.ndarray, cmap: int = cv2.COLORMAP_TURBO) -> np.ndarray:
# #     return cv2.applyColorMap(_normalise_uint8(arr), cmap)


# # def _to_grey_bgr(arr: np.ndarray) -> np.ndarray:
# #     return cv2.cvtColor(_normalise_uint8(arr), cv2.COLOR_GRAY2BGR)


# # def _make_colorbar(
# #     height: int,
# #     cmap: int = cv2.COLORMAP_TURBO,
# #     val_min: float = 0.0,
# #     val_max: float = 1.0,
# #     bar_w: int = 30,        # was 14  → wider colour strip
# #     label_w: int = 72,      # was 38  → more room for text
# #     n_ticks: int = 6,
# #     font_scale: float = 0.55,  # was 0.30 → bigger labels
# # ) -> np.ndarray:
# #     total_w = bar_w + label_w
# #     canvas  = np.zeros((height, total_w, 3), dtype=np.uint8)

# #     gradient = np.linspace(255, 0, height, dtype=np.uint8).reshape(height, 1)
# #     strip    = cv2.applyColorMap(gradient, cmap)
# #     strip    = cv2.resize(strip, (bar_w, height))
# #     canvas[:, :bar_w] = strip

# #     for i in range(n_ticks):
# #         t   = i / (n_ticks - 1)
# #         val = val_max - t * (val_max - val_min)
# #         y   = int(t * (height - 1))
# #         cv2.line(canvas, (bar_w, y), (bar_w + 5, y), (200, 200, 200), 1)
# #         cv2.putText(canvas, f"{val:.3f}", (bar_w + 7, min(y + 5, height - 2)),
# #                     cv2.FONT_HERSHEY_SIMPLEX, font_scale,
# #                     (230, 230, 230), 1, cv2.LINE_AA)

# #     return canvas

# # def _add_colorbar(
# #     panel: np.ndarray,
# #     cmap: int,
# #     val_min: float,
# #     val_max: float,
# # ) -> np.ndarray:
# #     """Attach a vertical colorbar to the right edge of a BGR panel."""
# #     cb = _make_colorbar(panel.shape[0], cmap=cmap, val_min=val_min, val_max=val_max)
# #     return np.hstack([panel, cb])


# # def _add_label_block(
# #     img: np.ndarray,
# #     lines: list,
# #     font_scale: float = 0.42,
# #     thickness: int = 1,
# #     pad: int = 5,
# # ) -> np.ndarray:
# #     """Overlay a semi-transparent caption block at the bottom of a BGR image."""
# #     out  = img.copy()
# #     h, w = out.shape[:2]
# #     lh   = int(cv2.getTextSize("A", cv2.FONT_HERSHEY_SIMPLEX,
# #                                 font_scale, thickness)[0][1] * 1.9)
# #     box_h = lh * len(lines) + pad * 2

# #     overlay = out.copy()
# #     cv2.rectangle(overlay, (0, h - box_h), (w, h), (15, 15, 15), -1)
# #     cv2.addWeighted(overlay, 0.72, out, 0.28, 0, out)

# #     for i, text in enumerate(lines):
# #         y = h - box_h + pad + (i + 1) * lh - 3
# #         cv2.putText(out, text, (pad + 1, y + 1),
# #                     cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness + 1)
# #         cv2.putText(out, text, (pad, y),
# #                     cv2.FONT_HERSHEY_SIMPLEX, font_scale, (220, 220, 220), thickness)
# #     return out


# # # =============================================================================
# # # PNG summary
# # # =============================================================================
# # def save_png_summary(
# #     fringe_np: np.ndarray,
# #     gt_np: np.ndarray,
# #     pred_np: np.ndarray,
# #     mae_full: float,
# #     rmse_full: float,
# #     mae_obj: float,
# #     rmse_obj: float,
# #     save_path: str,
# #     network_name: str = "",
# #     obj_mask: Optional[np.ndarray] = None,
# #     panel_w: int = 300,
# #     panel_h: int = 260,
# # ) -> None:
# #     """
# #     Side-by-side PNG:
# #       fringe | GT depth (+cbar) | pred depth (+cbar) | error (+cbar) | mask
# #     Title bar shows network name, full-image and object-only MAE/RMSE.
# #     """
# #     def _rsz(bgr):
# #         return cv2.resize(bgr, (panel_w, panel_h), interpolation=cv2.INTER_LINEAR)

# #     err_np = np.abs(pred_np - gt_np)
# #     err_display = err_np.copy()
# #     if obj_mask is not None:
# #         err_display[~obj_mask] = 0.0
# #     err_region = err_np[obj_mask] if obj_mask is not None else err_np
# #     err_max    = float(err_region.max())

# #     CB_W = 30 + 72   # colorbar total width  (bar + labels)

# #     # -- fringe (greyscale, pad right to match colorbar panels) --------------
# #     p_fringe = _rsz(_to_grey_bgr(fringe_np))
# #     p_fringe = _add_label_block(p_fringe, ["Fringe (input)"])
# #     p_fringe = np.hstack([p_fringe, np.zeros((panel_h, CB_W, 3), np.uint8)])

# #     # -- GT depth + colorbar --------------------------------------------------
# #     p_gt = _rsz(_to_colormap_uint8(gt_np, cv2.COLORMAP_TURBO))
# #     p_gt = _add_label_block(p_gt, [
# #         "GT Depth",
# #         f"min={gt_np.min():.3f}  max={gt_np.max():.3f}",
# #     ])
# #     p_gt = _add_colorbar(p_gt, cv2.COLORMAP_TURBO, gt_np.min(), gt_np.max())

# #     # -- predicted depth + colorbar -------------------------------------------
# #     p_pred = _rsz(_to_colormap_uint8(pred_np, cv2.COLORMAP_TURBO))
# #     p_pred = _add_label_block(p_pred, [
# #         "Predicted Depth",
# #         f"min={pred_np.min():.3f}  max={pred_np.max():.3f}",
# #     ])
# #     p_pred = _add_colorbar(p_pred, cv2.COLORMAP_TURBO, pred_np.min(), pred_np.max())

# #     # -- error map + colorbar -------------------------------------------------
# #     p_err = _rsz(_to_colormap_uint8(err_display, cv2.COLORMAP_HOT))
# #     p_err = _add_label_block(p_err, [
# #         "Abs Error (obj)" if obj_mask is not None else "Abs Error",
# #         f"MAE={mae_obj:.4f}  RMSE={rmse_obj:.4f}",
# #         f"max={err_max:.4f}",
# #     ])
# #     p_err = _add_colorbar(p_err, cv2.COLORMAP_HOT, 0.0, err_max)

# #     panels = [p_fringe, p_gt, p_pred, p_err]

# #     # -- object mask (no colorbar) --------------------------------------------
# #     if obj_mask is not None:
# #         n_obj = int(obj_mask.sum())
# #         pct   = 100.0 * n_obj / obj_mask.size
# #         p_mask = _rsz(cv2.cvtColor(obj_mask.astype(np.uint8) * 255,
# #                                     cv2.COLOR_GRAY2BGR))
# #         p_mask = _add_label_block(p_mask, [
# #             "Object Mask",
# #             f"{n_obj:,} px  ({pct:.1f}%)",
# #         ])
# #         p_mask = np.hstack([p_mask, np.zeros((panel_h, CB_W, 3), np.uint8)])
# #         panels.append(p_mask)

# #     # -- title bar ------------------------------------------------------------
# #     panel_total_w = panel_w + CB_W
# #     total_w       = panel_total_w * len(panels)
# #     title_h       = 52
# #     title_bar     = np.full((title_h, total_w, 3), 22, dtype=np.uint8)

# #     cv2.putText(title_bar,
# #                 f"{network_name}   |   Full image  MAE={mae_full:.4f}  RMSE={rmse_full:.4f}",
# #                 (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (160, 210, 255), 1, cv2.LINE_AA)
# #     cv2.putText(title_bar,
# #                 f"{'':>{len(network_name)}}         Obj only   MAE={mae_obj:.4f}  RMSE={rmse_obj:.4f}",
# #                 (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 200, 100), 1, cv2.LINE_AA)

# #     canvas = np.vstack([title_bar, np.hstack(panels)])
# #     cv2.imwrite(save_path, canvas)
# #     print(f"PNG  saved -> {save_path}")


# # # =============================================================================
# # # HTML report
# # # =============================================================================
# # def save_html_visualisation(
# #     fringe_np: np.ndarray,
# #     gt_np: np.ndarray,
# #     pred_np: np.ndarray,
# #     mae_full: float,
# #     rmse_full: float,
# #     mae_obj: float,
# #     rmse_obj: float,
# #     title: str,
# #     save_path: str,
# #     obj_mask: Optional[np.ndarray] = None,
# # ) -> None:

# #     fringe_b64 = _grey_to_b64(fringe_np)
# #     gt_b64     = _array_to_colormap_b64(gt_np)
# #     pred_b64   = _array_to_colormap_b64(pred_np)

# #     err_np = np.abs(pred_np - gt_np)
# #     if obj_mask is not None:
# #         err_obj_np = err_np.copy()
# #         err_obj_np[~obj_mask] = 0.0
# #         err_b64 = _array_to_colormap_b64(err_obj_np, "hot")
# #     else:
# #         err_b64 = _array_to_colormap_b64(err_np, "hot")

# #     mask_card = ""
# #     if obj_mask is not None:
# #         n_obj, n_total = int(obj_mask.sum()), obj_mask.size
# #         pct = 100.0 * n_obj / n_total
# #         mask_card = f"""
# #     <div class="card">
# #       <h3>Object Mask</h3>
# #       <img src="data:image/png;base64,{_mask_to_b64(obj_mask)}" alt="mask">
# #       <div class="stats">Object pixels: {n_obj:,} / {n_total:,} ({pct:.1f}%)</div>
# #     </div>"""

# #     cols = 5 if obj_mask is not None else 4
# #     max_err = err_np[obj_mask].max() if obj_mask is not None else err_np.max()

# #     html = f"""<!DOCTYPE html>
# # <html>
# # <head>
# #   <meta charset="utf-8"><title>{title}</title>
# #   <style>
# #     body  {{ font-family:Arial,sans-serif; background:#1a1a2e; color:#eee; margin:0; padding:20px; }}
# #     h1    {{ text-align:center; font-size:1.4rem; margin-bottom:6px; }}
# #     .met  {{ text-align:center; font-size:1rem; margin-bottom:20px; color:#a0cfff; line-height:1.9; }}
# #     .met .lbl {{ color:#8ecfff; font-weight:bold; }}
# #     .met .obj {{ color:#ffcc66; }}
# #     .grid {{ display:grid; grid-template-columns:repeat({cols},1fr); gap:12px; }}
# #     .card {{ background:#16213e; border-radius:8px; padding:10px; box-shadow:0 2px 8px #0008; }}
# #     .card h3  {{ margin:0 0 8px; font-size:.9rem; color:#8ecfff; }}
# #     .card img {{ width:100%; border-radius:4px; display:block; }}
# #     .stats    {{ margin-top:8px; font-size:.75rem; color:#aaa; }}
# #   </style>
# # </head>
# # <body>
# #   <h1>{title}</h1>
# #   <div class="met">
# #     <span class="lbl">Full image</span> &mdash;
# #     MAE = {mae_full:.6f} &nbsp;|&nbsp; RMSE = {rmse_full:.6f}<br>
# #     <span class="lbl obj">Object only</span> &mdash;
# #     <span class="obj">MAE = {mae_obj:.6f} &nbsp;|&nbsp; RMSE = {rmse_obj:.6f}</span>
# #   </div>
# #   <div class="grid">
# #     <div class="card"><h3>Fringe Image (input)</h3>
# #       <img src="data:image/png;base64,{fringe_b64}" alt="fringe"></div>
# #     <div class="card"><h3>GT Depth</h3>
# #       <img src="data:image/png;base64,{gt_b64}" alt="gt">
# #       <div class="stats">min={gt_np.min():.4f} &nbsp; max={gt_np.max():.4f}<br>
# #         mean={gt_np.mean():.4f} &nbsp; std={gt_np.std():.4f}</div></div>
# #     <div class="card"><h3>Predicted Depth</h3>
# #       <img src="data:image/png;base64,{pred_b64}" alt="pred">
# #       <div class="stats">min={pred_np.min():.4f} &nbsp; max={pred_np.max():.4f}<br>
# #         mean={pred_np.mean():.4f} &nbsp; std={pred_np.std():.4f}</div></div>
# #     <div class="card"><h3>Absolute Error Map (object region)</h3>
# #       <img src="data:image/png;base64,{err_b64}" alt="err">
# #       <div class="stats">MAE={mae_obj:.4f} &nbsp; RMSE={rmse_obj:.4f}<br>
# #         max_err={max_err:.4f}</div></div>
# #     {mask_card}
# #   </div>
# # </body></html>"""

# #     with open(save_path, "w") as f:
# #         f.write(html)
# #     print(f"HTML saved -> {save_path}")


# # # =============================================================================
# # # Main
# # # =============================================================================
# # def main():
# #     parser = argparse.ArgumentParser(
# #         description="Single-sample inference + object-only error + visualisation"
# #     )
# #     parser.add_argument("--image",   "-i", required=True,
# #                         help="Path to input fringe image")
# #     parser.add_argument("--depth",   "-d", required=True,
# #                         help="Path to GT depth file (.npy)")
# #     parser.add_argument("--weights", "-w", required=True,
# #                         help="Path to pretrained weights (.pth)")
# #     parser.add_argument("--config",  "-c", required=True,
# #                         help="Path to YAML config (network name + image size)")
# #     parser.add_argument("--output",  "-o", default=None,
# #                         help="Output directory (default: same dir as --image)")
# #     args = parser.parse_args()

# #     # -- config ---------------------------------------------------------------
# #     cfg          = OmegaConf.load(args.config)
# #     h, w         = cfg.ds.height, cfg.ds.width
# #     network_name = cfg.network
# #     device       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# #     print(f"Device      : {device}")
# #     print(f"Network     : {network_name}  |  target size: {h}x{w}")
# #     print(f"Mask method : Otsu on raw depth (largest component, auto-invert)")

# #     # -- output paths ---------------------------------------------------------
# #     out_dir  = args.output if args.output else str(Path(args.image).parent)
# #     os.makedirs(out_dir, exist_ok=True)
# #     stem     = Path(args.image).stem
# #     html_path = os.path.join(out_dir, f"{network_name}_{stem}_result.html")
# #     png_path  = os.path.join(out_dir, f"{network_name}_{stem}_result.png")

# #     # -- model ----------------------------------------------------------------
# #     model = fpp_networks[network_name](**dict(cfg.get("N_kwargs", {})))
# #     state_dict = torch.load(args.weights, map_location=device)
# #     if any(k.startswith("module.") for k in state_dict):
# #         state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
# #     model.load_state_dict(state_dict, strict=False)
# #     model.to(device).eval()
# #     print(f"Weights     : {args.weights}")

# #     # -- pre-process ----------------------------------------------------------
# #     img_tensor   = preprocess_image(args.image, h, w).to(device)
# #     depth_tensor = preprocess_depth(args.depth, h, w).to(device)
# #     print(f"Image       : {args.image}  ->  {tuple(img_tensor.shape)}")
# #     print(f"Depth       : {args.depth}  ->  {tuple(depth_tensor.shape)}")

# #     # -- inference ------------------------------------------------------------
# #     with torch.no_grad():
# #         raw  = model(img_tensor)
# #         pred = raw[0] if isinstance(raw, (list, tuple)) else raw

# #     pred_np   = pred.squeeze().cpu().float().numpy()
# #     gt_np     = depth_tensor.squeeze().cpu().float().numpy()
# #     fringe_np = img_tensor.squeeze().cpu().float().numpy()

# #     # -- scale pred to GT range -----------------------------------------------
# #     pred_np = (pred_np - pred_np.min()) / max(pred_np.max() - pred_np.min(), 1e-6)
# #     pred_np = pred_np * (gt_np.max() - gt_np.min()) + gt_np.min()

# #     # -- object mask ----------------------------------------------------------
# #     obj_mask = create_object_mask(args.depth, h, w)
# #     n_obj    = int(obj_mask.sum())
# #     n_total  = obj_mask.size

# #     # -- metrics --------------------------------------------------------------
# #     mae_full, rmse_full = compute_metrics(pred_np, gt_np)
# #     mae_obj,  rmse_obj  = compute_metrics(pred_np, gt_np, mask=obj_mask)

# #     print("\n" + "-" * 58)
# #     print(f"  [Full image]   MAE = {mae_full:.6f}   RMSE = {rmse_full:.6f}")
# #     print(f"  [Object only]  MAE = {mae_obj:.6f}   RMSE = {rmse_obj:.6f}")
# #     print(f"  Object pixels  : {n_obj:,} / {n_total:,}  ({100*n_obj/n_total:.1f}%)")
# #     print("-" * 58)
# #     print("\nDepth stats (object region only):")
# #     print(f"  GT   ->  min={gt_np[obj_mask].min():.4f}  max={gt_np[obj_mask].max():.4f}"
# #           f"  mean={gt_np[obj_mask].mean():.4f}  std={gt_np[obj_mask].std():.4f}")
# #     print(f"  Pred ->  min={pred_np[obj_mask].min():.4f}  max={pred_np[obj_mask].max():.4f}"
# #           f"  mean={pred_np[obj_mask].mean():.4f}  std={pred_np[obj_mask].std():.4f}")

# #     # -- save -----------------------------------------------------------------
# #     title = f"{network_name} | {stem}"
# #     save_html_visualisation(
# #         fringe_np, gt_np, pred_np,
# #         mae_full, rmse_full, mae_obj, rmse_obj,
# #         title, html_path, obj_mask=obj_mask,
# #     )
# #     save_png_summary(
# #         fringe_np, gt_np, pred_np,
# #         mae_full, rmse_full, mae_obj, rmse_obj,
# #         png_path, network_name=network_name, obj_mask=obj_mask,
# #     )


# # if __name__ == "__main__":
# #     main()

# # """
# # test_single.py  -  Stand-alone single-sample tester for Phase Depth Regression
# # ================================================================================
# # Usage
# # -----
# #   python test_single.py \
# #       --image   /path/to/ref_0.tif \
# #       --depth   /path/to/depth_X_0.npy \
# #       --weights /path/to/model_best.pth \
# #       --config  /path/to/config.yaml \
# #       [--output  ./results/]   # optional directory; defaults to same dir as image

# # What it does
# # ------------
# #   1. Loads and pre-processes the image and depth the same way as training.
# #   2. Runs a forward pass through the loaded model.
# #   3. Prints MAE and RMSE on the full image AND on the object region only.
# #   4. Saves outputs named after the network from config:
# #        <network>_<stem>_result.html
# #        <network>_<stem>_result.png   (large panels + large colorbars)
# # """

# # import argparse
# # import base64
# # import os
# # import sys
# # from typing import Optional, Tuple
# # import cv2
# # import numpy as np
# # import torch
# # import torchvision.transforms as T
# # from omegaconf import OmegaConf
# # from pathlib import Path

# # # -- allow imports from the project root --------------------------------------
# # sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
# # from Networks import fpp_networks


# # # =============================================================================
# # # Pre-processing  (must exactly mirror training)
# # # =============================================================================
# # def preprocess_image(img_path: str, h: int, w: int) -> torch.Tensor:
# #     """Load a fringe image and return a (1, 1, H, W) float tensor."""
# #     img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
# #     if img is None:
# #         raise FileNotFoundError(f"Cannot read image: {img_path}")
# #     img = img.astype(np.float32)
# #     if img.ndim == 3:
# #         img = img.mean(axis=2)
# #     img = img[None, :, :]
# #     tf = T.Compose([
# #         T.Lambda(lambda x: torch.from_numpy(x).float()),
# #         T.Resize((h, w), antialias=True),
# #     ])
# #     return tf(img).unsqueeze(0)


# # def preprocess_depth(depth_path: str, h: int, w: int) -> torch.Tensor:
# #     """
# #     Load a .npy depth map and apply the same double-inversion used in
# #     PhaseDepthDataset.__getitem__:

# #         step-1 (depth_transform) : d1 = d.max() - d + d.min()
# #         step-2 (__getitem__)     : d2 = d1.max() - d1

# #     Net result: d2 = d - d.min()  (depth shifted so minimum = 0)
# #     """
# #     depth = np.load(depth_path).astype(np.float32)
# #     if depth.ndim == 3:
# #         depth = depth[0]
# #     depth = depth[None, :, :]
# #     tf = T.Compose([
# #         T.Lambda(lambda x: torch.from_numpy(x).float()),
# #         T.Lambda(lambda x: x.max() - x + x.min()),
# #         T.Resize((h, w), antialias=True),
# #     ])
# #     d1 = tf(depth)
# #     d2 = d1.max() - d1
# #     return d2.unsqueeze(0)


# # # =============================================================================
# # # Object mask  (derived from RAW depth before any transforms)
# # # =============================================================================
# # def create_object_mask(
# #     depth_path: str,
# #     target_h: int,
# #     target_w: int,
# # ) -> np.ndarray:
# #     """
# #     Build a boolean (H, W) object mask from the raw .npy depth file using
# #     Otsu binarisation on the original depth values, then keep only the
# #     largest connected component.
# #     """
# #     raw = np.load(depth_path).astype(np.float32)
# #     if raw.ndim == 3:
# #         raw = raw[0]

# #     lo, hi = raw.min(), raw.max()
# #     norm = ((raw - lo) / max(hi - lo, 1e-6) * 255).astype(np.uint8)

# #     _, mask_u8 = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

# #     # if Otsu picked the background (> 50% pixels are white) invert
# #     if mask_u8.mean() > 127:
# #         mask_u8 = 255 - mask_u8

# #     # keep only the largest connected component
# #     n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
# #         mask_u8, connectivity=8
# #     )
# #     if n_labels > 1:
# #         largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
# #         mask_u8 = np.where(labels == largest, np.uint8(255), np.uint8(0))

# #     mask_resized = cv2.resize(mask_u8, (target_w, target_h),
# #                               interpolation=cv2.INTER_NEAREST)
# #     return mask_resized > 0


# # # =============================================================================
# # # Metrics
# # # =============================================================================
# # def compute_metrics(
# #     pred: np.ndarray,
# #     gt: np.ndarray,
# #     mask: Optional[np.ndarray] = None,
# # ) -> Tuple[float, float]:
# #     """Return (MAE, RMSE). If mask provided, only those pixels are used."""
# #     if mask is not None:
# #         pred = pred[mask]
# #         gt   = gt[mask]
# #     diff = pred.ravel() - gt.ravel()
# #     mae  = float(np.abs(diff).mean())
# #     rmse = float(np.sqrt((diff ** 2).mean()))
# #     return mae, rmse


# # # =============================================================================
# # # Visualisation helpers  (shared by PNG and HTML)
# # # =============================================================================
# # def _normalise_uint8(arr: np.ndarray) -> np.ndarray:
# #     lo, hi = arr.min(), arr.max()
# #     return ((arr - lo) / max(hi - lo, 1e-6) * 255).astype(np.uint8)


# # def _array_to_colormap_b64(arr: np.ndarray, cmap_name: str = "turbo") -> str:
# #     cmap_codes = {
# #         "turbo": cv2.COLORMAP_TURBO,
# #         "jet":   cv2.COLORMAP_JET,
# #         "hot":   cv2.COLORMAP_HOT,
# #     }
# #     coloured = cv2.applyColorMap(
# #         _normalise_uint8(arr), cmap_codes.get(cmap_name, cv2.COLORMAP_TURBO)
# #     )
# #     _, buf = cv2.imencode(".png", coloured)
# #     return base64.b64encode(buf.tobytes()).decode()


# # def _grey_to_b64(arr: np.ndarray) -> str:
# #     _, buf = cv2.imencode(".png", _normalise_uint8(arr))
# #     return base64.b64encode(buf.tobytes()).decode()


# # def _mask_to_b64(mask: np.ndarray) -> str:
# #     _, buf = cv2.imencode(".png", mask.astype(np.uint8) * 255)
# #     return base64.b64encode(buf.tobytes()).decode()


# # # =============================================================================
# # # PNG-specific helpers
# # # =============================================================================
# # def _to_colormap_uint8(arr: np.ndarray, cmap: int = cv2.COLORMAP_TURBO) -> np.ndarray:
# #     return cv2.applyColorMap(_normalise_uint8(arr), cmap)


# # def _to_grey_bgr(arr: np.ndarray) -> np.ndarray:
# #     return cv2.cvtColor(_normalise_uint8(arr), cv2.COLOR_GRAY2BGR)


# # def _make_colorbar(
# #     height: int,
# #     cmap: int    = cv2.COLORMAP_TURBO,
# #     val_min: float = 0.0,
# #     val_max: float = 1.0,
# #     bar_w: int   = 120,      # wide colour strip
# #     label_w: int = 220,     # generous label area
# #     n_ticks: int = 8,
# #     font_scale: float = 1.6,
# #     thickness: int    = 2,
# # ) -> np.ndarray:
# #     """
# #     Vertical colorbar (height x (bar_w + label_w)) with large tick labels.
# #     Top = val_max, bottom = val_min.
# #     """
# #     total_w = bar_w + label_w
# #     canvas  = np.zeros((height, total_w, 3), dtype=np.uint8)

# #     # colour gradient strip
# #     gradient = np.linspace(255, 0, height, dtype=np.uint8).reshape(height, 1)
# #     strip    = cv2.applyColorMap(gradient, cmap)
# #     strip    = cv2.resize(strip, (bar_w, height))
# #     canvas[:, :bar_w] = strip

# #     # thin white border around strip
# #     cv2.rectangle(canvas, (0, 0), (bar_w - 1, height - 1), (180, 180, 180), 1)

# #     # tick marks and labels
# #     for i in range(n_ticks):
# #         t   = i / (n_ticks - 1)
# #         val = val_max - t * (val_max - val_min)
# #         y   = int(t * (height - 1))
# #         cv2.line(canvas, (bar_w, y), (bar_w + 16, y), (220, 220, 220), 2)
# #         label_y = min(y + 12, height - 4)
# #         # dark shadow for contrast
# #         cv2.putText(canvas, f"{val:.3f}", (bar_w + 22, label_y),
# #                     cv2.FONT_HERSHEY_SIMPLEX, font_scale,
# #                     (0, 0, 0), thickness + 4, cv2.LINE_AA)
# #         # bright text
# #         cv2.putText(canvas, f"{val:.3f}", (bar_w + 22, label_y),
# #                     cv2.FONT_HERSHEY_SIMPLEX, font_scale,
# #                     (240, 240, 240), thickness, cv2.LINE_AA)

# #     return canvas


# # def _add_colorbar(
# #     panel: np.ndarray,
# #     cmap: int,
# #     val_min: float,
# #     val_max: float,
# #     bar_w: int   = 80,
# #     label_w: int = 160,
# # ) -> np.ndarray:
# #     """Attach a vertical colorbar to the right edge of a BGR panel."""
# #     cb = _make_colorbar(panel.shape[0], cmap=cmap,
# #                         val_min=val_min, val_max=val_max,
# #                         bar_w=bar_w, label_w=label_w)
# #     return np.hstack([panel, cb])


# # def _add_label_block(
# #     img: np.ndarray,
# #     lines: list,
# #     font_scale: float = 1.4,
# #     thickness: int    = 2,
# #     pad: int          = 14,
# # ) -> np.ndarray:
# #     """Overlay a semi-transparent caption block at the bottom of a BGR image."""
# #     out  = img.copy()
# #     h, w = out.shape[:2]
# #     lh   = int(cv2.getTextSize("A", cv2.FONT_HERSHEY_SIMPLEX,
# #                                 font_scale, thickness)[0][1] * 2.5)
# #     box_h = lh * len(lines) + pad * 2

# #     overlay = out.copy()
# #     cv2.rectangle(overlay, (0, h - box_h), (w, h), (10, 10, 10), -1)
# #     cv2.addWeighted(overlay, 0.78, out, 0.22, 0, out)

# #     for i, text in enumerate(lines):
# #         y = h - box_h + pad + (i + 1) * lh - 4
# #         # shadow
# #         cv2.putText(out, text, (pad + 2, y + 2),
# #                     cv2.FONT_HERSHEY_SIMPLEX, font_scale,
# #                     (0, 0, 0), thickness + 4, cv2.LINE_AA)
# #         # bright label
# #         cv2.putText(out, text, (pad, y),
# #                     cv2.FONT_HERSHEY_SIMPLEX, font_scale,
# #                     (230, 230, 230), thickness, cv2.LINE_AA)
# #     return out


# # # =============================================================================
# # # PNG summary  — very large panels + big colorbars
# # # =============================================================================
# # def save_png_summary(
# #     fringe_np: np.ndarray,
# #     gt_np: np.ndarray,
# #     pred_np: np.ndarray,
# #     mae_full: float,
# #     rmse_full: float,
# #     mae_obj: float,
# #     rmse_obj: float,
# #     save_path: str,
# #     network_name: str = "",
# #     obj_mask: Optional[np.ndarray] = None,
# #     panel_w: int = 1200,   # large panel width
# #     panel_h: int = 900,    # large panel height
# # ) -> None:
# #     """
# #     Side-by-side PNG:
# #       fringe | GT depth (+cbar) | pred depth (+cbar) | error (+cbar) | mask
# #     Title bar shows network name, full-image and object-only MAE/RMSE.
# #     """
# #     BAR_W   = 80
# #     LABEL_W = 160
# #     CB_W    = BAR_W + LABEL_W   # = 240 px total colorbar width

# #     def _rsz(bgr):
# #         return cv2.resize(bgr, (panel_w, panel_h), interpolation=cv2.INTER_LINEAR)

# #     err_np = np.abs(pred_np - gt_np)
# #     err_display = err_np.copy()
# #     if obj_mask is not None:
# #         err_display[~obj_mask] = 0.0
# #     err_region = err_np[obj_mask] if obj_mask is not None else err_np
# #     err_max    = float(err_region.max())

# #     # -- fringe (greyscale) — pad right to align with colorbar panels ---------
# #     p_fringe = _rsz(_to_grey_bgr(fringe_np))
# #     p_fringe = _add_label_block(p_fringe, ["Fringe (input)"])
# #     p_fringe = np.hstack([p_fringe, np.zeros((panel_h, CB_W, 3), np.uint8)])

# #     # -- GT depth + colorbar --------------------------------------------------
# #     p_gt = _rsz(_to_colormap_uint8(gt_np, cv2.COLORMAP_TURBO))
# #     p_gt = _add_label_block(p_gt, [
# #         "GT Depth",
# #         f"min={gt_np.min():.3f}   max={gt_np.max():.3f}",
# #     ])
# #     p_gt = _add_colorbar(p_gt, cv2.COLORMAP_TURBO,
# #                           gt_np.min(), gt_np.max(), BAR_W, LABEL_W)

# #     # -- predicted depth + colorbar -------------------------------------------
# #     p_pred = _rsz(_to_colormap_uint8(pred_np, cv2.COLORMAP_TURBO))
# #     p_pred = _add_label_block(p_pred, [
# #         "Predicted Depth",
# #         f"min={pred_np.min():.3f}   max={pred_np.max():.3f}",
# #     ])
# #     p_pred = _add_colorbar(p_pred, cv2.COLORMAP_TURBO,
# #                             pred_np.min(), pred_np.max(), BAR_W, LABEL_W)

# #     # -- error map + colorbar -------------------------------------------------
# #     p_err = _rsz(_to_colormap_uint8(err_display, cv2.COLORMAP_HOT))
# #     p_err = _add_label_block(p_err, [
# #         "Abs Error (obj)" if obj_mask is not None else "Abs Error",
# #         f"MAE={mae_obj:.4f}   RMSE={rmse_obj:.4f}",
# #         f"max_err={err_max:.4f}",
# #     ])
# #     p_err = _add_colorbar(p_err, cv2.COLORMAP_HOT, 0.0, err_max, BAR_W, LABEL_W)

# #     panels = [p_fringe, p_gt, p_pred, p_err]

# #     # -- object mask (no colorbar needed) -------------------------------------
# #     if obj_mask is not None:
# #         n_obj = int(obj_mask.sum())
# #         pct   = 100.0 * n_obj / obj_mask.size
# #         p_mask = _rsz(cv2.cvtColor(obj_mask.astype(np.uint8) * 255,
# #                                     cv2.COLOR_GRAY2BGR))
# #         p_mask = _add_label_block(p_mask, [
# #             "Object Mask",
# #             f"{n_obj:,} px  ({pct:.1f}%)",
# #         ])
# #         p_mask = np.hstack([p_mask, np.zeros((panel_h, CB_W, 3), np.uint8)])
# #         panels.append(p_mask)

# #     # -- title bar ------------------------------------------------------------
# #     panel_total_w = panel_w + CB_W
# #     total_w       = panel_total_w * len(panels)
# #     title_h       = 140
# #     title_bar     = np.full((title_h, total_w, 3), 22, dtype=np.uint8)

# #     fs  = 1.6
# #     thk = 2

# #     txt1 = f"{network_name}   |   Full image  MAE={mae_full:.4f}   RMSE={rmse_full:.4f}"
# #     cv2.putText(title_bar, txt1, (20, 52),
# #                 cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), thk + 4, cv2.LINE_AA)
# #     cv2.putText(title_bar, txt1, (20, 52),
# #                 cv2.FONT_HERSHEY_SIMPLEX, fs, (160, 210, 255), thk, cv2.LINE_AA)

# #     txt2 = f"{'':>{len(network_name)}}          Obj only   MAE={mae_obj:.4f}   RMSE={rmse_obj:.4f}"
# #     cv2.putText(title_bar, txt2, (20, 108),
# #                 cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), thk + 4, cv2.LINE_AA)
# #     cv2.putText(title_bar, txt2, (20, 108),
# #                 cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 200, 100), thk, cv2.LINE_AA)

# #     canvas = np.vstack([title_bar, np.hstack(panels)])
# #     cv2.imwrite(save_path, canvas)
# #     print(f"PNG  saved -> {save_path}")
# #     print(f"Output size: {canvas.shape[1]} x {canvas.shape[0]} px")


# # # =============================================================================
# # # HTML report
# # # =============================================================================
# # def save_html_visualisation(
# #     fringe_np: np.ndarray,
# #     gt_np: np.ndarray,
# #     pred_np: np.ndarray,
# #     mae_full: float,
# #     rmse_full: float,
# #     mae_obj: float,
# #     rmse_obj: float,
# #     title: str,
# #     save_path: str,
# #     obj_mask: Optional[np.ndarray] = None,
# # ) -> None:

# #     fringe_b64 = _grey_to_b64(fringe_np)
# #     gt_b64     = _array_to_colormap_b64(gt_np)
# #     pred_b64   = _array_to_colormap_b64(pred_np)

# #     err_np = np.abs(pred_np - gt_np)
# #     if obj_mask is not None:
# #         err_obj_np = err_np.copy()
# #         err_obj_np[~obj_mask] = 0.0
# #         err_b64 = _array_to_colormap_b64(err_obj_np, "hot")
# #     else:
# #         err_b64 = _array_to_colormap_b64(err_np, "hot")

# #     mask_card = ""
# #     if obj_mask is not None:
# #         n_obj, n_total = int(obj_mask.sum()), obj_mask.size
# #         pct = 100.0 * n_obj / n_total
# #         mask_card = f"""
# #     <div class="card">
# #       <h3>Object Mask</h3>
# #       <img src="data:image/png;base64,{_mask_to_b64(obj_mask)}" alt="mask">
# #       <div class="stats">Object pixels: {n_obj:,} / {n_total:,} ({pct:.1f}%)</div>
# #     </div>"""

# #     cols = 5 if obj_mask is not None else 4
# #     max_err = err_np[obj_mask].max() if obj_mask is not None else err_np.max()

# #     html = f"""<!DOCTYPE html>
# # <html>
# # <head>
# #   <meta charset="utf-8"><title>{title}</title>
# #   <style>
# #     body  {{ font-family:Arial,sans-serif; background:#1a1a2e; color:#eee; margin:0; padding:20px; }}
# #     h1    {{ text-align:center; font-size:1.4rem; margin-bottom:6px; }}
# #     .met  {{ text-align:center; font-size:1rem; margin-bottom:20px; color:#a0cfff; line-height:1.9; }}
# #     .met .lbl {{ color:#8ecfff; font-weight:bold; }}
# #     .met .obj {{ color:#ffcc66; }}
# #     .grid {{ display:grid; grid-template-columns:repeat({cols},1fr); gap:12px; }}
# #     .card {{ background:#16213e; border-radius:8px; padding:10px; box-shadow:0 2px 8px #0008; }}
# #     .card h3  {{ margin:0 0 8px; font-size:.9rem; color:#8ecfff; }}
# #     .card img {{ width:100%; border-radius:4px; display:block; }}
# #     .stats    {{ margin-top:8px; font-size:.75rem; color:#aaa; }}
# #   </style>
# # </head>
# # <body>
# #   <h1>{title}</h1>
# #   <div class="met">
# #     <span class="lbl">Full image</span> &mdash;
# #     MAE = {mae_full:.6f} &nbsp;|&nbsp; RMSE = {rmse_full:.6f}<br>
# #     <span class="lbl obj">Object only</span> &mdash;
# #     <span class="obj">MAE = {mae_obj:.6f} &nbsp;|&nbsp; RMSE = {rmse_obj:.6f}</span>
# #   </div>
# #   <div class="grid">
# #     <div class="card"><h3>Fringe Image (input)</h3>
# #       <img src="data:image/png;base64,{fringe_b64}" alt="fringe"></div>
# #     <div class="card"><h3>GT Depth</h3>
# #       <img src="data:image/png;base64,{gt_b64}" alt="gt">
# #       <div class="stats">min={gt_np.min():.4f} &nbsp; max={gt_np.max():.4f}<br>
# #         mean={gt_np.mean():.4f} &nbsp; std={gt_np.std():.4f}</div></div>
# #     <div class="card"><h3>Predicted Depth</h3>
# #       <img src="data:image/png;base64,{pred_b64}" alt="pred">
# #       <div class="stats">min={pred_np.min():.4f} &nbsp; max={pred_np.max():.4f}<br>
# #         mean={pred_np.mean():.4f} &nbsp; std={pred_np.std():.4f}</div></div>
# #     <div class="card"><h3>Absolute Error Map (object region)</h3>
# #       <img src="data:image/png;base64,{err_b64}" alt="err">
# #       <div class="stats">MAE={mae_obj:.4f} &nbsp; RMSE={rmse_obj:.4f}<br>
# #         max_err={max_err:.4f}</div></div>
# #     {mask_card}
# #   </div>
# # </body></html>"""

# #     with open(save_path, "w") as f:
# #         f.write(html)
# #     print(f"HTML saved -> {save_path}")


# # # =============================================================================
# # # Main
# # # =============================================================================
# # def main():
# #     parser = argparse.ArgumentParser(
# #         description="Single-sample inference + object-only error + visualisation"
# #     )
# #     parser.add_argument("--image",   "-i", required=True,
# #                         help="Path to input fringe image")
# #     parser.add_argument("--depth",   "-d", required=True,
# #                         help="Path to GT depth file (.npy)")
# #     parser.add_argument("--weights", "-w", required=True,
# #                         help="Path to pretrained weights (.pth)")
# #     parser.add_argument("--config",  "-c", required=True,
# #                         help="Path to YAML config (network name + image size)")
# #     parser.add_argument("--output",  "-o", default=None,
# #                         help="Output directory (default: same dir as --image)")
# #     args = parser.parse_args()

# #     # -- config ---------------------------------------------------------------
# #     cfg          = OmegaConf.load(args.config)
# #     h, w         = cfg.ds.height, cfg.ds.width
# #     network_name = cfg.network
# #     device       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# #     print(f"Device      : {device}")
# #     print(f"Network     : {network_name}  |  target size: {h}x{w}")
# #     print(f"Mask method : Otsu on raw depth (largest component, auto-invert)")

# #     # -- output paths ---------------------------------------------------------
# #     out_dir   = args.output if args.output else str(Path(args.image).parent)
# #     os.makedirs(out_dir, exist_ok=True)
# #     stem      = Path(args.image).stem
# #     html_path = os.path.join(out_dir, f"{network_name}_{stem}_result.html")
# #     png_path  = os.path.join(out_dir, f"{network_name}_{stem}_result.png")

# #     # -- model ----------------------------------------------------------------
# #     model = fpp_networks[network_name](**dict(cfg.get("N_kwargs", {})))
# #     state_dict = torch.load(args.weights, map_location=device)
# #     if any(k.startswith("module.") for k in state_dict):
# #         state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
# #     model.load_state_dict(state_dict, strict=False)
# #     model.to(device).eval()
# #     print(f"Weights     : {args.weights}")

# #     # -- pre-process ----------------------------------------------------------
# #     img_tensor   = preprocess_image(args.image, h, w).to(device)
# #     depth_tensor = preprocess_depth(args.depth, h, w).to(device)
# #     print(f"Image       : {args.image}  ->  {tuple(img_tensor.shape)}")
# #     print(f"Depth       : {args.depth}  ->  {tuple(depth_tensor.shape)}")

# #     # -- inference ------------------------------------------------------------
# #     with torch.no_grad():
# #         raw  = model(img_tensor)
# #         pred = raw[0] if isinstance(raw, (list, tuple)) else raw

# #     pred_np   = pred.squeeze().cpu().float().numpy()
# #     gt_np     = depth_tensor.squeeze().cpu().float().numpy()
# #     fringe_np = img_tensor.squeeze().cpu().float().numpy()

# #     # -- scale pred to GT range -----------------------------------------------
# #     pred_np = (pred_np - pred_np.min()) / max(pred_np.max() - pred_np.min(), 1e-6)
# #     pred_np = pred_np * (gt_np.max() - gt_np.min()) + gt_np.min()

# #     # -- object mask ----------------------------------------------------------
# #     obj_mask = create_object_mask(args.depth, h, w)
# #     n_obj    = int(obj_mask.sum())
# #     n_total  = obj_mask.size

# #     # -- metrics --------------------------------------------------------------
# #     mae_full, rmse_full = compute_metrics(pred_np, gt_np)
# #     mae_obj,  rmse_obj  = compute_metrics(pred_np, gt_np, mask=obj_mask)

# #     print("\n" + "-" * 58)
# #     print(f"  [Full image]   MAE = {mae_full:.6f}   RMSE = {rmse_full:.6f}")
# #     print(f"  [Object only]  MAE = {mae_obj:.6f}   RMSE = {rmse_obj:.6f}")
# #     print(f"  Object pixels  : {n_obj:,} / {n_total:,}  ({100*n_obj/n_total:.1f}%)")
# #     print("-" * 58)
# #     print("\nDepth stats (object region only):")
# #     print(f"  GT   ->  min={gt_np[obj_mask].min():.4f}  max={gt_np[obj_mask].max():.4f}"
# #           f"  mean={gt_np[obj_mask].mean():.4f}  std={gt_np[obj_mask].std():.4f}")
# #     print(f"  Pred ->  min={pred_np[obj_mask].min():.4f}  max={pred_np[obj_mask].max():.4f}"
# #           f"  mean={pred_np[obj_mask].mean():.4f}  std={pred_np[obj_mask].std():.4f}")

# #     # -- save -----------------------------------------------------------------
# #     title = f"{network_name} | {stem}"
# #     save_html_visualisation(
# #         fringe_np, gt_np, pred_np,
# #         mae_full, rmse_full, mae_obj, rmse_obj,
# #         title, html_path, obj_mask=obj_mask,
# #     )
# #     save_png_summary(
# #         fringe_np, gt_np, pred_np,
# #         mae_full, rmse_full, mae_obj, rmse_obj,
# #         png_path, network_name=network_name, obj_mask=obj_mask,
# #     )


# # if __name__ == "__main__":
# #     main()

# """
# test_single.py  -  Stand-alone single-sample tester for Phase Depth Regression
# ================================================================================
# Usage
# -----
#   python test_single.py \
#       --image   /path/to/ref_0.tif \
#       --depth   /path/to/depth_X_0.npy \
#       --weights /path/to/model_best.pth \
#       --config  /path/to/config.yaml \
#       [--output  ./results/]   # optional directory; defaults to same dir as image
# """

# import argparse
# import base64
# import os
# import sys
# from typing import Optional, Tuple
# import cv2
# import numpy as np
# import torch
# import torchvision.transforms as T
# from omegaconf import OmegaConf
# from pathlib import Path

# # -- allow imports from the project root --------------------------------------
# sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
# from Networks import fpp_networks


# # =============================================================================
# # Pre-processing  (must exactly mirror training)
# # =============================================================================
# def preprocess_image(img_path: str, h: int, w: int) -> torch.Tensor:
#     """Load a fringe image and return a (1, 1, H, W) float tensor."""
#     img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
#     if img is None:
#         raise FileNotFoundError(f"Cannot read image: {img_path}")
#     img = img.astype(np.float32)
#     if img.ndim == 3:
#         img = img.mean(axis=2)
#     img = img[None, :, :]
#     tf = T.Compose([
#         T.Lambda(lambda x: torch.from_numpy(x).float()),
#         T.Resize((h, w), antialias=True),
#     ])
#     return tf(img).unsqueeze(0)


# def preprocess_depth(depth_path: str, h: int, w: int) -> torch.Tensor:
#     """
#     Load a .npy depth map and apply the same double-inversion used in
#     PhaseDepthDataset.__getitem__:
#     """
#     depth = np.load(depth_path).astype(np.float32)
#     if depth.ndim == 3:
#         depth = depth[0]
#     depth = depth[None, :, :]
#     tf = T.Compose([
#         T.Lambda(lambda x: torch.from_numpy(x).float()),
#         T.Lambda(lambda x: x.max() - x + x.min()),
#         T.Resize((h, w), antialias=True),
#     ])
#     d1 = tf(depth)
#     d2 = d1.max() - d1
#     return d2.unsqueeze(0)


# # =============================================================================
# # Object mask  (derived from RAW depth before any transforms)
# # =============================================================================
# def create_object_mask(
#     depth_path: str,
#     target_h: int,
#     target_w: int,
# ) -> np.ndarray:
#     raw = np.load(depth_path).astype(np.float32)
#     if raw.ndim == 3:
#         raw = raw[0]

#     lo, hi = raw.min(), raw.max()
#     norm = ((raw - lo) / max(hi - lo, 1e-6) * 255).astype(np.uint8)

#     _, mask_u8 = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

#     if mask_u8.mean() > 127:
#         mask_u8 = 255 - mask_u8

#     n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
#         mask_u8, connectivity=8
#     )
#     if n_labels > 1:
#         largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
#         mask_u8 = np.where(labels == largest, np.uint8(255), np.uint8(0))

#     mask_resized = cv2.resize(mask_u8, (target_w, target_h),
#                               interpolation=cv2.INTER_NEAREST)
#     return mask_resized > 0


# # =============================================================================
# # Metrics
# # =============================================================================
# def compute_metrics(
#     pred: np.ndarray,
#     gt: np.ndarray,
#     mask: Optional[np.ndarray] = None,
# ) -> Tuple[float, float]:
#     if mask is not None:
#         pred = pred[mask]
#         gt   = gt[mask]
#     diff = pred.ravel() - gt.ravel()
#     mae  = float(np.abs(diff).mean())
#     rmse = float(np.sqrt((diff ** 2).mean()))
#     return mae, rmse


# # =============================================================================
# # Visualisation helpers  (shared by PNG and HTML)
# # =============================================================================
# def _normalise_uint8(arr: np.ndarray) -> np.ndarray:
#     lo, hi = arr.min(), arr.max()
#     return ((arr - lo) / max(hi - lo, 1e-6) * 255).astype(np.uint8)


# def _array_to_colormap_b64(arr: np.ndarray, cmap_name: str = "turbo") -> str:
#     cmap_codes = {
#         "turbo": cv2.COLORMAP_TURBO,
#         "jet":   cv2.COLORMAP_JET,
#         "hot":   cv2.COLORMAP_HOT,
#     }
#     coloured = cv2.applyColorMap(
#         _normalise_uint8(arr), cmap_codes.get(cmap_name, cv2.COLORMAP_TURBO)
#     )
#     _, buf = cv2.imencode(".png", coloured)
#     return base64.b64encode(buf.tobytes()).decode()


# def _grey_to_b64(arr: np.ndarray) -> str:
#     _, buf = cv2.imencode(".png", _normalise_uint8(arr))
#     return base64.b64encode(buf.tobytes()).decode()


# def _mask_to_b64(mask: np.ndarray) -> str:
#     _, buf = cv2.imencode(".png", mask.astype(np.uint8) * 255)
#     return base64.b64encode(buf.tobytes()).decode()


# # =============================================================================
# # PNG-specific helpers
# # =============================================================================
# def _to_colormap_uint8(arr: np.ndarray, cmap: int = cv2.COLORMAP_TURBO) -> np.ndarray:
#     return cv2.applyColorMap(_normalise_uint8(arr), cmap)


# def _to_grey_bgr(arr: np.ndarray) -> np.ndarray:
#     return cv2.cvtColor(_normalise_uint8(arr), cv2.COLOR_GRAY2BGR)


# def _make_colorbar(
#     height: int,
#     cmap: int    = cv2.COLORMAP_TURBO,
#     val_min: float = 0.0,
#     val_max: float = 1.0,
#     bar_w: int   = 120,      
#     label_w: int = 220,     
#     n_ticks: int = 8,
#     font_scale: float = 1.2, 
#     thickness: int    = 2,
# ) -> np.ndarray:
#     total_w = bar_w + label_w
#     canvas  = np.zeros((height, total_w, 3), dtype=np.uint8)

#     gradient = np.linspace(255, 0, height, dtype=np.uint8).reshape(height, 1)
#     strip    = cv2.applyColorMap(gradient, cmap)
#     strip    = cv2.resize(strip, (bar_w, height))
#     canvas[:, :bar_w] = strip

#     cv2.rectangle(canvas, (0, 0), (bar_w - 1, height - 1), (180, 180, 180), 1)

#     for i in range(n_ticks):
#         t   = i / (n_ticks - 1)
#         val = val_max - t * (val_max - val_min)
#         y   = int(t * (height - 1))
#         cv2.line(canvas, (bar_w, y), (bar_w + 16, y), (220, 220, 220), 2)
#         label_y = min(y + 12, height - 4)
        
#         cv2.putText(canvas, f"{val:.3f}", (bar_w + 22, label_y),
#                     cv2.FONT_HERSHEY_SIMPLEX, font_scale,
#                     (0, 0, 0), thickness + 4, cv2.LINE_AA)
        
#         cv2.putText(canvas, f"{val:.3f}", (bar_w + 22, label_y),
#                     cv2.FONT_HERSHEY_SIMPLEX, font_scale,
#                     (240, 240, 240), thickness, cv2.LINE_AA)

#     return canvas


# def _add_colorbar(
#     panel: np.ndarray,
#     cmap: int,
#     val_min: float,
#     val_max: float,
#     bar_w: int   = 80,
#     label_w: int = 220, 
#     font_scale: float = 1.2
# ) -> np.ndarray:
#     cb = _make_colorbar(panel.shape[0], cmap=cmap,
#                         val_min=val_min, val_max=val_max,
#                         bar_w=bar_w, label_w=label_w, font_scale=font_scale)
#     return np.hstack([panel, cb])


# def _add_label_block(
#     img: np.ndarray,
#     lines: list,
#     font_scale: float = 1.2,
#     thickness: int    = 2,
#     pad: int          = 14,
# ) -> np.ndarray:
#     out  = img.copy()
#     h, w = out.shape[:2]
#     lh   = int(cv2.getTextSize("A", cv2.FONT_HERSHEY_SIMPLEX,
#                                 font_scale, thickness)[0][1] * 2.5)
#     box_h = lh * len(lines) + pad * 2

#     overlay = out.copy()
#     cv2.rectangle(overlay, (0, h - box_h), (w, h), (15, 15, 15), -1)
#     cv2.addWeighted(overlay, 0.78, out, 0.22, 0, out)

#     for i, text in enumerate(lines):
#         y = h - box_h + pad + (i + 1) * lh - 4
#         cv2.putText(out, text, (pad + 2, y + 2),
#                     cv2.FONT_HERSHEY_SIMPLEX, font_scale,
#                     (0, 0, 0), thickness + 4, cv2.LINE_AA)
#         cv2.putText(out, text, (pad, y),
#                     cv2.FONT_HERSHEY_SIMPLEX, font_scale,
#                     (230, 230, 230), thickness, cv2.LINE_AA)
#     return out


# # =============================================================================
# # PNG summary  — 2x3 Grid layout, Corrected Aspect Ratio
# # =============================================================================
# def save_png_summary(
#     fringe_np: np.ndarray,
#     gt_np: np.ndarray,
#     pred_np: np.ndarray,
#     mae_full: float,
#     rmse_full: float,
#     mae_obj: float,
#     rmse_obj: float,
#     save_path: str,
#     network_name: str = "",
#     obj_mask: Optional[np.ndarray] = None,
#     panel_w: int = 900,   
# ) -> None:
    
#     # -------------------------------------------------------------------------
#     # The Fix: Calculate height dynamically based on true image aspect ratio
#     # -------------------------------------------------------------------------
#     orig_h, orig_w = fringe_np.shape
#     panel_h = int(orig_h * (panel_w / float(orig_w)))
    
#     BAR_W   = 70
#     LABEL_W = 230 
#     CB_W    = BAR_W + LABEL_W   
#     FONT_SC = 1.1

#     def _rsz(bgr):
#         return cv2.resize(bgr, (panel_w, panel_h), interpolation=cv2.INTER_LINEAR)

#     err_np = np.abs(pred_np - gt_np)
#     err_display = err_np.copy()
#     if obj_mask is not None:
#         err_display[~obj_mask] = 0.0
#     err_region = err_np[obj_mask] if obj_mask is not None else err_np
#     err_max    = float(err_region.max())

#     # 1. Fringe
#     p_fringe = _rsz(_to_grey_bgr(fringe_np))
#     p_fringe = _add_label_block(p_fringe, ["Fringe (input)"])
#     p_fringe = np.hstack([p_fringe, np.zeros((panel_h, CB_W, 3), np.uint8)])

#     # 2. GT
#     p_gt = _rsz(_to_colormap_uint8(gt_np, cv2.COLORMAP_TURBO))
#     p_gt = _add_label_block(p_gt, [
#         "GT Depth",
#         f"min={gt_np.min():.3f}   max={gt_np.max():.3f}",
#     ])
#     p_gt = _add_colorbar(p_gt, cv2.COLORMAP_TURBO, gt_np.min(), gt_np.max(), BAR_W, LABEL_W, FONT_SC)

#     # 3. Pred
#     p_pred = _rsz(_to_colormap_uint8(pred_np, cv2.COLORMAP_TURBO))
#     p_pred = _add_label_block(p_pred, [
#         "Predicted Depth",
#         f"min={pred_np.min():.3f}   max={pred_np.max():.3f}",
#     ])
#     p_pred = _add_colorbar(p_pred, cv2.COLORMAP_TURBO, pred_np.min(), pred_np.max(), BAR_W, LABEL_W, FONT_SC)

#     # 4. Error
#     p_err = _rsz(_to_colormap_uint8(err_display, cv2.COLORMAP_HOT))
#     p_err = _add_label_block(p_err, [
#         "Abs Error (obj)" if obj_mask is not None else "Abs Error",
#         f"MAE={mae_obj:.4f}   RMSE={rmse_obj:.4f}",
#         f"max_err={err_max:.4f}",
#     ])
#     p_err = _add_colorbar(p_err, cv2.COLORMAP_HOT, 0.0, err_max, BAR_W, LABEL_W, FONT_SC)

#     panels = [p_fringe, p_gt, p_pred, p_err]

#     # 5. Mask
#     if obj_mask is not None:
#         n_obj = int(obj_mask.sum())
#         pct   = 100.0 * n_obj / obj_mask.size
#         p_mask = _rsz(cv2.cvtColor(obj_mask.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR))
#         p_mask = _add_label_block(p_mask, [
#             "Object Mask",
#             f"{n_obj:,} px  ({pct:.1f}%)",
#         ])
#         p_mask = np.hstack([p_mask, np.zeros((panel_h, CB_W, 3), np.uint8)])
#         panels.append(p_mask)

#     # Format into a 2x3 Grid
#     panel_total_w = panel_w + CB_W
#     blank = np.zeros((panel_h, panel_total_w, 3), dtype=np.uint8)
    
#     while len(panels) < 6:
#         panels.append(blank)

#     row1 = np.hstack(panels[:3])
#     row2 = np.hstack(panels[3:6])
#     grid = np.vstack([row1, row2])

#     # -- title bar ------------------------------------------------------------
#     total_w       = panel_total_w * 3
#     title_h       = 140
#     title_bar     = np.full((title_h, total_w, 3), 22, dtype=np.uint8)

#     fs  = 1.5
#     thk = 2

#     txt1 = f"{network_name}   |   Full image  MAE={mae_full:.4f}   RMSE={rmse_full:.4f}"
#     cv2.putText(title_bar, txt1, (20, 52),
#                 cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), thk + 4, cv2.LINE_AA)
#     cv2.putText(title_bar, txt1, (20, 52),
#                 cv2.FONT_HERSHEY_SIMPLEX, fs, (160, 210, 255), thk, cv2.LINE_AA)

#     txt2 = f"{'':>{len(network_name)}}          Obj only   MAE={mae_obj:.4f}   RMSE={rmse_obj:.4f}"
#     cv2.putText(title_bar, txt2, (20, 108),
#                 cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), thk + 4, cv2.LINE_AA)
#     cv2.putText(title_bar, txt2, (20, 108),
#                 cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 200, 100), thk, cv2.LINE_AA)

#     canvas = np.vstack([title_bar, grid])
#     cv2.imwrite(save_path, canvas)
#     print(f"PNG  saved -> {save_path}")
#     print(f"Output size: {canvas.shape[1]} x {canvas.shape[0]} px")


# # =============================================================================
# # HTML report
# # =============================================================================
# def save_html_visualisation(
#     fringe_np: np.ndarray, gt_np: np.ndarray, pred_np: np.ndarray,
#     mae_full: float, rmse_full: float, mae_obj: float, rmse_obj: float,
#     title: str, save_path: str, obj_mask: Optional[np.ndarray] = None,
# ) -> None:

#     fringe_b64 = _grey_to_b64(fringe_np)
#     gt_b64     = _array_to_colormap_b64(gt_np)
#     pred_b64   = _array_to_colormap_b64(pred_np)

#     err_np = np.abs(pred_np - gt_np)
#     if obj_mask is not None:
#         err_obj_np = err_np.copy()
#         err_obj_np[~obj_mask] = 0.0
#         err_b64 = _array_to_colormap_b64(err_obj_np, "hot")
#     else:
#         err_b64 = _array_to_colormap_b64(err_np, "hot")

#     mask_card = ""
#     if obj_mask is not None:
#         n_obj, n_total = int(obj_mask.sum()), obj_mask.size
#         pct = 100.0 * n_obj / n_total
#         mask_card = f"""
#     <div class="card">
#       <h3>Object Mask</h3>
#       <img src="data:image/png;base64,{_mask_to_b64(obj_mask)}" alt="mask">
#       <div class="stats">Object pixels: {n_obj:,} / {n_total:,} ({pct:.1f}%)</div>
#     </div>"""

#     cols = 5 if obj_mask is not None else 4
#     max_err = err_np[obj_mask].max() if obj_mask is not None else err_np.max()

#     html = f"""<!DOCTYPE html>
# <html>
# <head>
#   <meta charset="utf-8"><title>{title}</title>
#   <style>
#     body  {{ font-family:Arial,sans-serif; background:#1a1a2e; color:#eee; margin:0; padding:20px; }}
#     h1    {{ text-align:center; font-size:1.4rem; margin-bottom:6px; }}
#     .met  {{ text-align:center; font-size:1rem; margin-bottom:20px; color:#a0cfff; line-height:1.9; }}
#     .met .lbl {{ color:#8ecfff; font-weight:bold; }}
#     .met .obj {{ color:#ffcc66; }}
#     .grid {{ display:grid; grid-template-columns:repeat({cols},1fr); gap:12px; }}
#     .card {{ background:#16213e; border-radius:8px; padding:10px; box-shadow:0 2px 8px #0008; }}
#     .card h3  {{ margin:0 0 8px; font-size:.9rem; color:#8ecfff; }}
#     .card img {{ width:100%; border-radius:4px; display:block; }}
#     .stats    {{ margin-top:8px; font-size:.75rem; color:#aaa; }}
#   </style>
# </head>
# <body>
#   <h1>{title}</h1>
#   <div class="met">
#     <span class="lbl">Full image</span> &mdash;
#     MAE = {mae_full:.6f} &nbsp;|&nbsp; RMSE = {rmse_full:.6f}<br>
#     <span class="lbl obj">Object only</span> &mdash;
#     <span class="obj">MAE = {mae_obj:.6f} &nbsp;|&nbsp; RMSE = {rmse_obj:.6f}</span>
#   </div>
#   <div class="grid">
#     <div class="card"><h3>Fringe Image (input)</h3>
#       <img src="data:image/png;base64,{fringe_b64}" alt="fringe"></div>
#     <div class="card"><h3>GT Depth</h3>
#       <img src="data:image/png;base64,{gt_b64}" alt="gt">
#       <div class="stats">min={gt_np.min():.4f} &nbsp; max={gt_np.max():.4f}<br>
#         mean={gt_np.mean():.4f} &nbsp; std={gt_np.std():.4f}</div></div>
#     <div class="card"><h3>Predicted Depth</h3>
#       <img src="data:image/png;base64,{pred_b64}" alt="pred">
#       <div class="stats">min={pred_np.min():.4f} &nbsp; max={pred_np.max():.4f}<br>
#         mean={pred_np.mean():.4f} &nbsp; std={pred_np.std():.4f}</div></div>
#     <div class="card"><h3>Absolute Error Map (object region)</h3>
#       <img src="data:image/png;base64,{err_b64}" alt="err">
#       <div class="stats">MAE={mae_obj:.4f} &nbsp; RMSE={rmse_obj:.4f}<br>
#         max_err={max_err:.4f}</div></div>
#     {mask_card}
#   </div>
# </body></html>"""

#     with open(save_path, "w") as f:
#         f.write(html)
#     print(f"HTML saved -> {save_path}")


# # =============================================================================
# # Main
# # =============================================================================
# def main():
#     parser = argparse.ArgumentParser(
#         description="Single-sample inference + object-only error + visualisation"
#     )
#     parser.add_argument("--image",   "-i", required=True, help="Path to input fringe image")
#     parser.add_argument("--depth",   "-d", required=True, help="Path to GT depth file (.npy)")
#     parser.add_argument("--weights", "-w", required=True, help="Path to pretrained weights (.pth)")
#     parser.add_argument("--config",  "-c", required=True, help="Path to YAML config")
#     parser.add_argument("--output",  "-o", default=None, help="Output directory")
#     args = parser.parse_args()

#     # -- config ---------------------------------------------------------------
#     cfg          = OmegaConf.load(args.config)
#     h, w         = cfg.ds.height, cfg.ds.width
#     network_name = cfg.network
#     device       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#     print(f"Device      : {device}")
#     print(f"Network     : {network_name}  |  target size: {h}x{w}")
#     print(f"Mask method : Otsu on raw depth (largest component, auto-invert)")

#     # -- output paths ---------------------------------------------------------
#     out_dir   = args.output if args.output else str(Path(args.image).parent)
#     os.makedirs(out_dir, exist_ok=True)
#     stem      = Path(args.image).stem
#     html_path = os.path.join(out_dir, f"{network_name}_{stem}_result.html")
#     png_path  = os.path.join(out_dir, f"{network_name}_{stem}_result.png")

#     # -- model ----------------------------------------------------------------
#     model = fpp_networks[network_name](**dict(cfg.get("N_kwargs", {})))
#     state_dict = torch.load(args.weights, map_location=device)
#     if any(k.startswith("module.") for k in state_dict):
#         state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
#     model.load_state_dict(state_dict, strict=False)
#     model.to(device).eval()
#     print(f"Weights     : {args.weights}")

#     # -- pre-process ----------------------------------------------------------
#     img_tensor   = preprocess_image(args.image, h, w).to(device)
#     depth_tensor = preprocess_depth(args.depth, h, w).to(device)

#     # -- inference ------------------------------------------------------------
#     with torch.no_grad():
#         raw  = model(img_tensor)
#         pred = raw[0] if isinstance(raw, (list, tuple)) else raw

#     pred_np   = pred.squeeze().cpu().float().numpy()
#     # pred_np   = pred_np.max() - pred_np
#     gt_np     = depth_tensor.squeeze().cpu().float().numpy()
#     fringe_np = img_tensor.squeeze().cpu().float().numpy()

#     # -- scale pred to GT range -----------------------------------------------
#     pred_np = (pred_np - pred_np.min()) / max(pred_np.max() - pred_np.min(), 1e-6)
#     pred_np = pred_np * (gt_np.max() - gt_np.min()) + gt_np.min()

#     # -- object mask ----------------------------------------------------------
#     obj_mask = create_object_mask(args.depth, h, w)
#     n_obj    = int(obj_mask.sum())
#     n_total  = obj_mask.size

#     # -- metrics --------------------------------------------------------------
#     mae_full, rmse_full = compute_metrics(pred_np, gt_np)
#     mae_obj,  rmse_obj  = compute_metrics(pred_np, gt_np, mask=obj_mask)

#     print("\n" + "-" * 58)
#     print(f"  [Full image]   MAE = {mae_full:.6f}   RMSE = {rmse_full:.6f}")
#     print(f"  [Object only]  MAE = {mae_obj:.6f}   RMSE = {rmse_obj:.6f}")
#     print(f"  Object pixels  : {n_obj:,} / {n_total:,}  ({100*n_obj/n_total:.1f}%)")
#     print("-" * 58)

#     # -- save -----------------------------------------------------------------
#     title = f"{network_name} | {stem}"
#     save_html_visualisation(
#         fringe_np, gt_np, pred_np,
#         mae_full, rmse_full, mae_obj, rmse_obj,
#         title, html_path, obj_mask=obj_mask,
#     )
#     save_png_summary(
#         fringe_np, gt_np, pred_np,
#         mae_full, rmse_full, mae_obj, rmse_obj,
#         png_path, network_name=network_name, obj_mask=obj_mask,
#     )


# if __name__ == "__main__":
#     main()

# """
# test_single.py  -  Stand-alone single-sample tester for Phase Depth Regression
# ================================================================================
# Usage
# -----
#   python test_single.py \
#       --image   /path/to/ref_0.tif \
#       --depth   /path/to/depth_X_0.npy \
#       --weights /path/to/model_best.pth \
#       --config  /path/to/config.yaml \
#       [--output  ./results/]   # optional directory; defaults to same dir as image
# """

# import argparse
# import base64
# import os
# import sys
# from typing import Optional, Tuple
# import cv2
# import numpy as np
# import torch
# import torchvision.transforms as T
# from omegaconf import OmegaConf
# from pathlib import Path

# # -- allow imports from the project root --------------------------------------
# sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
# from Networks import fpp_networks


# # =============================================================================
# # Pre-processing  (must exactly mirror training)
# # =============================================================================
# def preprocess_image(img_path: str, h: int, w: int) -> torch.Tensor:
#     """Load a fringe image and return a (1, 1, H, W) float tensor."""
#     img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
#     if img is None:
#         raise FileNotFoundError(f"Cannot read image: {img_path}")
#     img = img.astype(np.float32)
#     if img.ndim == 3:
#         img = img.mean(axis=2)
#     img = img[None, :, :]
#     tf = T.Compose([
#         T.Lambda(lambda x: torch.from_numpy(x).float()),
#         T.Resize((h, w), antialias=True),
#     ])
#     return tf(img).unsqueeze(0)


# def preprocess_depth(depth_path: str, h: int, w: int) -> torch.Tensor:
#     """
#     Load a .npy depth map and apply the same double-inversion used in
#     PhaseDepthDataset.__getitem__:
#     """
#     depth = np.load(depth_path).astype(np.float32)
#     if depth.ndim == 3:
#         depth = depth[0]
#     depth = depth[None, :, :]
#     tf = T.Compose([
#         T.Lambda(lambda x: torch.from_numpy(x).float()),
#         T.Lambda(lambda x: x.max() - x + x.min()),
#         T.Resize((h, w), antialias=True),
#     ])
#     d1 = tf(depth)
#     d2 = d1.max() - d1
#     return d2.unsqueeze(0)


# # =============================================================================
# # Object mask  (derived from RAW depth before any transforms)
# # =============================================================================
# def create_object_mask(
#     depth_path: str,
#     target_h: int,
#     target_w: int,
# ) -> np.ndarray:
#     raw = np.load(depth_path).astype(np.float32)
#     if raw.ndim == 3:
#         raw = raw[0]

#     lo, hi = raw.min(), raw.max()
#     norm = ((raw - lo) / max(hi - lo, 1e-6) * 255).astype(np.uint8)

#     _, mask_u8 = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

#     if mask_u8.mean() > 127:
#         mask_u8 = 255 - mask_u8

#     n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
#         mask_u8, connectivity=8
#     )
#     if n_labels > 1:
#         largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
#         mask_u8 = np.where(labels == largest, np.uint8(255), np.uint8(0))

#     mask_resized = cv2.resize(mask_u8, (target_w, target_h),
#                               interpolation=cv2.INTER_NEAREST)
#     return mask_resized > 0


# # =============================================================================
# # Metrics
# # =============================================================================
# def compute_metrics(
#     pred: np.ndarray,
#     gt: np.ndarray,
#     mask: Optional[np.ndarray] = None,
# ) -> Tuple[float, float]:
#     if mask is not None:
#         pred = pred[mask]
#         gt   = gt[mask]
#     diff = pred.ravel() - gt.ravel()
#     mae  = float(np.abs(diff).mean())
#     rmse = float(np.sqrt((diff ** 2).mean()))
#     return mae, rmse


# # =============================================================================
# # Visualisation helpers  (shared by PNG and HTML)
# # =============================================================================
# def _normalise_uint8(arr: np.ndarray) -> np.ndarray:
#     lo, hi = arr.min(), arr.max()
#     return ((arr - lo) / max(hi - lo, 1e-6) * 255).astype(np.uint8)


# def _array_to_colormap_b64(arr: np.ndarray, cmap_name: str = "turbo") -> str:
#     cmap_codes = {
#         "turbo": cv2.COLORMAP_TURBO,
#         "jet":   cv2.COLORMAP_JET,
#         "hot":   cv2.COLORMAP_HOT,
#     }
#     coloured = cv2.applyColorMap(
#         _normalise_uint8(arr), cmap_codes.get(cmap_name, cv2.COLORMAP_TURBO)
#     )
#     _, buf = cv2.imencode(".png", coloured)
#     return base64.b64encode(buf.tobytes()).decode()


# def _grey_to_b64(arr: np.ndarray) -> str:
#     _, buf = cv2.imencode(".png", _normalise_uint8(arr))
#     return base64.b64encode(buf.tobytes()).decode()


# def _mask_to_b64(mask: np.ndarray) -> str:
#     _, buf = cv2.imencode(".png", mask.astype(np.uint8) * 255)
#     return base64.b64encode(buf.tobytes()).decode()


# # =============================================================================
# # PNG-specific helpers
# # =============================================================================
# def _to_colormap_uint8(arr: np.ndarray, cmap: int = cv2.COLORMAP_TURBO) -> np.ndarray:
#     return cv2.applyColorMap(_normalise_uint8(arr), cmap)


# def _to_grey_bgr(arr: np.ndarray) -> np.ndarray:
#     return cv2.cvtColor(_normalise_uint8(arr), cv2.COLOR_GRAY2BGR)


# def _make_colorbar(
#     height: int,
#     cmap: int    = cv2.COLORMAP_TURBO,
#     val_min: float = 0.0,
#     val_max: float = 1.0,
#     bar_w: int   = 120,      
#     label_w: int = 220,     
#     n_ticks: int = 8,
#     font_scale: float = 1.2, 
#     thickness: int    = 2,
# ) -> np.ndarray:
#     """Create a colorbar with proper visibility and margins"""
#     total_w = bar_w + label_w + 10  # Added margin
#     canvas  = np.zeros((height, total_w, 3), dtype=np.uint8)
    
#     # Create gradient from bottom (min) to top (max) for better readability
#     gradient = np.linspace(0, 255, height, dtype=np.uint8).reshape(height, 1)
#     strip    = cv2.applyColorMap(gradient, cmap)
#     strip    = cv2.resize(strip, (bar_w, height))
#     canvas[:, :bar_w] = strip
    
#     # Add border around colorbar
#     cv2.rectangle(canvas, (0, 0), (bar_w - 1, height - 1), (255, 255, 255), 1)
    
#     # Add ticks and labels
#     for i in range(n_ticks):
#         t   = i / (n_ticks - 1)
#         val = val_min + t * (val_max - val_min)  # Now from bottom to top
#         y   = height - 1 - int(t * (height - 1))  # Reverse for proper orientation
        
#         # Ensure tick stays within bounds
#         y = np.clip(y, 10, height - 10)
        
#         # Draw tick line
#         cv2.line(canvas, (bar_w, y), (bar_w + 12, y), (255, 255, 255), 2)
        
#         # Position label
#         label_y = y + 6
#         if label_y > height - 5:
#             label_y = height - 5
#         if label_y < 15:
#             label_y = 15
        
#         # Draw label with background for readability
#         label = f"{val:.3f}"
#         (text_w, text_h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 
#                                                       font_scale, thickness)
        
#         # Draw dark background for text
#         cv2.rectangle(canvas, 
#                      (bar_w + 14, label_y - text_h - 4), 
#                      (bar_w + 14 + text_w + 8, label_y + 4), 
#                      (0, 0, 0), -1)
        
#         # Draw text
#         cv2.putText(canvas, label, (bar_w + 18, label_y),
#                     cv2.FONT_HERSHEY_SIMPLEX, font_scale,
#                     (255, 255, 255), thickness, cv2.LINE_AA)
    
#     return canvas


# def _add_colorbar(
#     panel: np.ndarray,
#     cmap: int,
#     val_min: float,
#     val_max: float,
#     bar_w: int   = 80,
#     label_w: int = 220, 
#     font_scale: float = 1.2
# ) -> np.ndarray:
#     """Add colorbar to panel with proper alignment"""
#     cb = _make_colorbar(panel.shape[0], cmap=cmap,
#                         val_min=val_min, val_max=val_max,
#                         bar_w=bar_w, label_w=label_w, font_scale=font_scale)
#     return np.hstack([panel, cb])


# def _add_label_block(
#     img: np.ndarray,
#     lines: list,
#     font_scale: float = 1.2,
#     thickness: int    = 2,
#     pad: int          = 14,
# ) -> np.ndarray:
#     out  = img.copy()
#     h, w = out.shape[:2]
#     lh   = int(cv2.getTextSize("A", cv2.FONT_HERSHEY_SIMPLEX,
#                                 font_scale, thickness)[0][1] * 2.5)
#     box_h = lh * len(lines) + pad * 2

#     overlay = out.copy()
#     cv2.rectangle(overlay, (0, h - box_h), (w, h), (15, 15, 15), -1)
#     cv2.addWeighted(overlay, 0.78, out, 0.22, 0, out)

#     for i, text in enumerate(lines):
#         y = h - box_h + pad + (i + 1) * lh - 4
#         cv2.putText(out, text, (pad + 2, y + 2),
#                     cv2.FONT_HERSHEY_SIMPLEX, font_scale,
#                     (0, 0, 0), thickness + 4, cv2.LINE_AA)
#         cv2.putText(out, text, (pad, y),
#                     cv2.FONT_HERSHEY_SIMPLEX, font_scale,
#                     (230, 230, 230), thickness, cv2.LINE_AA)
#     return out


# # =============================================================================
# # PNG summary  — 2x3 Grid layout, Corrected Aspect Ratio
# # =============================================================================
# def save_png_summary(
#     fringe_np: np.ndarray,
#     gt_np: np.ndarray,
#     pred_np: np.ndarray,
#     mae_full: float,
#     rmse_full: float,
#     mae_obj: float,
#     rmse_obj: float,
#     save_path: str,
#     network_name: str = "",
#     obj_mask: Optional[np.ndarray] = None,
#     panel_w: int = 900,   
# ) -> None:
    
#     # Calculate height dynamically based on true image aspect ratio
#     orig_h, orig_w = fringe_np.shape
#     panel_h = int(orig_h * (panel_w / float(orig_w)))
    
#     BAR_W   = 70
#     LABEL_W = 230 
#     CB_W    = BAR_W + LABEL_W + 10  # Added margin
#     FONT_SC = 1.1

#     def _rsz(bgr):
#         return cv2.resize(bgr, (panel_w, panel_h), interpolation=cv2.INTER_LINEAR)

#     err_np = np.abs(pred_np - gt_np)
#     err_display = err_np.copy()
#     if obj_mask is not None:
#         err_display[~obj_mask] = 0.0
#     err_region = err_np[obj_mask] if obj_mask is not None else err_np
#     err_max    = float(err_region.max())

#     # 1. Fringe
#     p_fringe = _rsz(_to_grey_bgr(fringe_np))
#     p_fringe = _add_label_block(p_fringe, ["Fringe (input)"])
#     p_fringe = np.hstack([p_fringe, np.zeros((panel_h, CB_W, 3), np.uint8)])

#     # 2. GT
#     p_gt = _rsz(_to_colormap_uint8(gt_np, cv2.COLORMAP_TURBO))
#     p_gt = _add_label_block(p_gt, [
#         "GT Depth",
#         f"min={gt_np.min():.3f}   max={gt_np.max():.3f}",
#     ])
#     p_gt = _add_colorbar(p_gt, cv2.COLORMAP_TURBO, gt_np.min(), gt_np.max(), BAR_W, LABEL_W, FONT_SC)

#     # 3. Pred
#     p_pred = _rsz(_to_colormap_uint8(pred_np, cv2.COLORMAP_TURBO))
#     p_pred = _add_label_block(p_pred, [
#         "Predicted Depth",
#         f"min={pred_np.min():.3f}   max={pred_np.max():.3f}",
#     ])
#     p_pred = _add_colorbar(p_pred, cv2.COLORMAP_TURBO, pred_np.min(), pred_np.max(), BAR_W, LABEL_W, FONT_SC)

#     # 4. Error
#     p_err = _rsz(_to_colormap_uint8(err_display, cv2.COLORMAP_HOT))
#     p_err = _add_label_block(p_err, [
#         "Abs Error (obj)" if obj_mask is not None else "Abs Error",
#         f"MAE={mae_obj:.4f}   RMSE={rmse_obj:.4f}",
#         f"max_err={err_max:.4f}",
#     ])
#     p_err = _add_colorbar(p_err, cv2.COLORMAP_HOT, 0.0, err_max, BAR_W, LABEL_W, FONT_SC)

#     panels = [p_fringe, p_gt, p_pred, p_err]

#     # 5. Mask
#     if obj_mask is not None:
#         n_obj = int(obj_mask.sum())
#         pct   = 100.0 * n_obj / obj_mask.size
#         p_mask = _rsz(cv2.cvtColor(obj_mask.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR))
#         p_mask = _add_label_block(p_mask, [
#             "Object Mask",
#             f"{n_obj:,} px  ({pct:.1f}%)",
#         ])
#         p_mask = np.hstack([p_mask, np.zeros((panel_h, CB_W, 3), np.uint8)])
#         panels.append(p_mask)

#     # Format into a 2x3 Grid
#     panel_total_w = panel_w + CB_W
#     blank = np.zeros((panel_h, panel_total_w, 3), dtype=np.uint8)
    
#     while len(panels) < 6:
#         panels.append(blank)

#     row1 = np.hstack(panels[:3])
#     row2 = np.hstack(panels[3:6])
#     grid = np.vstack([row1, row2])

#     # Title bar
#     total_w       = panel_total_w * 3
#     title_h       = 140
#     title_bar     = np.full((title_h, total_w, 3), 22, dtype=np.uint8)

#     fs  = 1.5
#     thk = 2

#     txt1 = f"{network_name}   |   Full image  MAE={mae_full:.4f}   RMSE={rmse_full:.4f}"
#     cv2.putText(title_bar, txt1, (20, 52),
#                 cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), thk + 4, cv2.LINE_AA)
#     cv2.putText(title_bar, txt1, (20, 52),
#                 cv2.FONT_HERSHEY_SIMPLEX, fs, (160, 210, 255), thk, cv2.LINE_AA)

#     txt2 = f"{'':>{len(network_name)}}          Obj only   MAE={mae_obj:.4f}   RMSE={rmse_obj:.4f}"
#     cv2.putText(title_bar, txt2, (20, 108),
#                 cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), thk + 4, cv2.LINE_AA)
#     cv2.putText(title_bar, txt2, (20, 108),
#                 cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 200, 100), thk, cv2.LINE_AA)

#     canvas = np.vstack([title_bar, grid])
#     cv2.imwrite(save_path, canvas)
#     print(f"PNG  saved -> {save_path}")
#     print(f"Output size: {canvas.shape[1]} x {canvas.shape[0]} px")


# # =============================================================================
# # HTML report
# # =============================================================================
# def save_html_visualisation(
#     fringe_np: np.ndarray, gt_np: np.ndarray, pred_np: np.ndarray,
#     mae_full: float, rmse_full: float, mae_obj: float, rmse_obj: float,
#     title: str, save_path: str, obj_mask: Optional[np.ndarray] = None,
# ) -> None:

#     fringe_b64 = _grey_to_b64(fringe_np)
#     gt_b64     = _array_to_colormap_b64(gt_np)
#     pred_b64   = _array_to_colormap_b64(pred_np)

#     err_np = np.abs(pred_np - gt_np)
#     if obj_mask is not None:
#         err_obj_np = err_np.copy()
#         err_obj_np[~obj_mask] = 0.0
#         err_b64 = _array_to_colormap_b64(err_obj_np, "hot")
#     else:
#         err_b64 = _array_to_colormap_b64(err_np, "hot")

#     mask_card = ""
#     if obj_mask is not None:
#         n_obj, n_total = int(obj_mask.sum()), obj_mask.size
#         pct = 100.0 * n_obj / n_total
#         mask_card = f"""
#     <div class="card">
#       <h3>Object Mask</h3>
#       <img src="data:image/png;base64,{_mask_to_b64(obj_mask)}" alt="mask">
#       <div class="stats">Object pixels: {n_obj:,} / {n_total:,} ({pct:.1f}%)</div>
#     </div>"""

#     cols = 5 if obj_mask is not None else 4
#     max_err = err_np[obj_mask].max() if obj_mask is not None else err_np.max()

#     html = f"""<!DOCTYPE html>
# <html>
# <head>
#   <meta charset="utf-8"><title>{title}</title>
#   <style>
#     body  {{ font-family:Arial,sans-serif; background:#1a1a2e; color:#eee; margin:0; padding:20px; }}
#     h1    {{ text-align:center; font-size:1.4rem; margin-bottom:6px; }}
#     .met  {{ text-align:center; font-size:1rem; margin-bottom:20px; color:#a0cfff; line-height:1.9; }}
#     .met .lbl {{ color:#8ecfff; font-weight:bold; }}
#     .met .obj {{ color:#ffcc66; }}
#     .grid {{ display:grid; grid-template-columns:repeat({cols},1fr); gap:12px; }}
#     .card {{ background:#16213e; border-radius:8px; padding:10px; box-shadow:0 2px 8px #0008; }}
#     .card h3  {{ margin:0 0 8px; font-size:.9rem; color:#8ecfff; }}
#     .card img {{ width:100%; border-radius:4px; display:block; }}
#     .stats    {{ margin-top:8px; font-size:.75rem; color:#aaa; }}
#   </style>
# </head>
# <body>
#   <h1>{title}</h1>
#   <div class="met">
#     <span class="lbl">Full image</span> &mdash;
#     MAE = {mae_full:.6f} &nbsp;|&nbsp; RMSE = {rmse_full:.6f}<br>
#     <span class="lbl obj">Object only</span> &mdash;
#     <span class="obj">MAE = {mae_obj:.6f} &nbsp;|&nbsp; RMSE = {rmse_obj:.6f}</span>
#   </div>
#   <div class="grid">
#     <div class="card"><h3>Fringe Image (input)</h3>
#       <img src="data:image/png;base64,{fringe_b64}" alt="fringe"></div>
#     <div class="card"><h3>GT Depth</h3>
#       <img src="data:image/png;base64,{gt_b64}" alt="gt">
#       <div class="stats">min={gt_np.min():.4f} &nbsp; max={gt_np.max():.4f}<br>
#         mean={gt_np.mean():.4f} &nbsp; std={gt_np.std():.4f}</div></div>
#     <div class="card"><h3>Predicted Depth</h3>
#       <img src="data:image/png;base64,{pred_b64}" alt="pred">
#       <div class="stats">min={pred_np.min():.4f} &nbsp; max={pred_np.max():.4f}<br>
#         mean={pred_np.mean():.4f} &nbsp; std={pred_np.std():.4f}</div></div>
#     <div class="card"><h3>Absolute Error Map (object region)</h3>
#       <img src="data:image/png;base64,{err_b64}" alt="err">
#       <div class="stats">MAE={mae_obj:.4f} &nbsp; RMSE={rmse_obj:.4f}<br>
#         max_err={max_err:.4f}</div></div>
#     {mask_card}
#   </div>
# </body></html>"""

#     with open(save_path, "w") as f:
#         f.write(html)
#     print(f"HTML saved -> {save_path}")


# # =============================================================================
# # Main
# # =============================================================================
# def main():
#     parser = argparse.ArgumentParser(
#         description="Single-sample inference + object-only error + visualisation"
#     )
#     parser.add_argument("--image",   "-i", required=True, help="Path to input fringe image")
#     parser.add_argument("--depth",   "-d", required=True, help="Path to GT depth file (.npy)")
#     parser.add_argument("--weights", "-w", required=True, help="Path to pretrained weights (.pth)")
#     parser.add_argument("--config",  "-c", required=True, help="Path to YAML config")
#     parser.add_argument("--output",  "-o", default=None, help="Output directory")
#     args = parser.parse_args()

#     # -- config ---------------------------------------------------------------
#     cfg          = OmegaConf.load(args.config)
#     h, w         = cfg.ds.height, cfg.ds.width
#     network_name = cfg.network
#     device       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#     print(f"Device      : {device}")
#     print(f"Network     : {network_name}  |  target size: {h}x{w}")
#     print(f"Mask method : Otsu on raw depth (largest component, auto-invert)")

#     # -- output paths ---------------------------------------------------------
#     out_dir   = args.output if args.output else str(Path(args.image).parent)
#     os.makedirs(out_dir, exist_ok=True)
#     stem      = Path(args.image).stem
#     html_path = os.path.join(out_dir, f"{network_name}_{stem}_result.html")
#     png_path  = os.path.join(out_dir, f"{network_name}_{stem}_result.png")

#     # -- model ----------------------------------------------------------------
#     model = fpp_networks[network_name](**dict(cfg.get("N_kwargs", {})))
#     state_dict = torch.load(args.weights, map_location=device)
#     if any(k.startswith("module.") for k in state_dict):
#         state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
#     model.load_state_dict(state_dict, strict=False)
#     model.to(device).eval()
#     print(f"Weights     : {args.weights}")

#     # -- pre-process ----------------------------------------------------------
#     img_tensor   = preprocess_image(args.image, h, w).to(device)
#     depth_tensor = preprocess_depth(args.depth, h, w).to(device)

#     # -- inference ------------------------------------------------------------
#     with torch.no_grad():
#         raw  = model(img_tensor)
#         pred = raw[0] if isinstance(raw, (list, tuple)) else raw

#     pred_np   = pred.squeeze().cpu().float().numpy()
#     gt_np     = depth_tensor.squeeze().cpu().float().numpy()
#     fringe_np = img_tensor.squeeze().cpu().float().numpy()

#     # -- scale pred to GT range -----------------------------------------------
#     pred_np = (pred_np - pred_np.min()) / max(pred_np.max() - pred_np.min(), 1e-6)
#     pred_np = pred_np * (gt_np.max() - gt_np.min()) + gt_np.min()

#     # -- object mask ----------------------------------------------------------
#     obj_mask = create_object_mask(args.depth, h, w)
#     n_obj    = int(obj_mask.sum())
#     n_total  = obj_mask.size

#     # -- metrics --------------------------------------------------------------
#     mae_full, rmse_full = compute_metrics(pred_np, gt_np)
#     mae_obj,  rmse_obj  = compute_metrics(pred_np, gt_np, mask=obj_mask)

#     print("\n" + "-" * 58)
#     print(f"  [Full image]   MAE = {mae_full:.6f}   RMSE = {rmse_full:.6f}")
#     print(f"  [Object only]  MAE = {mae_obj:.6f}   RMSE = {rmse_obj:.6f}")
#     print(f"  Object pixels  : {n_obj:,} / {n_total:,}  ({100*n_obj/n_total:.1f}%)")
#     print("-" * 58)

#     # -- save -----------------------------------------------------------------
#     title = f"{network_name} | {stem}"
#     save_html_visualisation(
#         fringe_np, gt_np, pred_np,
#         mae_full, rmse_full, mae_obj, rmse_obj,
#         title, html_path, obj_mask=obj_mask,
#     )
#     save_png_summary(
#         fringe_np, gt_np, pred_np,
#         mae_full, rmse_full, mae_obj, rmse_obj,
#         png_path, network_name=network_name, obj_mask=obj_mask,
#     )


# if __name__ == "__main__":
#     main()

import argparse
import base64
import os
import sys
from typing import Optional, Tuple
import cv2
import numpy as np
import torch
import torchvision.transforms as T
from omegaconf import OmegaConf
from pathlib import Path

# -- allow imports from the project root --------------------------------------
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from Networks import fpp_networks


# =============================================================================
# Pre-processing  (must exactly mirror training)
# =============================================================================
def preprocess_image(img_path: str, h: int, w: int) -> torch.Tensor:
    """Load a fringe image and return a (1, 1, H, W) float tensor."""
    img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")
    img = img.astype(np.float32)
    if img.ndim == 3:
        img = img.mean(axis=2)
    img = img[None, :, :]
    tf = T.Compose([
        T.Lambda(lambda x: torch.from_numpy(x).float()),
        T.Resize((h, w), antialias=True),
    ])
    return tf(img).unsqueeze(0)


def preprocess_depth(depth_path: str, h: int, w: int) -> torch.Tensor:
    """
    Load a .npy depth map and apply the same double-inversion used in
    PhaseDepthDataset.__getitem__:
    """
    depth = np.load(depth_path).astype(np.float32)
    if depth.ndim == 3:
        depth = depth[0]
    depth = depth[None, :, :]
    tf = T.Compose([
        T.Lambda(lambda x: torch.from_numpy(x).float()),
        T.Lambda(lambda x: x.max() - x + x.min()),
        T.Resize((h, w), antialias=True),
    ])
    d1 = tf(depth)
    d2 = d1.max() - d1
    return d2.unsqueeze(0)


# =============================================================================
# Object mask  (derived from RAW depth before any transforms)
# =============================================================================
def create_object_mask(
    depth_path: str,
    target_h: int,
    target_w: int,
) -> np.ndarray:
    raw = np.load(depth_path).astype(np.float32)
    if raw.ndim == 3:
        raw = raw[0]

    lo, hi = raw.min(), raw.max()
    norm = ((raw - lo) / max(hi - lo, 1e-6) * 255).astype(np.uint8)

    _, mask_u8 = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    if mask_u8.mean() > 127:
        mask_u8 = 255 - mask_u8

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask_u8, connectivity=8
    )
    if n_labels > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask_u8 = np.where(labels == largest, np.uint8(255), np.uint8(0))

    mask_resized = cv2.resize(mask_u8, (target_w, target_h),
                              interpolation=cv2.INTER_NEAREST)
    return mask_resized > 0


# =============================================================================
# Metrics
# =============================================================================
def compute_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    if mask is not None:
        pred = pred[mask]
        gt   = gt[mask]
    diff = pred.ravel() - gt.ravel()
    mae  = float(np.abs(diff).mean())
    rmse = float(np.sqrt((diff ** 2).mean()))
    return mae, rmse


# =============================================================================
# Visualisation helpers  (shared by PNG and HTML)
# =============================================================================
def _normalise_uint8(arr: np.ndarray) -> np.ndarray:
    lo, hi = arr.min(), arr.max()
    return ((arr - lo) / max(hi - lo, 1e-6) * 255).astype(np.uint8)


def _array_to_colormap_b64(arr: np.ndarray, cmap_name: str = "turbo") -> str:
    cmap_codes = {
        "turbo": cv2.COLORMAP_TURBO,
        "jet":   cv2.COLORMAP_JET,
        "hot":   cv2.COLORMAP_HOT,
    }
    coloured = cv2.applyColorMap(
        _normalise_uint8(arr), cmap_codes.get(cmap_name, cv2.COLORMAP_TURBO)
    )
    _, buf = cv2.imencode(".png", coloured)
    return base64.b64encode(buf.tobytes()).decode()


def _grey_to_b64(arr: np.ndarray) -> str:
    _, buf = cv2.imencode(".png", _normalise_uint8(arr))
    return base64.b64encode(buf.tobytes()).decode()


def _mask_to_b64(mask: np.ndarray) -> str:
    _, buf = cv2.imencode(".png", mask.astype(np.uint8) * 255)
    return base64.b64encode(buf.tobytes()).decode()


# =============================================================================
# PNG-specific helpers
# =============================================================================
def _to_colormap_uint8(arr: np.ndarray, cmap: int = cv2.COLORMAP_TURBO) -> np.ndarray:
    return cv2.applyColorMap(_normalise_uint8(arr), cmap)


def _to_grey_bgr(arr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(_normalise_uint8(arr), cv2.COLOR_GRAY2BGR)


def _make_colorbar(
    height: int,
    cmap: int       = cv2.COLORMAP_TURBO,
    val_min: float  = 0.0,
    val_max: float  = 1.0,
    bar_w: int      = 22,       # ← narrower strip
    label_w: int    = 80,       # ← shorter label area
    n_ticks: int    = 6,        # ← fewer ticks for compact look
    font_scale: float = 0.55,   # ← smaller font
    thickness: int    = 1,
) -> np.ndarray:
    """Compact colorbar with integer tick labels."""
    total_w = bar_w + label_w + 6
    canvas  = np.zeros((height, total_w, 3), dtype=np.uint8)

    # Colour gradient strip (bottom = min, top = max)
    gradient = np.linspace(0, 255, height, dtype=np.uint8).reshape(height, 1)
    strip    = cv2.applyColorMap(gradient, cmap)
    strip    = cv2.resize(strip, (bar_w, height))
    canvas[:, :bar_w] = strip

    # Thin border around strip
    cv2.rectangle(canvas, (0, 0), (bar_w - 1, height - 1), (200, 200, 200), 1)

    for i in range(n_ticks):
        t   = i / (n_ticks - 1)
        # ── INTEGER label ──────────────────────────────────────────
        val = int(round(val_min + t * (val_max - val_min)))
        y   = height - 1 - int(t * (height - 1))
        y   = int(np.clip(y, 8, height - 8))

        # Short tick mark
        cv2.line(canvas, (bar_w, y), (bar_w + 5, y), (200, 200, 200), 1)

        label   = str(val)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                      font_scale, thickness)
        lx = bar_w + 8
        ly = int(np.clip(y + th // 2, th + 2, height - 2))

        # Tiny dark background for readability
        cv2.rectangle(canvas,
                      (lx - 1, ly - th - 2),
                      (lx + tw + 2, ly + 2),
                      (0, 0, 0), -1)
        cv2.putText(canvas, label, (lx, ly),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    (255, 255, 255), thickness, cv2.LINE_AA)

    return canvas


def _add_colorbar(
    panel: np.ndarray,
    cmap: int,
    val_min: float,
    val_max: float,
    bar_w: int    = 22,
    label_w: int  = 80,
    font_scale: float = 0.55,
) -> np.ndarray:
    """Attach a compact colorbar to the right of a panel."""
    cb = _make_colorbar(panel.shape[0], cmap=cmap,
                        val_min=val_min, val_max=val_max,
                        bar_w=bar_w, label_w=label_w, font_scale=font_scale)
    return np.hstack([panel, cb])


def _add_label_block(
    img: np.ndarray,
    lines: list,
    font_scale: float = 0.9,
    thickness: int    = 1,
    pad: int          = 10,
) -> np.ndarray:
    """Semi-transparent label overlay at the bottom of a panel."""
    out  = img.copy()
    h, w = out.shape[:2]
    lh   = int(cv2.getTextSize("A", cv2.FONT_HERSHEY_SIMPLEX,
                                font_scale, thickness)[0][1] * 2.5)
    box_h = lh * len(lines) + pad * 2

    overlay = out.copy()
    cv2.rectangle(overlay, (0, h - box_h), (w, h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.78, out, 0.22, 0, out)

    for i, text in enumerate(lines):
        y = h - box_h + pad + (i + 1) * lh - 4
        cv2.putText(out, text, (pad + 2, y + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    (0, 0, 0), thickness + 2, cv2.LINE_AA)
        cv2.putText(out, text, (pad, y),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    (230, 230, 230), thickness, cv2.LINE_AA)
    return out


def _add_top_minmax(
    img: np.ndarray,
    val_min: float,
    val_max: float,
    font_scale: float = 0.75,
    thickness: int    = 1,
    bar_h: int        = 36,
) -> np.ndarray:
    """
    Prepend a dark banner above the panel showing  min=…  max=…  in integers.
    """
    h, w = img.shape[:2]
    banner = np.full((bar_h, w, 3), 30, dtype=np.uint8)

    # ── INTEGER min / max ──────────────────────────────────────────
    text = f"min={int(round(val_min))}   max={int(round(val_max))}"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX,
                                  font_scale, thickness)
    tx = max((w - tw) // 2, 4)
    ty = (bar_h + th) // 2

    # Shadow then bright text
    cv2.putText(banner, text, (tx + 1, ty + 1),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(banner, text, (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                (180, 230, 255), thickness, cv2.LINE_AA)

    return np.vstack([banner, img])


# =============================================================================
# PNG summary  — 2×3 Grid layout, wider gaps, min/max above each panel
# =============================================================================
def save_png_summary(
    fringe_np: np.ndarray,
    gt_np: np.ndarray,
    pred_np: np.ndarray,
    mae_full: float,
    rmse_full: float,
    mae_obj: float,
    rmse_obj: float,
    save_path: str,
    network_name: str = "",
    obj_mask: Optional[np.ndarray] = None,
    panel_w: int = 900,
    GAP: int     = 18,          # ← gap between panels (pixels)
) -> None:

    # Preserve true aspect ratio
    orig_h, orig_w = fringe_np.shape
    panel_h = int(orig_h * (panel_w / float(orig_w)))

    BAR_W   = 22
    LABEL_W = 80
    CB_W    = BAR_W + LABEL_W + 6
    FONT_SC = 0.55

    def _rsz(bgr):
        return cv2.resize(bgr, (panel_w, panel_h), interpolation=cv2.INTER_LINEAR)

    err_np = np.abs(pred_np - gt_np)
    err_display = err_np.copy()
    if obj_mask is not None:
        err_display[~obj_mask] = 0.0
    err_region = err_np[obj_mask] if obj_mask is not None else err_np
    err_max    = float(err_region.max())

    panel_total_w = panel_w + CB_W   # width of one cell (image + colorbar)

    # ------------------------------------------------------------------
    # Helper: build a fully decorated panel
    #   - resize → colorize
    #   - add top min/max banner
    #   - add bottom label overlay
    #   - attach colorbar  (or blank spacer for greyscale panels)
    # ------------------------------------------------------------------
    def _build(bgr_rsz, arr, cmap, label_lines, use_colorbar=True):
        p = _add_top_minmax(bgr_rsz, arr.min(), arr.max())
        p = _add_label_block(p, label_lines, font_scale=0.9, thickness=1)
        if use_colorbar:
            p = _add_colorbar(p, cmap, arr.min(), arr.max(),
                              BAR_W, LABEL_W, FONT_SC)
        else:
            p = np.hstack([p, np.zeros((p.shape[0], CB_W, 3), np.uint8)])
        return p

    # 1. Fringe (greyscale — no colorbar needed)
    p_fringe = _build(
        _rsz(_to_grey_bgr(fringe_np)), fringe_np,
        cv2.COLORMAP_TURBO,
        ["Fringe (input)"],
        use_colorbar=False,
    )

    # 2. GT depth
    p_gt = _build(
        _rsz(_to_colormap_uint8(gt_np, cv2.COLORMAP_TURBO)), gt_np,
        cv2.COLORMAP_TURBO,
        ["GT Depth"],
    )

    # 3. Predicted depth
    p_pred = _build(
        _rsz(_to_colormap_uint8(pred_np, cv2.COLORMAP_TURBO)), pred_np,
        cv2.COLORMAP_TURBO,
        ["Predicted Depth"],
    )

    # 4. Error map
    err_label = "Abs Error (obj)" if obj_mask is not None else "Abs Error"
    p_err_img = _rsz(_to_colormap_uint8(err_display, cv2.COLORMAP_HOT))
    p_err = _add_top_minmax(p_err_img, 0.0, err_max)
    p_err = _add_label_block(p_err, [
        err_label,
        f"MAE={mae_obj:.4f}  RMSE={rmse_obj:.4f}",
    ], font_scale=0.9, thickness=1)
    p_err = _add_colorbar(p_err, cv2.COLORMAP_HOT, 0.0, err_max,
                          BAR_W, LABEL_W, FONT_SC)

    panels = [p_fringe, p_gt, p_pred, p_err]

    # 5. Mask
    if obj_mask is not None:
        n_obj = int(obj_mask.sum())
        pct   = 100.0 * n_obj / obj_mask.size
        mask_bgr = _rsz(cv2.cvtColor(obj_mask.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR))
        p_mask = _add_top_minmax(mask_bgr, 0.0, 1.0)
        p_mask = _add_label_block(p_mask, [
            "Object Mask",
            f"{n_obj:,} px  ({pct:.1f}%)",
        ], font_scale=0.9, thickness=1)
        p_mask = np.hstack([p_mask, np.zeros((p_mask.shape[0], CB_W, 3), np.uint8)])
        panels.append(p_mask)

    # ------------------------------------------------------------------
    # Normalise panel heights within each row (top banner + label height
    # may differ slightly; pad to the tallest in the row).
    # ------------------------------------------------------------------
    def _pad_height(panel, target_h):
        diff = target_h - panel.shape[0]
        if diff > 0:
            pad = np.zeros((diff, panel.shape[1], 3), dtype=np.uint8)
            return np.vstack([panel, pad])
        return panel

    # Pad to 6 cells
    cell_w = panel_total_w
    blank_h = panels[0].shape[0]
    blank   = np.zeros((blank_h, cell_w, 3), dtype=np.uint8)
    while len(panels) < 6:
        panels.append(blank)

    # Row 1
    row1_h = max(p.shape[0] for p in panels[:3])
    row1_cells = [_pad_height(p, row1_h) for p in panels[:3]]
    # Row 2
    row2_h = max(p.shape[0] for p in panels[3:6])
    row2_cells = [_pad_height(p, row2_h) for p in panels[3:6]]

    # Insert gap columns between the 3 cells in each row
    gap_col_r1 = np.zeros((row1_h, GAP, 3), dtype=np.uint8)
    gap_col_r2 = np.zeros((row2_h, GAP, 3), dtype=np.uint8)

    row1 = np.hstack([
        row1_cells[0], gap_col_r1,
        row1_cells[1], gap_col_r1,
        row1_cells[2],
    ])
    row2 = np.hstack([
        row2_cells[0], gap_col_r2,
        row2_cells[1], gap_col_r2,
        row2_cells[2],
    ])

    # Vertical gap between the two rows
    total_w   = row1.shape[1]
    gap_row   = np.zeros((GAP * 2, total_w, 3), dtype=np.uint8)

    grid = np.vstack([row1, gap_row, row2])

    # ------------------------------------------------------------------
    # Title bar
    # ------------------------------------------------------------------
    title_h   = 110
    title_bar = np.full((title_h, total_w, 3), 22, dtype=np.uint8)

    fs, thk = 1.4, 2
    txt1 = f"{network_name}   |   Full image  MAE={mae_full:.4f}   RMSE={rmse_full:.4f}"
    cv2.putText(title_bar, txt1, (20, 48),
                cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), thk + 4, cv2.LINE_AA)
    cv2.putText(title_bar, txt1, (20, 48),
                cv2.FONT_HERSHEY_SIMPLEX, fs, (160, 210, 255), thk, cv2.LINE_AA)

    txt2 = f"{'':>{len(network_name)}}          Obj only   MAE={mae_obj:.4f}   RMSE={rmse_obj:.4f}"
    cv2.putText(title_bar, txt2, (20, 96),
                cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), thk + 4, cv2.LINE_AA)
    cv2.putText(title_bar, txt2, (20, 96),
                cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 200, 100), thk, cv2.LINE_AA)

    canvas = np.vstack([title_bar, grid])
    cv2.imwrite(save_path, canvas)
    print(f"PNG  saved -> {save_path}")
    print(f"Output size: {canvas.shape[1]} x {canvas.shape[0]} px")


# =============================================================================
# HTML report
# =============================================================================
def save_html_visualisation(
    fringe_np: np.ndarray, gt_np: np.ndarray, pred_np: np.ndarray,
    mae_full: float, rmse_full: float, mae_obj: float, rmse_obj: float,
    title: str, save_path: str, obj_mask: Optional[np.ndarray] = None,
) -> None:

    fringe_b64 = _grey_to_b64(fringe_np)
    gt_b64     = _array_to_colormap_b64(gt_np)
    pred_b64   = _array_to_colormap_b64(pred_np)

    err_np = np.abs(pred_np - gt_np)
    if obj_mask is not None:
        err_obj_np = err_np.copy()
        err_obj_np[~obj_mask] = 0.0
        err_b64 = _array_to_colormap_b64(err_obj_np, "hot")
    else:
        err_b64 = _array_to_colormap_b64(err_np, "hot")

    mask_card = ""
    if obj_mask is not None:
        n_obj, n_total = int(obj_mask.sum()), obj_mask.size
        pct = 100.0 * n_obj / n_total
        mask_card = f"""
    <div class="card">
      <h3>Object Mask</h3>
      <div class="minmax">min=0 &nbsp; max=1</div>
      <img src="data:image/png;base64,{_mask_to_b64(obj_mask)}" alt="mask">
      <div class="stats">Object pixels: {n_obj:,} / {n_total:,} ({pct:.1f}%)</div>
    </div>"""

    cols = 5 if obj_mask is not None else 4
    max_err = err_np[obj_mask].max() if obj_mask is not None else err_np.max()

    html = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8"><title>{title}</title>
  <style>
    body  {{ font-family:Arial,sans-serif; background:#1a1a2e; color:#eee;
             margin:0; padding:20px; }}
    h1    {{ text-align:center; font-size:1.4rem; margin-bottom:6px; }}
    .met  {{ text-align:center; font-size:1rem; margin-bottom:20px;
             color:#a0cfff; line-height:1.9; }}
    .met .lbl {{ color:#8ecfff; font-weight:bold; }}
    .met .obj {{ color:#ffcc66; }}
    .grid {{ display:grid; grid-template-columns:repeat({cols},1fr);
             gap:20px; }}          /* ← increased gap */
    .card {{ background:#16213e; border-radius:8px; padding:10px;
             box-shadow:0 2px 8px #0008; }}
    .card h3   {{ margin:0 0 4px; font-size:.9rem; color:#8ecfff; }}
    .minmax    {{ font-size:.78rem; color:#b0e0ff; margin-bottom:6px;
                  font-weight:bold; }}   /* ← min/max above image */
    .card img  {{ width:100%; border-radius:4px; display:block; }}
    .stats     {{ margin-top:8px; font-size:.75rem; color:#aaa; }}
  </style>
</head>
<body>
  <h1>{title}</h1>
  <div class="met">
    <span class="lbl">Full image</span> &mdash;
    MAE = {mae_full:.6f} &nbsp;|&nbsp; RMSE = {rmse_full:.6f}<br>
    <span class="lbl obj">Object only</span> &mdash;
    <span class="obj">MAE = {mae_obj:.6f} &nbsp;|&nbsp; RMSE = {rmse_obj:.6f}</span>
  </div>
  <div class="grid">
    <div class="card">
      <h3>Fringe Image (input)</h3>
      <div class="minmax">min={int(round(fringe_np.min()))} &nbsp; max={int(round(fringe_np.max()))}</div>
      <img src="data:image/png;base64,{fringe_b64}" alt="fringe">
    </div>
    <div class="card">
      <h3>GT Depth</h3>
      <div class="minmax">min={int(round(gt_np.min()))} &nbsp; max={int(round(gt_np.max()))}</div>
      <img src="data:image/png;base64,{gt_b64}" alt="gt">
      <div class="stats">mean={gt_np.mean():.4f} &nbsp; std={gt_np.std():.4f}</div>
    </div>
    <div class="card">
      <h3>Predicted Depth</h3>
      <div class="minmax">min={int(round(pred_np.min()))} &nbsp; max={int(round(pred_np.max()))}</div>
      <img src="data:image/png;base64,{pred_b64}" alt="pred">
      <div class="stats">mean={pred_np.mean():.4f} &nbsp; std={pred_np.std():.4f}</div>
    </div>
    <div class="card">
      <h3>Absolute Error Map (object region)</h3>
      <div class="minmax">min=0 &nbsp; max={int(round(max_err))}</div>
      <img src="data:image/png;base64,{err_b64}" alt="err">
      <div class="stats">MAE={mae_obj:.4f} &nbsp; RMSE={rmse_obj:.4f}<br>
        max_err={int(round(max_err))}</div>
    </div>
    {mask_card}
  </div>
</body></html>"""

    with open(save_path, "w") as f:
        f.write(html)
    print(f"HTML saved -> {save_path}")


# =============================================================================
# Main
# =============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Single-sample inference + object-only error + visualisation"
    )
    parser.add_argument("--image",   "-i", required=True, help="Path to input fringe image")
    parser.add_argument("--depth",   "-d", required=True, help="Path to GT depth file (.npy)")
    parser.add_argument("--weights", "-w", required=True, help="Path to pretrained weights (.pth)")
    parser.add_argument("--config",  "-c", required=True, help="Path to YAML config")
    parser.add_argument("--output",  "-o", default=None, help="Output directory")
    args = parser.parse_args()

    # -- config ---------------------------------------------------------------
    cfg          = OmegaConf.load(args.config)
    h, w         = cfg.ds.height, cfg.ds.width
    network_name = cfg.network
    device       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Device      : {device}")
    print(f"Network     : {network_name}  |  target size: {h}x{w}")
    print(f"Mask method : Otsu on raw depth (largest component, auto-invert)")

    # -- output paths ---------------------------------------------------------
    out_dir   = args.output if args.output else str(Path(args.image).parent)
    os.makedirs(out_dir, exist_ok=True)
    stem      = Path(args.image).stem
    html_path = os.path.join(out_dir, f"{network_name}_{stem}_result.html")
    png_path  = os.path.join(out_dir, f"{network_name}_{stem}_result.png")

    # -- model ----------------------------------------------------------------
    model = fpp_networks[network_name](**dict(cfg.get("N_kwargs", {})))
    state_dict = torch.load(args.weights, map_location=device)
    if any(k.startswith("module.") for k in state_dict):
        state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=False)
    model.to(device).eval()
    print(f"Weights     : {args.weights}")

    # -- pre-process ----------------------------------------------------------
    img_tensor   = preprocess_image(args.image, h, w).to(device)
    depth_tensor = preprocess_depth(args.depth, h, w).to(device)

    # -- inference ------------------------------------------------------------
    with torch.no_grad():
        raw  = model(img_tensor)
        pred = raw[0] if isinstance(raw, (list, tuple)) else raw

    pred_np   = pred.squeeze().cpu().float().numpy()
    # pred_np   = pred_np.max() - pred_np
    gt_np     = depth_tensor.squeeze().cpu().float().numpy()
    fringe_np = img_tensor.squeeze().cpu().float().numpy()

    # -- scale pred to GT range -----------------------------------------------
    pred_np = (pred_np - pred_np.min()) / max(pred_np.max() - pred_np.min(), 1e-6)
    pred_np = pred_np * (gt_np.max() - gt_np.min()) + gt_np.min()

    # -- object mask ----------------------------------------------------------
    obj_mask = create_object_mask(args.depth, h, w)
    n_obj    = int(obj_mask.sum())
    n_total  = obj_mask.size

    # -- metrics --------------------------------------------------------------
    mae_full, rmse_full = compute_metrics(pred_np, gt_np)
    mae_obj,  rmse_obj  = compute_metrics(pred_np, gt_np, mask=obj_mask)

    print("\n" + "-" * 58)
    print(f"  [Full image]   MAE = {mae_full:.6f}   RMSE = {rmse_full:.6f}")
    print(f"  [Object only]  MAE = {mae_obj:.6f}   RMSE = {rmse_obj:.6f}")
    print(f"  Object pixels  : {n_obj:,} / {n_total:,}  ({100*n_obj/n_total:.1f}%)")
    print("-" * 58)

    # -- save -----------------------------------------------------------------
    title = f"{network_name} | {stem}"
    save_html_visualisation(
        fringe_np, gt_np, pred_np,
        mae_full, rmse_full, mae_obj, rmse_obj,
        title, html_path, obj_mask=obj_mask,
    )
    save_png_summary(
        fringe_np, gt_np, pred_np,
        mae_full, rmse_full, mae_obj, rmse_obj,
        png_path, network_name=network_name, obj_mask=obj_mask,
    )


if __name__ == "__main__":
    main()