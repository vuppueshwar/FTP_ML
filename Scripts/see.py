# import os
# import torch
# import numpy as np
# import sys
# sys.path.append("/mnt/DATA/EE24M308/Desktop/code/IIT_TP/")


# # Import your existing modules
# from Networks import fpp_networks
# from Utils.FPP_Dataset import fppDataset
# import torchvision.transforms as transforms
# from Utils.visualize import comparison

# def load_model(model_path, network_name, network_kwargs):
#     """Load model on CPU first"""
#     model = fpp_networks[network_name](**network_kwargs)
#     state_dict = torch.load(model_path, map_location="cpu", weights_only=False)
#     model.load_state_dict(state_dict, strict=True)
#     model.eval()
#     return model

# def create_comparison_visualizations():
    
#     device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
#     # Model configurations
#     models_config = {
#         "TransUNet": {
#             "path": "Logs/rFPP60/TransUNetFPP/exp_Trasn_2/best.pt",
#             "network": "TransUNetFPP",  
#             "kwargs": {}  
#         },
#         "unetpp": {
#             "path": "Logs/rFPP60/UNetPlusPlus/exp_Unetpp_1/best.pt",
#             "network": "UNetPlusPlus",
#             "kwargs": {}
#         },
#         "small_unetpp": {
#             "path": "Logs/rFPP60/small_unetpp/exp_1_small_Unetpp_eshwar/best.pt",
#             "network": "small_unetpp",
#             "kwargs": {}
#         }
#     }
    
#     # Dataset configuration 
#     data_path = "/mnt/DATA/EE24M308/Desktop/FPP/output/"
#     height, width = 448, 448
    
#     # Data transforms
#     img_transform = transforms.Compose([
#         transforms.Lambda(lambda x: torch.from_numpy(np.array(x)).to(torch.float32)),
#         transforms.CenterCrop(size=(height, width)),
#         transforms.Lambda(lambda x: x / 255.0)
#     ])
    
#     depth_transform = transforms.Compose([
#         transforms.Lambda(lambda x: torch.from_numpy(np.array(x)).to(torch.float32)),
#         transforms.CenterCrop(size=(height, width)),
#         # transforms.Lambda(lambda x: (x - x.min()) / (x.max() - x.min() + 1e-8))
#     ])

#     # Create visual dataset
#     visual_dataset = fppDataset(
#         mode="visual",
#         base_path="/mnt/DATA/EE24M308/Desktop/FPP/output/",
#         freqs=[60.0], 
#         phases=[0],   
#         material="metallic",
#         angle=12, 
#         height=height,
#         width=width,
#         img_transform=img_transform,
#         depth_transform=depth_transform,
#         preload_all=False,
#     )

#     print(f"Visual dataset size: {len(visual_dataset)} samples")
    
#     models = {}
#     for name, config in models_config.items():
#         print(f"Loading {name}...")
#         models[name] = load_model(
#             config["path"], 
#             config["network"], 
#             config["kwargs"]
#         )
    
#     # Create output directory
#     os.makedirs("model_comparisons", exist_ok=True)
    
#     # Process each sample in visual dataset
#     for idx in range(min(5, len(visual_dataset))):  # Process first 5 samples
#         print(f"Processing sample {idx + 1}...")
        
#         # Get input and ground truth
#         fringe_input, gt_depth = visual_dataset[idx]
        
#         # Add batch dimension and move to device
#         fringe_batch = fringe_input.unsqueeze(0).to(device)
        
#         # Run inference with all models
#         pred_depth_dict = {}
        
#         with torch.no_grad():
#             for name, model in models.items():
#                 # Move model to GPU just for inference
#                 model = model.to(device)
#                 pred = model(fringe_batch)
#                 if pred.dim() == 4 and pred.size(1) == 1:
#                     pred = pred.squeeze(1)
#                 pred_np = pred.squeeze(0).cpu().numpy()
#                 pred_depth_dict[name] = pred_np
#                 # Move model back to CPU
#                 model = model.cpu()
#                 # Clear GPU cache
#                 if torch.cuda.is_available():
#                     torch.cuda.empty_cache()
        
#         # Convert inputs to numpy
#         fringe_np = fringe_input.squeeze(0).cpu().numpy()
#         gt_np = gt_depth.squeeze(0).cpu().numpy()
#         # print(f"Ground truth depth shape: {gt_np.shape}")
#         # print(f"fringe input shape: {fringe_np.shape}")
        
#         # Create comparison plot
#         save_path = f"model_comparisons/comparison_sample_{idx}.html"
#         comparison(
#             fringe_img=fringe_np,
#             gt_depth=gt_np,
#             pred_depth_dict=pred_depth_dict,
#             save_path=save_path,
#              show_contours=False,
#            show_spikes=False
#         )
#         # comp_hist2(
#         #     fringe_img=fringe_np,
#         #     gt_depth=gt_np,
#         #     pred_depth_dict=pred_depth_dict,
#         #     save_path=save_path,
#         #     show_contours=False,
#         #     show_spikes=False
#         # )
        
#         print(f"Saved comparison plot: {save_path}")

# if __name__ == "__main__":
#     create_comparison_visualizations()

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
#       [--output    ./result.html]     # optional; defaults to same dir as image
#       [--mask-method  threshold]      # "threshold" (default) or "otsu"
#       [--threshold    0.01]           # used only with mask-method=threshold

# What it does
# ------------
#   1. Loads and pre-processes the image and depth the same way as training.
#   2. Runs a forward pass through the loaded model.
#   3. Prints MAE and RMSE on the full image AND on the object region only.
#   4. Saves an interactive HTML visualisation:
#        fringe | GT depth | predicted depth | absolute-error map | object mask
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

# # ── allow imports from the project root ──────────────────────────────────────
# sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
# from Networks import fpp_networks


# # ─────────────────────────────────────────────────────────────────────────────
# # Pre-processing  (must exactly mirror training)
# # ─────────────────────────────────────────────────────────────────────────────
# def preprocess_image(img_path: str, h: int, w: int) -> torch.Tensor:
#     """Load a .tif fringe image and return a (1, 1, H, W) float tensor."""
#     img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
#     if img is None:
#         raise FileNotFoundError(f"Cannot read image: {img_path}")
#     img = img.astype(np.float32)
#     if img.ndim == 3:                 # RGB/RGBA → grayscale
#         img = img.mean(axis=2)
#     img = img[None, :, :]             # (1, H, W)

#     tf = T.Compose([
#         T.Lambda(lambda x: torch.from_numpy(x).float()),
#         T.Resize((h, w), antialias=True),
#     ])
#     return tf(img).unsqueeze(0)       # (1, 1, H, W)


# def preprocess_depth(depth_path: str, h: int, w: int) -> torch.Tensor:
#     """
#     Load a .npy depth map and apply the same double-inversion used in
#     PhaseDepthDataset.__getitem__:

#         step-1 (depth_transform) : d1 = d.max() - d + d.min()   (invert)
#         step-2 (__getitem__)     : d2 = d1.max() - d1

#     Net result: d2 = d - d.min()   (depth shifted so minimum = 0)
#     """
#     depth = np.load(depth_path).astype(np.float32)
#     if depth.ndim == 3:
#         depth = depth[0]              # (H, W)
#     depth = depth[None, :, :]         # (1, H, W)

#     # --- step 1: depth_transform ---
#     tf = T.Compose([
#         T.Lambda(lambda x: torch.from_numpy(x).float()),
#         T.Lambda(lambda x: x.max() - x + x.min()),   # invert
#         T.Resize((h, w), antialias=True),
#     ])
#     d1 = tf(depth)                    # (1, H, W)

#     # --- step 2: __getitem__ double-inversion ---
#     d2 = d1.max() - d1                # (1, H, W)

#     return d2.unsqueeze(0)            # (1, 1, H, W)


# # ─────────────────────────────────────────────────────────────────────────────
# # Object mask
# # ─────────────────────────────────────────────────────────────────────────────
# def create_object_mask(
#     depth_path: str,
#     target_h: int,
#     target_w: int,
# ) -> np.ndarray:
#     """
#     Build a boolean (H, W) object mask from the RAW .npy depth file,
#     BEFORE any inversion / preprocessing.

#     Why raw?  After the double-inversion in preprocess_depth the background
#     lands near zero, indistinguishable from shallow object areas.
#     The raw file retains the original depth distribution where object and
#     background are clearly separated, so Otsu binarisation works cleanly.

#     Steps
#     -----
#     1. Load raw depth -> (H, W) float32.
#     2. Normalise to uint8.
#     3. Otsu threshold -> binary mask.
#     4. Keep only the largest connected component (removes stray blobs).
#     5. Resize to (target_h, target_w) with nearest-neighbour interpolation.
#     """
#     raw = np.load(depth_path).astype(np.float32)
#     if raw.ndim == 3:
#         raw = raw[0]                        # (H, W)

#     lo, hi = raw.min(), raw.max()
#     norm = ((raw - lo) / max(hi - lo, 1e-6) * 255).astype(np.uint8)

#     _, mask_u8 = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

#     # if Otsu picked the background (> 50 % of pixels are white), invert
#     if mask_u8.mean() > 127:
#         mask_u8 = 255 - mask_u8

#     # keep only the largest connected component of the object
#     n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
#     if n_labels > 1:
#         largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
#         mask_u8 = np.where(labels == largest, np.uint8(255), np.uint8(0))

#     # resize to match the preprocessed tensor size
#     mask_resized = cv2.resize(mask_u8, (target_w, target_h),
#                               interpolation=cv2.INTER_NEAREST)
#     return mask_resized > 0


# # ─────────────────────────────────────────────────────────────────────────────
# # Metrics
# # ─────────────────────────────────────────────────────────────────────────────
# def compute_metrics(
#     pred: np.ndarray,
#     gt: np.ndarray,
#     mask: Optional[np.ndarray] = None,
# ) -> Tuple[float, float]:
#     """
#     Return (MAE, RMSE).

#     If `mask` (bool H×W) is provided, only the True pixels are used.
#     Pass mask=None to evaluate on the whole image.
#     """
#     if mask is not None:
#         pred = pred[mask]
#         gt   = gt[mask]
#     diff = pred.ravel() - gt.ravel()
#     mae  = float(np.abs(diff).mean())
#     rmse = float(np.sqrt((diff ** 2).mean()))
#     return mae, rmse


# # ─────────────────────────────────────────────────────────────────────────────
# # Visualisation helpers
# # ─────────────────────────────────────────────────────────────────────────────
# def _array_to_colormap_b64(arr: np.ndarray, cmap_name: str = "turbo") -> str:
#     """Normalise arr → uint8, apply OpenCV colourmap, return base64 PNG string."""
#     lo, hi = arr.min(), arr.max()
#     norm = ((arr - lo) / max(hi - lo, 1e-6) * 255).astype(np.uint8)
#     cmap_codes = {
#         "turbo": cv2.COLORMAP_TURBO,
#         "jet":   cv2.COLORMAP_JET,
#         "hot":   cv2.COLORMAP_HOT,
#     }
#     coloured = cv2.applyColorMap(norm, cmap_codes.get(cmap_name, cv2.COLORMAP_TURBO))
#     _, buf = cv2.imencode(".png", coloured)
#     return base64.b64encode(buf.tobytes()).decode()


# def _grey_to_b64(arr: np.ndarray) -> str:
#     """Normalise a float array to uint8 greyscale and return base64 PNG."""
#     lo, hi = arr.min(), arr.max()
#     norm = ((arr - lo) / max(hi - lo, 1e-6) * 255).astype(np.uint8)
#     _, buf = cv2.imencode(".png", norm)
#     return base64.b64encode(buf.tobytes()).decode()


# def _mask_to_b64(mask: np.ndarray) -> str:
#     """Convert bool mask to a white-on-black uint8 PNG, return base64 string."""
#     mask_u8 = (mask.astype(np.uint8) * 255)
#     _, buf = cv2.imencode(".png", mask_u8)
#     return base64.b64encode(buf.tobytes()).decode()


# # ─────────────────────────────────────────────────────────────────────────────
# # PNG summary
# # ─────────────────────────────────────────────────────────────────────────────
# def _to_colormap_uint8(arr: np.ndarray, cmap: int = cv2.COLORMAP_TURBO) -> np.ndarray:
#     """Normalise float array → uint8 BGR colourmap image."""
#     lo, hi = arr.min(), arr.max()
#     norm = ((arr - lo) / max(hi - lo, 1e-6) * 255).astype(np.uint8)
#     return cv2.applyColorMap(norm, cmap)


# def _to_grey_uint8(arr: np.ndarray) -> np.ndarray:
#     """Normalise float array → uint8 greyscale BGR image."""
#     lo, hi = arr.min(), arr.max()
#     norm = ((arr - lo) / max(hi - lo, 1e-6) * 255).astype(np.uint8)
#     return cv2.cvtColor(norm, cv2.COLOR_GRAY2BGR)


# def _add_label_block(
#     img: np.ndarray,
#     lines: list,
#     font_scale: float = 0.45,
#     thickness: int = 1,
#     pad: int = 6,
# ) -> np.ndarray:
#     """
#     Draw a dark semi-transparent box at the bottom of `img` and write `lines`
#     of text inside it. Returns a copy of the image with the overlay applied.
#     """
#     out   = img.copy()
#     h, w  = out.shape[:2]
#     lh    = int(cv2.getTextSize("A", cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0][1]
#                 * 1.8)
#     box_h = lh * len(lines) + pad * 2

#     # semi-transparent dark rectangle
#     overlay = out.copy()
#     cv2.rectangle(overlay, (0, h - box_h), (w, h), (20, 20, 20), -1)
#     cv2.addWeighted(overlay, 0.7, out, 0.3, 0, out)

#     for i, text in enumerate(lines):
#         y = h - box_h + pad + (i + 1) * lh - 4
#         # shadow
#         cv2.putText(out, text, (pad + 1, y + 1),
#                     cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness + 1)
#         # text
#         cv2.putText(out, text, (pad, y),
#                     cv2.FONT_HERSHEY_SIMPLEX, font_scale, (220, 220, 220), thickness)
#     return out


# def save_png_summary(
#     fringe_np: np.ndarray,
#     gt_np: np.ndarray,
#     pred_np: np.ndarray,
#     mae_full: float,
#     rmse_full: float,
#     mae_obj: float,
#     rmse_obj: float,
#     save_path: str,
#     obj_mask: Optional[np.ndarray] = None,
#     panel_w: int = 320,
#     panel_h: int = 280,
# ) -> None:
#     """
#     Save a single side-by-side PNG with five panels:
#       fringe | GT depth | predicted depth | error map | object mask
#     Each panel has a caption block showing min/max height + MAE/RMSE where
#     relevant.
#     """
#     def _resize(bgr):
#         return cv2.resize(bgr, (panel_w, panel_h), interpolation=cv2.INTER_LINEAR)

#     err_np = np.abs(pred_np - gt_np)
#     if obj_mask is not None:
#         err_display = err_np.copy()
#         err_display[~obj_mask] = 0.0
#     else:
#         err_display = err_np

#     # ── build each panel ─────────────────────────────────────────────────────
#     p_fringe = _resize(_to_grey_uint8(fringe_np))
#     p_fringe = _add_label_block(p_fringe, ["Fringe (input)"])

#     p_gt = _resize(_to_colormap_uint8(gt_np))
#     p_gt = _add_label_block(p_gt, [
#         "GT Depth",
#         f"min={gt_np.min():.4f}  max={gt_np.max():.4f}",
#     ])

#     p_pred = _resize(_to_colormap_uint8(pred_np))
#     p_pred = _add_label_block(p_pred, [
#         "Predicted Depth",
#         f"min={pred_np.min():.4f}  max={pred_np.max():.4f}",
#     ])

#     err_region = err_np[obj_mask] if obj_mask is not None else err_np
#     p_err = _resize(_to_colormap_uint8(err_display, cv2.COLORMAP_HOT))
#     p_err = _add_label_block(p_err, [
#         "Abs Error (obj only)" if obj_mask is not None else "Abs Error",
#         f"MAE={mae_obj:.4f}  RMSE={rmse_obj:.4f}",
#         f"max_err={err_region.max():.4f}",
#     ])

#     panels = [p_fringe, p_gt, p_pred, p_err]

#     if obj_mask is not None:
#         n_obj = int(obj_mask.sum())
#         pct   = 100.0 * n_obj / obj_mask.size
#         p_mask = _resize(
#             cv2.cvtColor((obj_mask.astype(np.uint8) * 255), cv2.COLOR_GRAY2BGR)
#         )
#         p_mask = _add_label_block(p_mask, [
#             "Object Mask",
#             f"{n_obj:,} px  ({pct:.1f}%)",
#         ])
#         panels.append(p_mask)

#     # ── title bar ────────────────────────────────────────────────────────────
#     title_h = 52
#     total_w = panel_w * len(panels)
#     title_bar = np.full((title_h, total_w, 3), 25, dtype=np.uint8)

#     title_lines = [
#         f"Full image  MAE={mae_full:.4f}  RMSE={rmse_full:.4f}",
#         f"Obj only    MAE={mae_obj:.4f}   RMSE={rmse_obj:.4f}",
#     ]
#     for i, tl in enumerate(title_lines):
#         cv2.putText(title_bar, tl, (12, 18 + i * 22),
#                     cv2.FONT_HERSHEY_SIMPLEX, 0.52, (160, 210, 255), 1)

#     # ── stitch and save ──────────────────────────────────────────────────────
#     row    = np.hstack(panels)
#     canvas = np.vstack([title_bar, row])
#     cv2.imwrite(save_path, canvas)


# # ─────────────────────────────────────────────────────────────────────────────
# # HTML report
# # ─────────────────────────────────────────────────────────────────────────────
# def save_html_visualisation(
#     fringe_np: np.ndarray,    # (H, W)  float
#     gt_np: np.ndarray,        # (H, W)  float
#     pred_np: np.ndarray,      # (H, W)  float
#     mae_full: float,
#     rmse_full: float,
#     mae_obj: float,
#     rmse_obj: float,
#     title: str,
#     save_path: str,
#     obj_mask: Optional[np.ndarray] = None,   # bool (H, W)
# ) -> None:

#     fringe_b64 = _grey_to_b64(fringe_np)
#     gt_b64     = _array_to_colormap_b64(gt_np)
#     pred_b64   = _array_to_colormap_b64(pred_np)

#     # error map: zero background pixels so they render as black in "hot" cmap
#     err_np = np.abs(pred_np - gt_np)
#     if obj_mask is not None:
#         err_obj_np = err_np.copy()
#         err_obj_np[~obj_mask] = 0.0
#         err_b64 = _array_to_colormap_b64(err_obj_np, "hot")
#     else:
#         err_b64 = _array_to_colormap_b64(err_np, "hot")

#     # mask card (optional 5th panel)
#     mask_card = ""
#     if obj_mask is not None:
#         n_obj   = int(obj_mask.sum())
#         n_total = obj_mask.size
#         pct     = 100.0 * n_obj / n_total
#         mask_b64 = _mask_to_b64(obj_mask)
#         mask_card = f"""
#     <div class="card">
#       <h3>Object Mask</h3>
#       <img src="data:image/png;base64,{mask_b64}" alt="mask">
#       <div class="stats">
#         Object pixels: {n_obj:,} / {n_total:,} ({pct:.1f}%)
#       </div>
#     </div>"""

#     # grid columns: 4 if no mask, 5 if mask present
#     cols = 5 if obj_mask is not None else 4

#     html = f"""<!DOCTYPE html>
# <html>
# <head>
#   <meta charset="utf-8">
#   <title>{title}</title>
#   <style>
#     body    {{ font-family: Arial, sans-serif; background:#1a1a2e; color:#eee;
#                margin:0; padding:20px; }}
#     h1      {{ text-align:center; font-size:1.4rem; margin-bottom:6px; }}
#     .metrics {{ text-align:center; font-size:1rem; margin-bottom:20px;
#                 color:#a0cfff; line-height:1.8; }}
#     .metrics span.label  {{ color:#8ecfff; font-weight:bold; }}
#     .metrics span.obj    {{ color:#ffcc66; }}
#     .grid   {{ display:grid; grid-template-columns:repeat({cols},1fr); gap:12px; }}
#     .card   {{ background:#16213e; border-radius:8px; padding:10px;
#                box-shadow:0 2px 8px #0008; }}
#     .card h3 {{ margin:0 0 8px; font-size:.9rem; color:#8ecfff; }}
#     .card img {{ width:100%; border-radius:4px; display:block; }}
#     .stats  {{ margin-top:8px; font-size:.75rem; color:#aaa; }}
#   </style>
# </head>
# <body>
#   <h1>{title}</h1>
#   <div class="metrics">
#     <span class="label">Full image</span>
#     &nbsp;—&nbsp; MAE = {mae_full:.6f} &nbsp;|&nbsp; RMSE = {rmse_full:.6f}
#     <br>
#     <span class="label obj">Object only</span>
#     &nbsp;—&nbsp;
#     <span class="obj">MAE = {mae_obj:.6f} &nbsp;|&nbsp; RMSE = {rmse_obj:.6f}</span>
#   </div>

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
#       <h3>Absolute Error Map (object region)</h3>
#       <img src="data:image/png;base64,{err_b64}" alt="error_map">
#       <div class="stats">
#         MAE={mae_obj:.4f} &nbsp; RMSE={rmse_obj:.4f}<br>
#         max_err={err_np[obj_mask].max() if obj_mask is not None else err_np.max():.4f}
#       </div>
#     </div>
#     {mask_card}

#   </div>
# </body>
# </html>"""

#     with open(save_path, "w") as f:
#         f.write(html)


# # ─────────────────────────────────────────────────────────────────────────────
# # Main
# # ─────────────────────────────────────────────────────────────────────────────
# def main():
#     parser = argparse.ArgumentParser(
#         description="Single-sample inference + object-only error + visualisation"
#     )
#     parser.add_argument("--image",       "-i", required=True,
#                         help="Path to input fringe image (.tif)")
#     parser.add_argument("--depth",       "-d", required=True,
#                         help="Path to GT depth file (.npy)")
#     parser.add_argument("--weights",     "-w", required=True,
#                         help="Path to pretrained weights (.pth)")
#     parser.add_argument("--config",      "-c", required=True,
#                         help="Path to YAML config (network name + image size)")
#     parser.add_argument("--output",      "-o", default=None,
#                         help="Output HTML path (default: <image_dir>/<stem>_result.html)")

#     args = parser.parse_args()

#     # ── config ───────────────────────────────────────────────────────────────
#     cfg = OmegaConf.load(args.config)
#     h, w = cfg.ds.height, cfg.ds.width
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     print(f"Device      : {device}")
#     print(f"Network     : {cfg.network}  |  target size: {h}×{w}")
#     print(f"Mask method : Otsu on raw depth (largest component)")

#     # ── build & load model ───────────────────────────────────────────────────
#     model = fpp_networks[cfg.network](**dict(cfg.get("N_kwargs", {})))

#     state_dict = torch.load(args.weights, map_location=device)
#     # strip DataParallel prefix if present
#     if any(k.startswith("module.") for k in state_dict):
#         state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
#     model.load_state_dict(state_dict, strict=False)
#     model.to(device).eval()
#     print(f"Weights     : {args.weights}")

#     # ── pre-process inputs ───────────────────────────────────────────────────
#     img_tensor   = preprocess_image(args.image, h, w).to(device)   # (1,1,H,W)
#     depth_tensor = preprocess_depth(args.depth, h, w).to(device)   # (1,1,H,W)
#     print(f"Image       : {args.image}  →  tensor {tuple(img_tensor.shape)}")
#     print(f"Depth       : {args.depth}  →  tensor {tuple(depth_tensor.shape)}")

#     # ── inference ────────────────────────────────────────────────────────────
#     with torch.no_grad():
#         raw  = model(img_tensor)
#         pred = raw[0] if isinstance(raw, (list, tuple)) else raw    # (1,1,H,W)

#     # squeeze to (H, W) numpy
#     pred_np   = pred.squeeze().cpu().float().numpy()
#     # pred_np   = pred_np.max() - pred_np   # invert back to original GT range
#     gt_np     = depth_tensor.squeeze().cpu().float().numpy()
#     fringe_np = img_tensor.squeeze().cpu().float().numpy()

#     # ── scale prediction to GT depth range ───────────────────────────────────
#     pred_np = (pred_np - pred_np.min()) / max(pred_np.max() - pred_np.min(), 1e-6)
#     pred_np = pred_np * (gt_np.max() - gt_np.min()) + gt_np.min()

#     # ── object mask ──────────────────────────────────────────────────────────
#     obj_mask = create_object_mask(args.depth, h, w)
#     n_obj    = int(obj_mask.sum())
#     n_total  = obj_mask.size

#     # ── metrics ──────────────────────────────────────────────────────────────
#     mae_full,  rmse_full  = compute_metrics(pred_np, gt_np)
#     mae_obj,   rmse_obj   = compute_metrics(pred_np, gt_np, mask=obj_mask)

#     print("\n" + "─" * 56)
#     print(f"  [Full image]   MAE = {mae_full:.6f}   RMSE = {rmse_full:.6f}")
#     print(f"  [Object only]  MAE = {mae_obj:.6f}   RMSE = {rmse_obj:.6f}")
#     print(f"  Object pixels  : {n_obj:,} / {n_total:,}  ({100*n_obj/n_total:.1f}%)")
#     print("─" * 56)

#     print("\nDepth statistics — GT vs Pred (object region only):")
#     print(f"  GT   →  min={gt_np[obj_mask].min():.4f}  max={gt_np[obj_mask].max():.4f}  "
#           f"mean={gt_np[obj_mask].mean():.4f}  std={gt_np[obj_mask].std():.4f}")
#     print(f"  Pred →  min={pred_np[obj_mask].min():.4f}  max={pred_np[obj_mask].max():.4f}  "
#           f"mean={pred_np[obj_mask].mean():.4f}  std={pred_np[obj_mask].std():.4f}")

#     # ── visualise ────────────────────────────────────────────────────────────
#     if args.output is None:
#         stem = Path(args.image).stem
#         args.output = str(Path(args.image).parent / f"{stem}_result.html")

#     stem  = Path(args.image).stem
#     title = f"{cfg.network} | {stem}"

#     save_html_visualisation(
#         fringe_np, gt_np, pred_np,
#         mae_full, rmse_full,
#         mae_obj,  rmse_obj,
#         title, args.output,
#         obj_mask=obj_mask,
#     )
#     print(f"\nVisualisation saved → {args.output}")

#     png_path = str(Path(args.output).with_suffix(".png"))
#     save_png_summary(
#         fringe_np, gt_np, pred_np,
#         mae_full, rmse_full,
#         mae_obj,  rmse_obj,
#         png_path,
#         obj_mask=obj_mask,
#     )
#     print(f"PNG summary  saved → {png_path}")


# if __name__ == "__main__":
#     main()