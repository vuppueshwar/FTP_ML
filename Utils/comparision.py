#!/usr/bin/env python3
"""
multi_model_comparison.py

Load multiple trained models, run inference on one input, and produce a comparison HTML
(Top row: GT + N preds (3D surfaces). Bottom row: Fringe + N error maps (2D) with
shared Depth and Error colorbars). Saves HTML to SAVE_PATH and an error PNG.
"""
import os
import sys
from collections import OrderedDict
import numpy as np
import cv2
import torch
import torchvision.transforms as transforms
from skimage.metrics import structural_similarity as ssim
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt

# Add your project code path if needed
sys.path.append("/mnt/DATA/EE24M308/Desktop/code/IIT_TP/")

# ----------------------------------------------------------
# USER SETTINGS: change these paths to your files / weights
# ----------------------------------------------------------
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

IMAGE_PATH = "/mnt/DATA/EE24M308/Desktop/FPP/output/visual/AdiYogi_H/X_36/AdiYogi_H_X_36_m0.20_f60.0_p0_deformed.png"
DEPTH_GT_PATH = "/mnt/DATA/EE24M308/Desktop/FPP/output/visual/AdiYogi_H/X_36/AdiYogi_H_X_36_depth.exr"

# Put the weights you have for each model here (update paths)
MODEL_WEIGHTS = OrderedDict([
    ("TransUNet", "Logs/rFPP60/TransUNetFPP/exp_5/best.pt"),
    ("unetpp",    "Logs/rFPP60/UNetPlusPlus/exp_5/best.pt"),          # update paths
    ("small_unetpp", "Logs/rFPP60/small_unetpp/exp_1_small_Unetpp_eshwar/best.pt")
])

# Model key → name mapping expected to exist inside Networks.fpp_networks
# IMPORTANT: These keys MUST match exactly what's in your Networks/__init__.py fpp_networks dictionary
NETWORK_KEY_MAP = {
    "TransUNet": "TransUNetFPP",   # this maps our friendly name -> class-key in fpp_networks
    "unetpp": "UNetPlusPlus",
    "small_unetpp": "small_unetpp", # Changed to lowercase to match your fpp_networks
}

# Output files
SAVE_PATH = "/mnt/DATA/EE24M308/Pictures/Screenshots/comparison_allmodels1.html"
ERROR_PNG = "/tmp/comparison_error_map.png"

# expected input size (same as your training)
HEIGHT = 448
WIDTH = 448

# ----------------------------------------------------------
# Image / depth transforms (same conventions as your code)
# ----------------------------------------------------------
img_transform = transforms.Compose([
    transforms.Lambda(lambda x: torch.from_numpy(x).float()),
    transforms.CenterCrop((HEIGHT, WIDTH)),
    transforms.Lambda(lambda x: x / 255.0)
])

depth_transform = transforms.Compose([
    transforms.Lambda(lambda x: torch.from_numpy(np.array(x)).to(torch.float32)),
    transforms.CenterCrop((HEIGHT, WIDTH))
])

def preprocess_image_cv2(path):
    """Read image using cv2, extract single channel and return (1,1,H,W) torch tensor scaled to [0,1]."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"❌ Cannot read image → {path}")
    img = img.astype(np.float32)
    # If multi-channel, take first channel (as you did)
    if img.ndim == 3:
        img = img[:, :, 0]
    # Convert to (1,H,W)
    img = img[None, :, :]
    tensor = img_transform(img)  # returns (1,H,W) float tensor
    tensor = tensor.unsqueeze(0)  # (1,1,H,W)
    return tensor  # float32

def load_ground_truth_cv2(path):
    if (path is None) or (not os.path.exists(path)):
        print("⚠️ Ground truth not found → will use prediction as dummy GT.")
        return None
    depth = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if depth is None:
        print("⚠️ Depth unreadable → will use dummy GT.")
        return None
    depth = depth.astype(np.float32)
    if depth.ndim == 3:
        depth = depth[:, :, 0]
    depth = depth[None, :, :]  # shape (1,H,W)
    depth = depth_transform(depth)  # centercrop
    return depth  # torch tensor

# ----------------------------------------------------------
# Comparison plotting function (MODIFIED for axis labels)
# ----------------------------------------------------------
def comparison_improved(
    fringe_img: np.ndarray,
    gt_depth: np.ndarray,
    pred_depth_dict: dict,
    save_path: str = "comparison_output.html",
    cmap_depth: str = "turbo",
    cmap_err: str = "viridis",
    invert_for_front_view: bool = True,
):
    """
    Produce a 2xC comparison HTML. (fringe_img, gt_depth, preds are numpy arrays)
    MODIFIED to show X/Y axis labels and ticks on 3D plots.
    """
    pred_names = list(pred_depth_dict.keys())
    pred_list = [pred_depth_dict[n] for n in pred_names]

    H, W = gt_depth.shape
    x = np.arange(W)
    y = np.arange(H)
    X, Y = np.meshgrid(x, y)

    Zd = gt_depth.copy().astype(np.float32)
    if invert_for_front_view:
        Zd = Zd.max() - Zd + Zd.min()

    preds = []
    for p in pred_list:
        pp = p.copy().astype(np.float32)
        if invert_for_front_view:
            pp = pp.max() - pp + pp.min()
        preds.append(pp)

    depth_min = float(min([Zd.min()] + [p.min() for p in preds]))
    depth_max = float(max([Zd.max()] + [p.max() for p in preds]))

    err_maps = []
    metrics = []
    for p in preds:
        err = np.abs(p - Zd).astype(np.float32)
        err_maps.append(err)
        mae = float(np.nanmean(err))
        denom = (Zd.max() - Zd.min()) if (Zd.max() - Zd.min()) > 1e-8 else 1.0
        try:
            ssim_val = float(ssim(Zd, p, data_range=denom))
        except Exception:
            ssim_val = float("nan")
        metrics.append((mae, ssim_val))

    err_min = float(min(e.min() for e in err_maps))
    err_max = float(max(e.max() for e in err_maps))

    # 2 rows, C columns
    cols = 1 + len(preds)  # first col = GT (top)/fringe (bottom), next = preds
    fig = make_subplots(
        rows=2, cols=cols,
        specs=[
            [{"type": "scene"}] * cols,
            [{"type": "xy"}] * cols
        ],
        subplot_titles=(["Ground Truth"] + pred_names + ["Fringe"] + [f"{n} Error" for n in pred_names]),
        horizontal_spacing=0.03,
        vertical_spacing=0.2,
    )

    # camera = dict(eye=dict(x=0.0, y=-1.5, z=1.2))
    lighting = dict(ambient=0.45, diffuse=0.85, specular=0.25, roughness=0.6)
    lightpos = dict(x=60, y=80, z=200)

    # Top row: GT in col1, preds in following cols
    fig.add_trace(
        go.Surface(z=Zd, x=X, y=Y, colorscale=cmap_depth, cmin=depth_min, cmax=depth_max,
                   showscale=False, lighting=lighting, lightposition=lightpos, hoverinfo="skip"),
        row=1, col=1
    )
    for i, p in enumerate(preds):
        fig.add_trace(
            go.Surface(z=p, x=X, y=Y, colorscale=cmap_depth, cmin=depth_min, cmax=depth_max,
                       showscale=False, lighting=lighting, lightposition=lightpos, hoverinfo="skip"),
            row=1, col=2+i
        )

    # Shared depth colorbar (invisible trace placed at rightmost top)
    fig.add_trace(
        go.Surface(z=preds[-1], x=X, y=Y, colorscale=cmap_depth, cmin=depth_min, cmax=depth_max,
                   showscale=True, colorbar=dict(title="Depth", x=1.02, y=0.72, len=0.4, thickness=12),
                   opacity=0.0, hoverinfo="skip", showlegend=True),
        row=1, col=cols
    )

    # Bottom row col1 = fringe
    fig.add_trace(
        go.Heatmap(z=fringe_img.astype(np.float32), colorscale="Gray", showscale=False),
        row=2, col=1
    )

    # Bottom row error heatmaps
    for i, err in enumerate(err_maps):
        fig.add_trace(
            go.Heatmap(z=err, colorscale=cmap_err, zmin=err_min, zmax=err_max, showscale=False),
            row=2, col=2+i
        )

    # Shared error colorbar (invisible heatmap trace at bottom-right)
    fig.add_trace(
        go.Heatmap(z=err_maps[-1], colorscale=cmap_err, zmin=err_min, zmax=err_max,
                   showscale=True, colorbar=dict(title="Error", x=1.02, y=0.28, len=0.38, thickness=12),
                   opacity=0.0, hoverinfo="skip", showlegend=False),
        row=2, col=cols
    )

   # Configure 3D scenes: *** MODIFIED TO SHOW X and Y AXIS LABELS/TICKS ***
    for c in range(1, cols+1):
        fig.update_scenes(
            dict(
                # Add titles for clarity
                xaxis_title="x",
                yaxis_title="y", # Note: Plotly's 3D Y-axis corresponds to image height (row index)
                zaxis_title="Depth",
                # Show grid lines
                xaxis_showgrid=True, yaxis_showgrid=True, zaxis_showgrid=True,
                # Show ticks for x and y (image coordinates)
                xaxis_showticklabels=True, 
                yaxis_showticklabels=True, 
                zaxis_showticklabels=True, 
                # camera=camera, bgcolor="rgba(240,245,250,1)"
            ),
            row=1, col=c
        )

    # Remove ticks for bottom images
    for c in range(1, cols+1):
        fig.update_xaxes(showticklabels=False, row=2, col=c)
        fig.update_yaxes(showticklabels=False, row=2, col=c)

    # Update bottom-row error titles with metrics (MAE | SSIM)
    if fig.layout.annotations:
        # scan annotations and update those that are "<Name> Error"
        for ai, ann in enumerate(fig.layout.annotations):
            if isinstance(ann.text, str) and ann.text.endswith(" Error"):
                model_name = ann.text.replace(" Error", "")
                if model_name in pred_names:
                    i = pred_names.index(model_name)
                    mae, ssim_val = metrics[i]
                    fig.layout.annotations[ai].text = f"{model_name} Error<br>MAE: {mae:.4f} | SSIM: {ssim_val:.4f}"

    fig.update_layout(
        title_text="Depth Prediction Comparison",
        title_x=0.5,
        margin=dict(l=10, r=90, t=90, b=30),
        height=760,
        paper_bgcolor="white"
    )

    fig.write_html(save_path, include_plotlyjs="cdn", full_html=True, config={"responsive": True})
    return os.path.abspath(save_path)

# ----------------------------------------------------------
# Utilities: load model class & weights, run inference for a given model name
# ----------------------------------------------------------
def instantiate_model_by_name(model_class_key, device):
    """
    Instantiate a model from Networks.fpp_networks by its key name.
    """
    try:
        from Networks import fpp_networks
    except Exception as e:
        raise RuntimeError("Cannot import Networks.fpp_networks: " + str(e))

    if model_class_key not in fpp_networks:
        raise KeyError(f"Model key '{model_class_key}' not found in Networks.fpp_networks. Available keys: {list(fpp_networks.keys())}")

    model_class = fpp_networks[model_class_key]
    model = model_class()
    model.to(device)
    model.eval()
    return model

def load_weights_to_model(model, weight_path, device):
    """
    Load torch weights (handles state_dict or dict with 'state_dict').
    Strips 'module.' prefix if present.
    """
    if not os.path.exists(weight_path):
        raise FileNotFoundError(f"Weights not found: {weight_path}")

    # Use weights_only=True to avoid security issues
    state = torch.load(weight_path, map_location=device, weights_only=True)

    # if checkpoint contains nested 'state_dict' keys (common), try to extract
    if isinstance(state, dict) and "state_dict" in state:
        state_dict = state["state_dict"]
    else:
        state_dict = state

    # strip module. prefixes
    new_state = {}
    for k, v in state_dict.items():
        name = k[7:] if k.startswith("module.") else k
        new_state[name] = v

    missing, unexpected = model.load_state_dict(new_state, strict=False)
    # return diagnostics
    return missing, unexpected

def run_single_model_inference(model, device, input_tensor):
    """
    Runs the model and returns a single depth array (H, W) as numpy float32
    Handles models that return tuple/list or single tensor. If several channels, take first channel.
    """
    model.to(device)
    model.eval()
    with torch.no_grad():
        out = model(input_tensor.to(device))
        
        # Debug: print output type and shape
        print(f"Model output type: {type(out)}")
        if isinstance(out, (tuple, list)):
            print(f"Model returns {len(out)} outputs")
            for i, o in enumerate(out):
                if hasattr(o, 'shape'):
                    print(f"  Output {i}: shape {o.shape}")
        
        # Handle different output formats
        if isinstance(out, (tuple, list)):
            # For TransUNetFPP, it likely returns (desat, depth)
            if len(out) >= 2:
                # Try to find the output with matching shape
                input_shape = input_tensor.shape[2:]  # H, W
                for output in out:
                    if hasattr(output, 'shape') and len(output.shape) >= 2:
                        if output.shape[-2:] == input_shape:
                            pred_t = output
                            break
                else:
                    # If not found, use the second output
                    pred_t = out[1]
            else:
                pred_t = out[0]
        else:
            pred_t = out

        # ensure tensor
        if isinstance(pred_t, torch.Tensor):
            pred_t = pred_t.detach().cpu()
        else:
            # sometimes model returns numpy; convert
            pred_t = torch.tensor(np.array(pred_t), dtype=torch.float32)

        # remove batch if present and channels
        if pred_t.dim() == 4:
            # (B,C,H,W) -> take first sample
            pred_t = pred_t[0]
        if pred_t.dim() == 3:
            # (C,H,W) -> choose first channel
            pred_t = pred_t[0]

        pred_np = pred_t.numpy().astype(np.float32)  # (H,W)
    return pred_np

# ----------------------------------------------------------
# MAIN flow (MODIFIED to extract X, Y, Z data)
# ----------------------------------------------------------
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    
    # First, let's check what models are available
    try:
        from Networks import fpp_networks
        print("Available models in fpp_networks:", list(fpp_networks.keys()))
    except ImportError:
        print("⚠️ Could not import fpp_networks. Check sys.path.")
        return

    # Read and preprocess input
    input_tensor = preprocess_image_cv2(IMAGE_PATH)  # (1,1,H,W)
    print(f"Input tensor shape: {input_tensor.shape}")

    # load GT if available
    gt_torch = load_ground_truth_cv2(DEPTH_GT_PATH)  # (1,H,W) or None
    if gt_torch is not None:
        print(f"GT shape: {gt_torch.shape}")

    preds = OrderedDict()

    # Iterate through models and try to load weights & infer
    for friendly_name, weight_path in MODEL_WEIGHTS.items():
        print(f"\n{'='*60}")
        print(f"Processing model: {friendly_name}")
        
        # map friendly name to actual class name/key used in Networks.fpp_networks
        model_key = NETWORK_KEY_MAP.get(friendly_name, friendly_name)
        print(f"Looking for model key: '{model_key}'")
        
        try:
            model = instantiate_model_by_name(model_key, device)
            print(f"✓ Successfully instantiated model: {model_key}")
        except Exception as e:
            print(f"❌ Could not instantiate model '{model_key}': {e}")
            continue

        if not os.path.exists(weight_path):
            print(f"⚠️ Weights missing for {friendly_name} at {weight_path} → skipping this model.")
            continue
        else:
            print(f"✓ Found weights at: {weight_path}")

        try:
            missing, unexpected = load_weights_to_model(model, weight_path, device)
            if missing:
                print(f"⚠️ Missing keys when loading weights for {friendly_name}: {missing}")
            if unexpected:
                print(f"⚠️ Unexpected keys when loading weights for {friendly_name}: {unexpected}")
            print("✓ Successfully loaded weights")
        except Exception as e:
            print(f"❌ Failed to load weights for {friendly_name}: {e}")
            continue

        # Run inference (returns HxW numpy)
        try:
            pred_np = run_single_model_inference(model, device, input_tensor)
            print(f"Prediction shape: {pred_np.shape}")
            
            # Ensure shape is (H,W)
            if pred_np.shape != (HEIGHT, WIDTH):
                print(f"⚠️ Prediction shape mismatch: {pred_np.shape} != ({HEIGHT}, {WIDTH})")
                # attempt to resize with cv2 if dims mismatch but same aspect
                pred_np = cv2.resize(pred_np, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
                print(f"  Resized to: {pred_np.shape}")
            
            preds[friendly_name] = pred_np
            print(f"✅ Successfully inferred {friendly_name}")
        except Exception as e:
            print(f"❌ Inference failed for {friendly_name}: {e}")
            import traceback
            traceback.print_exc()
            continue

    if len(preds) == 0:
        raise RuntimeError("No predictions collected — check model weights and NETWORK_KEY_MAP keys.")

    # prepare GT numpy to feed comparison_improved
    if gt_torch is None:
        # if no GT, use the first prediction as GT (keeps pipeline working)
        first_pred = next(iter(preds.values()))
        gt_np = first_pred.copy().astype(np.float32)
        print("\nNo GT found — using first model's prediction as dummy GT for visualization.")
    else:
        gt_np = gt_torch.squeeze(0).numpy().astype(np.float32)  # (H,W)
        # ensure shape matches
        if gt_np.shape != (HEIGHT, WIDTH):
            print(f"⚠️ GT shape mismatch: {gt_np.shape} != ({HEIGHT}, {WIDTH})")
            gt_np = cv2.resize(gt_np, (WIDTH, HEIGHT), interpolation=cv2.INTER_LINEAR)
        print(f"\nGT loaded, shape: {gt_np.shape}")

    # prepare fringe (flip / scaling as you previously used)
    fringe_np = input_tensor.squeeze(0).squeeze(0).numpy().astype(np.float32)  # (H,W)
    print(f"Fringe image shape: {fringe_np.shape}")

    # Clip predictions to GT range (helpful for SSIM and display)
    gmin, gmax = gt_np.min(), gt_np.max()
    print(f"GT range: [{gmin:.4f}, {gmax:.4f}]")
    
    for k in list(preds.keys()):
        pred_min, pred_max = preds[k].min(), preds[k].max()
        print(f"{k} prediction range: [{pred_min:.4f}, {pred_max:.4f}]")
        preds[k] = np.clip(preds[k], gmin, gmax)


    # ------------------------------------------------------------------
    # *** DATA EXTRACTION SECTION: X, Y, Z (Depth) VALUES ***
    # ------------------------------------------------------------------
    print("\n" + "="*60)
    print("EXTRACTING X, Y, Z (Depth) DATA")
    
    # Prepare X and Y grids (H, W)
    x_coords = np.arange(WIDTH)
    y_coords = np.arange(HEIGHT)
    X, Y = np.meshgrid(x_coords, y_coords)

    # Flatten the X and Y coordinate arrays (H*W, 1)
    gt_x = X.ravel()
    gt_y = Y.ravel()

    # 1. Ground Truth Data
    gt_z = gt_np.ravel() # This is the Z-value (Depth)
    ground_truth_data = np.stack([gt_x, gt_y, gt_z], axis=1) # Shape (H*W, 3)

    print("\nGround Truth (X, Y, Z) data (first 5 rows):")
    print(ground_truth_data[:5])
    # To save to a file:
    # np.savetxt("ground_truth_data.csv", ground_truth_data, delimiter=",", header="X,Y,Z", comments="")

    # 2. Prediction Data
    prediction_data_all_models = {}
    for name, pred_np in preds.items():
        pred_z = pred_np.ravel() # This is the prediction Z-value (Depth)
        
        model_data = np.stack([gt_x, gt_y, pred_z], axis=1) # Use gt_x and gt_y
        prediction_data_all_models[name] = model_data

        print(f"\n{name} Prediction (X, Y, Z) data (first 5 rows):")
        print(model_data[:5])
        # To save to a file:
        # np.savetxt(f"{name}_prediction_data.csv", model_data, delimiter=",", header="X,Y,Z", comments="")

    print("="*60)
    # ------------------------------------------------------------------


    # Call comparison_improved to create the HTML
    print(f"\nGenerating comparison visualization...")
    out_html = comparison_improved(fringe_np, gt_np, preds, save_path=SAVE_PATH)
    print("✓ Saved comparison HTML ->", out_html)

    # Additionally save a combined error PNG for quick viewing:
    print("\nGenerating error map visualization...")
    err_stack = []
    for k in preds:
        e = np.abs(preds[k] - gt_np).astype(np.float32)
        err_stack.append(e)
    mean_err = np.mean(err_stack, axis=0)
    # Normalize for display
    mn, mx = mean_err.min(), mean_err.max()
    if mx - mn > 1e-8:
        mean_norm = (mean_err - mn) / (mx - mn)
    else:
        mean_norm = np.zeros_like(mean_err)
    plt.figure(figsize=(6, 6))
    plt.imshow(mean_norm, cmap="jet")
    plt.colorbar(label="Mean abs error (normalized)")
    plt.axis("off")
    plt.savefig(ERROR_PNG, bbox_inches="tight", pad_inches=0.1, dpi=300)
    plt.close()
    print("✓ Saved mean error PNG ->", ERROR_PNG)


if __name__ == "__main__":
    main()