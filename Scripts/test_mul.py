import os
import sys
import cv2
import torch
import numpy as np
import pandas as pd
import torchvision.transforms as T

from tqdm import tqdm
from pathlib import Path
from omegaconf import OmegaConf
from skimage.metrics import structural_similarity as ssim
from sklearn.metrics import mean_absolute_error, mean_squared_error

import matplotlib.pyplot as plt

# =========================================================
# PROJECT ROOT
# =========================================================

sys.path.insert(
    0,
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..")
    )
)

from Networks import fpp_networks
from Utils.reg_data import PhaseDepthDataset

# =========================================================
# CONFIG
# =========================================================

CONFIG_PATH = "config1.yaml"

WEIGHTS = "/mnt/DATA/TIH/Logs/exp7/checkpoints/UHRTANet_best.pth"

SAVE_DIR = "./TEST_RESULTS"

os.makedirs(SAVE_DIR, exist_ok=True)

# =========================================================
# LOAD CONFIG
# =========================================================

cfg = OmegaConf.load(CONFIG_PATH)

H = cfg.ds.height
W = cfg.ds.width

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device :", DEVICE)

# =========================================================
# TRANSFORMS
# =========================================================

img_transform = T.Compose([
    T.Lambda(lambda x: torch.from_numpy(x).float()),
    T.Resize((H, W), antialias=True),
])

depth_transform = T.Compose([
    T.Lambda(lambda x: torch.from_numpy(x).float()),
    T.Resize((H, W), antialias=True),
])

# =========================================================
# DATASET
# =========================================================

dataset = PhaseDepthDataset(
    mode="test",
    base_path=cfg.ds.data_path,
    img_transform=img_transform,
    depth_transform=depth_transform,
)

print("Total Test Samples :", len(dataset))

# =========================================================
# MODEL
# =========================================================

model = fpp_networks[cfg.network](
    **dict(cfg.get("N_kwargs", {}))
)

state_dict = torch.load(
    WEIGHTS,
    map_location=DEVICE
)

# Remove DataParallel prefix
if any(k.startswith("module.") for k in state_dict.keys()):

    state_dict = {
        k.replace("module.", "", 1): v
        for k, v in state_dict.items()
    }

model.load_state_dict(
    state_dict,
    strict=False
)

model.to(DEVICE)
model.eval()

print("Loaded Weights :", WEIGHTS)

# =========================================================
# METRICS STORAGE
# =========================================================

results = []

all_mae = []
all_rmse = []
all_ssim = []

# =========================================================
# LOOP
# =========================================================

with torch.no_grad():

    for idx in tqdm(range(len(dataset))):

        # =====================================================
        # LOAD SAMPLE
        # =====================================================

        img_tensor, gt_tensor = dataset[idx]

        img_tensor = img_tensor.unsqueeze(0).to(DEVICE)

        # =====================================================
        # INFERENCE
        # =====================================================

        raw = model(img_tensor)

        # -----------------------------------------------------
        # HANDLE TRINET / SINGLE OUTPUT
        # -----------------------------------------------------

        if isinstance(raw, (list, tuple)):

            if len(raw) == 2:
                pred_tensor = raw[1]

            else:
                pred_tensor = raw[-1]

        else:
            pred_tensor = raw

        # =====================================================
        # TO NUMPY
        # =====================================================

        pred_np = (
            pred_tensor
            .squeeze()
            .cpu()
            .float()
            .numpy()
        )

        gt_np = (
            gt_tensor
            .squeeze()
            .cpu()
            .float()
            .numpy()
        )

        fringe_np = (
            img_tensor
            .squeeze()
            .cpu()
            .float()
            .numpy()
        )

        # =====================================================
        # ALIGN GT ORIENTATION
        # =====================================================

        gt_np = gt_np.max() - gt_np

        # =====================================================
        # METRICS
        # =====================================================

        pred_flat = pred_np.flatten()
        gt_flat = gt_np.flatten()

        mae = mean_absolute_error(
            gt_flat,
            pred_flat
        )

        rmse = np.sqrt(
            mean_squared_error(
                gt_flat,
                pred_flat
            )
        )

        ssim_val = ssim(
            gt_np,
            pred_np,
            data_range=(
                pred_np.max() - pred_np.min()
            )
        )

        all_mae.append(mae)
        all_rmse.append(rmse)
        all_ssim.append(ssim_val)

        # =====================================================
        # FILE PATHS
        # =====================================================

        img_path, depth_path = dataset.get_path(idx)

        sample_name = (
            img_path.parent.name
        )

        # =====================================================
        # SAVE VISUALIZATION
        # =====================================================

        error_map = np.abs(
            gt_np - pred_np
        )

        global_min = min(
            gt_np.min(),
            pred_np.min()
        )

        global_max = max(
            gt_np.max(),
            pred_np.max()
        )

        plt.figure(figsize=(18, 6))

        # -----------------------------------------------------
        # INPUT
        # -----------------------------------------------------

        plt.subplot(1, 4, 1)

        plt.imshow(
            fringe_np,
            cmap="gray"
        )

        plt.title("Input Fringe")

        plt.axis("off")

        # -----------------------------------------------------
        # GT
        # -----------------------------------------------------

        plt.subplot(1, 4, 2)

        im1 = plt.imshow(
            gt_np,
            cmap="jet",
            vmin=global_min,
            vmax=global_max
        )

        plt.title("Ground Truth")

        plt.axis("off")

        plt.colorbar(
            im1,
            fraction=0.046,
            pad=0.04
        )

        # -----------------------------------------------------
        # PRED
        # -----------------------------------------------------

        plt.subplot(1, 4, 3)

        im2 = plt.imshow(
            pred_np,
            cmap="jet",
            vmin=global_min,
            vmax=global_max
        )

        plt.title("Prediction")

        plt.axis("off")

        plt.colorbar(
            im2,
            fraction=0.046,
            pad=0.04
        )

        # -----------------------------------------------------
        # ERROR
        # -----------------------------------------------------

        plt.subplot(1, 4, 4)

        im3 = plt.imshow(
            error_map,
            cmap="hot"
        )

        plt.title(
            f"Error Map\n"
            f"RMSE={rmse:.4f} | "
            f"MAE={mae:.4f} | "
            f"SSIM={ssim_val:.4f}"
        )

        plt.axis("off")

        plt.colorbar(
            im3,
            fraction=0.046,
            pad=0.04
        )

        plt.tight_layout()

        save_path = os.path.join(
            SAVE_DIR,
            f"{sample_name}.png"
        )

        plt.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        # =====================================================
        # STORE RESULT
        # =====================================================

        results.append({
            "sample": sample_name,
            "MAE": mae,
            "RMSE": rmse,
            "SSIM": ssim_val
        })

# =========================================================
# FINAL METRICS
# =========================================================

avg_mae = np.mean(all_mae)
avg_rmse = np.mean(all_rmse)
avg_ssim = np.mean(all_ssim)

print("\n==============================")
print("FINAL TEST RESULTS")
print("==============================")

print(f"Average MAE  : {avg_mae:.6f}")
print(f"Average RMSE : {avg_rmse:.6f}")
print(f"Average SSIM : {avg_ssim:.6f}")

# =========================================================
# SAVE CSV
# =========================================================

df = pd.DataFrame(results)

csv_path = os.path.join(
    SAVE_DIR,
    "metrics.csv"
)

df.to_csv(
    csv_path,
    index=False
)

print("\nCSV Saved :", csv_path)

# =========================================================
# SAVE SUMMARY TXT
# =========================================================

summary_path = os.path.join(
    SAVE_DIR,
    "summary.txt"
)

with open(summary_path, "w") as f:

    f.write(
        f"Average MAE  : {avg_mae:.6f}\n"
    )

    f.write(
        f"Average RMSE : {avg_rmse:.6f}\n"
    )

    f.write(
        f"Average SSIM : {avg_ssim:.6f}\n"
    )

print("Summary Saved :", summary_path)