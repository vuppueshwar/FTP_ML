import sys
sys.path.insert(0, "/mnt/DATA/TIH/Desktop/FTP_ML")   # your project root

import torch
import cv2
import numpy as np
from omegaconf import OmegaConf
from Networks import fpp_networks

# ── load config & model ───────────────────────────────────────────────────────
cfg    = OmegaConf.load("/mnt/DATA/TIH/Desktop/FTP_ML/config1.yaml")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = fpp_networks[cfg.network](**dict(cfg.get("N_kwargs", {})))
state_dict = torch.load("/mnt/DATA/TIH/Logs/exp5/checkpoints/TriNet_best.pth", map_location=device)
if any(k.startswith("module.") for k in state_dict):
    state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
model.load_state_dict(state_dict, strict=False)
model.to(device).eval()

# ── load one tif ──────────────────────────────────────────────────────────────
img = cv2.imread(
    "/mnt/DATA/TIH/Desktop/GenDATA12/phase_data_shadow/test/dumbell/images/X_90/ref_0.tif",
    cv2.IMREAD_UNCHANGED
).astype(np.float32)
if img.ndim == 3:
    img = img.mean(axis=2)
img = torch.from_numpy(img[None, None]).float().to(device)
img = torch.nn.functional.interpolate(img, (512, 512))

# ── forward pass ──────────────────────────────────────────────────────────────
with torch.no_grad():
    raw = model(img)

# ── print each output's range ─────────────────────────────────────────────────
if isinstance(raw, (list, tuple)):
    print(f"TriNet returns {len(raw)} outputs:\n")
    for i, r in enumerate(raw):
        r_np = r.squeeze().cpu().float().numpy()
        print(f"  raw[{i}]  shape={tuple(r.shape)}  "
              f"min={r_np.min():.4f}  max={r_np.max():.4f}  mean={r_np.mean():.4f}")
else:
    r_np = raw.squeeze().cpu().float().numpy()
    print(f"Single output  min={r_np.min():.4f}  max={r_np.max():.4f}  mean={r_np.mean():.4f}")