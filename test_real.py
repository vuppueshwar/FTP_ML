import os
import math
import cv2
import torch
import scipy.io
import numpy as np
import matplotlib.pyplot as plt

import plotly.graph_objects as go

# ======================================================
# IMPORT YOUR NETWORK
# ======================================================
from Networks.UHRAT import UHRANet   # <-- change if needed

# ======================================================
# DEVICE
# ======================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ======================================================
# CREATE MODEL
# ======================================================
model = UHRANet(
    in_channels=3,
    out_channels=6   # <-- change if different
)

# ======================================================
# LOAD TRAINED WEIGHTS
# ======================================================
checkpoint_path = "/mnt/DATA/TIH/Desktop/FTP_ML/best_model_UHRANet.pth"

checkpoint = torch.load(
    checkpoint_path,
    map_location=device
)

if "model_state_dict" in checkpoint:
    state_dict = checkpoint["model_state_dict"]
else:
    state_dict = checkpoint

# ----------------------------------------
# REMOVE "module." PREFIX
# ----------------------------------------
new_state_dict = {}

for k, v in state_dict.items():

    name = k.replace("module.", "")

    new_state_dict[name] = v

# ----------------------------------------
# LOAD WEIGHTS
# ----------------------------------------
model.load_state_dict(new_state_dict)

model = model.to(device)
model.eval()

print("Weights Loaded Successfully")

# ======================================================
# LOAD WRAPPED PHASE FROM .MAT
# ======================================================
mat_path = "/mnt/DATA/TIH/Wrapped_phase_real.mat"

data = scipy.io.loadmat(mat_path)

print("MAT KEYS:")
print(data.keys())

# ======================================================
# CHANGE VARIABLE NAME IF NEEDED
# ======================================================
phi_wrapped = data["Wrapped_Object_Phase"].astype(np.float32)

grad = data["grad_mag"].astype(np.float32)

# -----------------------------------
# NORMALIZE GRAD
# -----------------------------------
grad = (
    grad - grad.min()
) / (
    grad.max() - grad.min() + 1e-8
)

# -----------------------------------
# CREATE MASK
# -----------------------------------
mask = np.zeros_like(phi_wrapped).astype(np.float32)

mask[np.abs(phi_wrapped) > 0.05] = 1

# -----------------------------------
# INPUT
# -----------------------------------
inp = np.stack(
    [
        phi_wrapped / math.pi,
        grad,
        mask
    ],
    axis=0
)

# ======================================================
# CREATE GRADIENT CHANNEL
# ======================================================
grad_x = cv2.Sobel(
    phi_wrapped,
    cv2.CV_32F,
    1,
    0,
    ksize=3
)

grad_y = cv2.Sobel(
    phi_wrapped,
    cv2.CV_32F,
    0,
    1,
    ksize=3
)

grad = np.sqrt(
    grad_x**2 + grad_y**2
)

# ======================================================
# NORMALIZE GRADIENT
# ======================================================
grad = (
    grad - grad.min()
) / (
    grad.max() - grad.min() + 1e-8
)

# ======================================================
# CREATE MASK
# ======================================================
mask = np.ones_like(phi_wrapped).astype(np.float32)

# ======================================================
# CREATE INPUT
# ======================================================
inp = np.stack(
    [
        phi_wrapped / math.pi,
        grad,
        mask
    ],
    axis=0
)

inp = torch.tensor(
    inp,
    dtype=torch.float32
).unsqueeze(0).to(device)

print("Input Shape:", inp.shape)

# ======================================================
# INFERENCE
# ======================================================
with torch.no_grad():

    out = model(inp)

    if isinstance(out, (list, tuple)):

        logits = out[0]
        reg_out = out[1]

    else:

        logits = out
        reg_out = None

    # --------------------------------------------------
    # PREDICT k
    # --------------------------------------------------
    k_pred = torch.argmax(
        logits,
        dim=1
    )

    # --------------------------------------------------
    # RECOVER PHASE
    # --------------------------------------------------
    if reg_out is not None:

        pred_phase = reg_out.squeeze(1)

    else:

        pred_phase = (
            torch.tensor(
                phi_wrapped,
                device=device
            ).unsqueeze(0)
            +
            2 * math.pi * k_pred.float()
        )

# ======================================================
# TO NUMPY
# ======================================================
k_pred_np = k_pred[0].cpu().numpy()

pred_phase_np = pred_phase[0].cpu().numpy()

# ======================================================
# APPLY MASK
# ======================================================
pred_phase_np[mask == 0] = np.nan

# ======================================================
# VISUALIZATION
# ======================================================
plt.figure(figsize=(18,5))

plt.subplot(131)
plt.title("Wrapped Phase")
plt.imshow(phi_wrapped, cmap="jet")
plt.colorbar()

plt.subplot(132)
plt.title("Predicted k")
plt.imshow(k_pred_np, cmap="gist_ncar")
plt.colorbar()

plt.subplot(133)
plt.title("Recovered Depth")
plt.imshow(pred_phase_np, cmap="jet")
plt.colorbar()

plt.tight_layout()
plt.show()

# ======================================================
# 3D SURFACE
# ======================================================
h, w = pred_phase_np.shape

X, Y = np.meshgrid(
    np.arange(w),
    np.arange(h)
)

fig = go.Figure()

fig.add_trace(
    go.Surface(
        z=pred_phase_np,
        x=X,
        y=Y,
        surfacecolor=pred_phase_np,
        colorscale="Jet"
    )
)

fig.update_layout(
    title="Real Object 3D Reconstruction",

    width=1000,
    height=800,

    scene=dict(

        xaxis_title='X',
        yaxis_title='Y',
        zaxis_title='Depth',

        aspectmode='manual',

        aspectratio=dict(
            x=1,
            y=1,
            z=0.5
        )
    )
)

fig.show()

# ======================================================
# SAVE HTML
# ======================================================
fig.write_html("real_object_3d.html")

print("Saved: real_object_3d.html")