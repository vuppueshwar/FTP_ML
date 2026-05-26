# import os
# import math
# import torch
# import numpy as np
# import matplotlib.pyplot as plt


# def visualize_fringe_reconstruction(
#     model,
#     dataloader,
#     device,
#     network_name="model",
#     max_vis=6
# ):

#     model.eval()

#     save_dir = f"./visualizations/{network_name}"
#     os.makedirs(save_dir, exist_ok=True)

#     shown = 0

#     with torch.no_grad():

#         for batch in dataloader:

#             x = batch["image"].to(device)
#             y = batch["depth"].to(device)

#             # -----------------------------
#             # MODEL OUTPUT
#             # -----------------------------
#             out = model(x)

#             logits = out[0] if isinstance(out, (list, tuple)) else out
#             num_classes = logits.shape[1]

#             # -----------------------------
#             # HARD + SOFT PREDICTION
#             # -----------------------------
#             k_pred = torch.argmax(logits, dim=1)

#             probs = torch.softmax(logits, dim=1)

#             classes = torch.arange(
#                 num_classes,
#                 device=device,
#                 dtype=torch.float32
#             ).view(1, num_classes, 1, 1)

#             k_soft = (probs * classes).sum(dim=1)

#             # -----------------------------
#             # 🔥 FIX 1: CORRECT PHASE RECOVERY
#             # -----------------------------
#             # sin_phi = x[:, 0]
#             # cos_phi = x[:, 1]

#             # phi_wrapped = torch.atan2(sin_phi, cos_phi)
#             phi_wrapped = x[:, 0]

#             pred_phase = phi_wrapped + 2 * math.pi * k_soft
#             gt_phase   = phi_wrapped + 2 * math.pi * y.float()

#             # -----------------------------
#             # TO CPU
#             # -----------------------------
#             x_np = x.cpu().numpy()
#             y_np = y.cpu().numpy()
#             k_pred_np = k_pred.cpu().numpy()

#             pred_phase_np = pred_phase.cpu().numpy()
#             gt_phase_np = gt_phase.cpu().numpy()

#             # -----------------------------
#             # LOOP BATCH
#             # -----------------------------
#             for b in range(x.shape[0]):

#                 if shown >= max_vis:
#                     return

#                 # 🔥 NOTE: INPUT FORMAT CHANGED
#                 wrapped = x_np[b, 0]   # ch0 = phi_wrapped directly
#                 grad    = x_np[b, 1]   # ch1 = gradient
#                 mask    = x_np[b, 2]   # ch2 = mask (use actual mask, not derived from phase)

#                 # reconstruct wrapped phase for display
#                 wrapped = np.arctan2(sin_phi_np, cos_phi_np)

#                 mask = (np.abs(wrapped) > 0).astype(np.float32)

#                 gt_k = y_np[b]
#                 pred_k = k_pred_np[b]

#                 pred_phi = pred_phase_np[b]
#                 gt_phi = gt_phase_np[b]

#                 # -----------------------------
#                 # ERROR MAPS
#                 # -----------------------------
#                 k_err = (pred_k != gt_k).astype(np.float32)
#                 k_err[mask == 0] = 0

#                 # 🔥 FIX 2: CIRCULAR PHASE DIFFERENCE
#                 phase_diff = np.abs(
#                     np.arctan2(
#                         np.sin(pred_phi - gt_phi),
#                         np.cos(pred_phi - gt_phi)
#                     )
#                 )

#                 phase_diff[mask == 0] = 0

#                 pred_k[mask == 0] = 0
#                 gt_k[mask == 0] = 0
#                 wrapped[mask == 0] = 0
#                 pred_phi[mask == 0] = 0
#                 gt_phi[mask == 0] = 0

#                 # -----------------------------
#                 # RMSE (circular)
#                 # -----------------------------
#                 diff = np.arctan2(
#                     np.sin(pred_phi - gt_phi),
#                     np.cos(pred_phi - gt_phi)
#                 )

#                 rmse = np.sqrt(np.mean(diff**2) + 1e-8)

#                 # -----------------------------
#                 # PLOT
#                 # -----------------------------
#                 plt.figure(figsize=(18, 10))

#                 plt.subplot(241)
#                 plt.title("Wrapped Phase")
#                 plt.imshow(wrapped, cmap="jet")
#                 plt.colorbar()

#                 plt.subplot(242)
#                 plt.title("GT k")
#                 plt.imshow(gt_k, cmap="jet")
#                 plt.colorbar()

#                 plt.subplot(243)
#                 plt.title("Pred k")
#                 plt.imshow(pred_k, cmap="jet")
#                 plt.colorbar()

#                 plt.subplot(244)
#                 plt.title("k Error")
#                 plt.imshow(k_err, cmap="hot")
#                 plt.colorbar()

#                 plt.subplot(245)
#                 plt.title("GT Phase")
#                 plt.imshow(gt_phi, cmap="jet")
#                 plt.colorbar()

#                 plt.subplot(246)
#                 plt.title("Pred Phase")
#                 plt.imshow(pred_phi, cmap="jet")
#                 plt.colorbar()

#                 plt.subplot(247)
#                 plt.title("Abs Phase Diff")
#                 plt.imshow(phase_diff, cmap="hot")
#                 plt.colorbar()

#                 plt.subplot(248)
#                 plt.title(f"RMSE: {rmse:.4f}")
#                 plt.imshow(mask, cmap="gray")
#                 plt.colorbar()

#                 plt.tight_layout()

#                 save_path = os.path.join(
#                     save_dir,
#                     f"sample_{shown+1}.png"
#                 )

#                 plt.savefig(save_path, dpi=180, bbox_inches="tight")
#                 plt.close()

#                 print(f"Saved: {save_path}")

#                 shown += 1

# import os
# import math
# import torch
# import numpy as np
# import matplotlib.pyplot as plt


# def visualize_fringe_reconstruction(
#     model,
#     dataloader,
#     device,
#     network_name="model",
#     max_vis=6
# ):

#     model.eval()

#     save_dir = f"./visualizations/{network_name}"
#     os.makedirs(save_dir, exist_ok=True)

#     shown = 0

#     with torch.no_grad():

#         for batch in dataloader:

#             x = batch["image"].to(device)
#             y = batch["depth"].to(device)

#             # -----------------------------
#             # MODEL OUTPUT
#             # -----------------------------
#             out = model(x)

#             logits = out[0] if isinstance(out, (list, tuple)) else out
#             num_classes = logits.shape[1]

#             # -----------------------------
#             # HARD + SOFT PREDICTION
#             # -----------------------------
#             k_pred = torch.argmax(logits, dim=1)

#             probs = torch.softmax(logits, dim=1)

#             classes = torch.arange(
#                 num_classes,
#                 device=device,
#                 dtype=torch.float32
#             ).view(1, num_classes, 1, 1)

#             k_soft = (probs * classes).sum(dim=1)

#             # -----------------------------
#             # FIX: ch0 is directly phi_wrapped
#             # -----------------------------
#             phi_wrapped = x[:, 0]   # ch0 = phi_wrapped directly

#             pred_phase = phi_wrapped + 2 * math.pi * k_soft
#             gt_phase   = phi_wrapped + 2 * math.pi * y.float()

#             # -----------------------------
#             # TO CPU
#             # -----------------------------
#             x_np          = x.cpu().numpy()
#             y_np          = y.cpu().numpy()
#             k_pred_np     = k_pred.cpu().numpy()
#             pred_phase_np = pred_phase.cpu().numpy()
#             gt_phase_np   = gt_phase.cpu().numpy()

#             # -----------------------------
#             # LOOP BATCH
#             # -----------------------------
#             for b in range(x.shape[0]):

#                 if shown >= max_vis:
#                     return

#                 # FIX: correct channel reading
#                 wrapped = x_np[b, 0]   # ch0 = phi_wrapped
#                 grad    = x_np[b, 1]   # ch1 = gradient
#                 mask    = x_np[b, 2]   # ch2 = mask

#                 gt_k    = y_np[b].copy()
#                 pred_k  = k_pred_np[b].copy()

#                 pred_phi = pred_phase_np[b].copy()
#                 gt_phi   = gt_phase_np[b].copy()

#                 # -----------------------------
#                 # ERROR MAPS
#                 # -----------------------------
#                 k_err = (pred_k != gt_k).astype(np.float32)
#                 k_err[mask == 0] = 0

#                 # CIRCULAR PHASE DIFFERENCE
#                 phase_diff = np.abs(
#                     np.arctan2(
#                         np.sin(pred_phi - gt_phi),
#                         np.cos(pred_phi - gt_phi)
#                     )
#                 )
#                 phase_diff[mask == 0] = 0

#                 # MASK OUT BACKGROUND
#                 pred_k[mask == 0]   = 0
#                 gt_k[mask == 0]     = 0
#                 pred_phi[mask == 0] = 0
#                 gt_phi[mask == 0]   = 0

#                 # -----------------------------
#                 # RMSE (circular)
#                 # -----------------------------
#                 valid_diff = np.arctan2(
#                     np.sin(pred_phi[mask == 1] - gt_phi[mask == 1]),
#                     np.cos(pred_phi[mask == 1] - gt_phi[mask == 1])
#                 )
#                 rmse = np.sqrt(np.mean(valid_diff**2) + 1e-8)

#                 # -----------------------------
#                 # PLOT
#                 # -----------------------------
#                 plt.figure(figsize=(18, 10))

#                 plt.subplot(241)
#                 plt.title("Wrapped Phase")
#                 plt.imshow(wrapped, cmap="hsv", vmin=-math.pi, vmax=math.pi)
#                 plt.colorbar()

#                 plt.subplot(242)
#                 plt.title("GT k")
#                 plt.imshow(gt_k, cmap="jet")
#                 plt.colorbar()

#                 plt.subplot(243)
#                 plt.title("Pred k")
#                 plt.imshow(pred_k, cmap="jet")
#                 plt.colorbar()

#                 plt.subplot(244)
#                 plt.title("k Error")
#                 plt.imshow(k_err, cmap="hot")
#                 plt.colorbar()

#                 plt.subplot(245)
#                 plt.title("GT Phase")
#                 plt.imshow(gt_phi, cmap="jet")
#                 plt.colorbar()

#                 plt.subplot(246)
#                 plt.title("Pred Phase")
#                 plt.imshow(pred_phi, cmap="jet")
#                 plt.colorbar()

#                 plt.subplot(247)
#                 plt.title("Abs Phase Diff")
#                 plt.imshow(phase_diff, cmap="hot")
#                 plt.colorbar()

#                 plt.subplot(248)
#                 plt.title(f"Gradient | RMSE: {rmse:.4f}")
#                 plt.imshow(grad, cmap="hot")
#                 plt.colorbar()

#                 plt.tight_layout()

#                 save_path = os.path.join(
#                     save_dir,
#                     f"sample_{shown+1}.png"
#                 )

#                 plt.savefig(save_path, dpi=180, bbox_inches="tight")
#                 plt.close()

#                 print(f"Saved: {save_path} | RMSE: {rmse:.4f}")

#                 shown += 1

# import os
# import math
# import torch
# import numpy as np
# import matplotlib.pyplot as plt


# def visualize_fringe_reconstruction(
#     model,
#     dataloader,
#     device,
#     network_name="model",
#     max_vis=6
# ):

#     model.eval()

#     save_dir = f"./visualizations/{network_name}"

#     os.makedirs(save_dir, exist_ok=True)

#     shown = 0

#     with torch.no_grad():

#         for batch in dataloader:

#             # --------------------------------------------------
#             # LOAD BATCH
#             # --------------------------------------------------
#             x = batch["image"].to(device)

#             y = batch["k"].to(device)

#             mask_gt = batch["mask"].to(device)

#             # --------------------------------------------------
#             # MODEL OUTPUT
#             # --------------------------------------------------
#             out = model(x)

#             logits = (
#                 out[0]
#                 if isinstance(out, (list, tuple))
#                 else out
#             )

#             num_classes = logits.shape[1]

#             # --------------------------------------------------
#             # HARD + SOFT PREDICTION
#             # --------------------------------------------------
#             k_pred = torch.argmax(logits, dim=1)

#             probs = torch.softmax(logits, dim=1)

#             classes = torch.arange(
#                 num_classes,
#                 device=device,
#                 dtype=torch.float32
#             ).view(1, num_classes, 1, 1)

#             k_soft = (probs * classes).sum(dim=1)

#             # --------------------------------------------------
#             # INPUT CHANNELS
#             # --------------------------------------------------
#             phi_wrapped = x[:, 0]*math.pi

#             grad = x[:, 1]

#             mask = x[:, 2]

#             # --------------------------------------------------
#             # PHASE RECOVERY
#             # --------------------------------------------------
#             # pred_phase = (
#             #     phi_wrapped + 2 * math.pi * k_soft
#             # )
#             pred_phase = (
#                 phi_wrapped + 2 * math.pi * k_pred.float()
#             )
#             gt_phase = (
#                 phi_wrapped + 2 * math.pi * y.float()
#             )

#             # --------------------------------------------------
#             # TO CPU
#             # --------------------------------------------------
#             x_np = x.cpu().numpy()

#             y_np = y.cpu().numpy()

#             k_pred_np = k_pred.cpu().numpy()

#             pred_phase_np = pred_phase.cpu().numpy()

#             gt_phase_np = gt_phase.cpu().numpy()

#             mask_np = mask_gt.cpu().numpy()

#             # --------------------------------------------------
#             # LOOP INSIDE BATCH
#             # --------------------------------------------------
#             for b in range(x.shape[0]):

#                 if shown >= max_vis:
#                     return

#                 # --------------------------------------------------
#                 # INPUTS
#                 # --------------------------------------------------
#                 wrapped = x_np[b, 0]*np.pi

#                 grad_np = x_np[b, 1]

#                 mask_img = mask_np[b]

#                 gt_k = y_np[b]

#                 pred_k = k_pred_np[b]

#                 pred_phi = pred_phase_np[b]

#                 gt_phi = gt_phase_np[b]

#                 # --------------------------------------------------
#                 # APPLY MASK
#                 # --------------------------------------------------
#                 wrapped[mask_img == 0] = 0

#                 grad_np[mask_img == 0] = 0

#                 gt_k[mask_img == 0] = 0

#                 pred_k[mask_img == 0] = 0

#                 pred_phi[mask_img == 0] = 0

#                 gt_phi[mask_img == 0] = 0

#                 # --------------------------------------------------
#                 # K ERROR
#                 # --------------------------------------------------
#                 k_err = (
#                     pred_k != gt_k
#                 ).astype(np.float32)

#                 k_err[mask_img == 0] = 0

#                 # --------------------------------------------------
#                 # CIRCULAR PHASE DIFFERENCE
#                 # --------------------------------------------------
#                 # --------------------------------------------------
#                 # ABSOLUTE PHASE DIFFERENCE
#                 # --------------------------------------------------
#                 phase_diff = np.abs(pred_phi - gt_phi)

#                 phase_diff[mask_img == 0] = 0

#                 # --------------------------------------------------
#                 # RMSE
#                 # --------------------------------------------------
#                 # --------------------------------------------------
#                 # RMSE
#                 # --------------------------------------------------
#                 diff = pred_phi - gt_phi

#                 rmse = np.sqrt(
#                     np.mean(diff**2) + 1e-8
#                 )

#                 # --------------------------------------------------
#                 # PLOT
#                 # --------------------------------------------------
#                 plt.figure(figsize=(18, 10))

#                 plt.subplot(241)
#                 plt.title("Wrapped Phase")
#                 plt.imshow(wrapped, cmap="jet")
#                 plt.colorbar()

#                 plt.subplot(242)
#                 plt.title("Gradient")
#                 plt.imshow(grad_np, cmap="gray")
#                 plt.colorbar()

#                 plt.subplot(243)
#                 plt.title("GT k")
#                 # plt.imshow(gt_k, cmap="jet")
#                 plt.imshow(
#                     gt_k,
#                     cmap="jet",
#                     interpolation="nearest",
#                     vmin=0,
#                     vmax=num_classes - 1
#                 )
#                 plt.colorbar()

#                 plt.subplot(244)
#                 plt.title("Pred k")
#                 # plt.imshow(pred_k, cmap="jet")
#                 plt.imshow(
#                     pred_k,
#                     cmap="jet",
#                     interpolation="nearest",
#                     vmin=0,
#                     vmax=num_classes - 1
#                 )
#                 plt.colorbar()

#                 plt.subplot(245)
#                 plt.title("k Error")
#                 plt.imshow(k_err, cmap="hot")
#                 plt.colorbar()

#                 plt.subplot(246)
#                 plt.title("GT Phase")
#                 plt.imshow(gt_phi, cmap="jet")
#                 plt.colorbar()

#                 plt.subplot(247)
#                 plt.title("Pred Phase")
#                 plt.imshow(pred_phi, cmap="jet")
#                 plt.colorbar()

#                 plt.subplot(248)
#                 plt.title(f"Phase Diff | RMSE={rmse:.4f}")
#                 plt.imshow(phase_diff, cmap="hot")
#                 plt.colorbar()

#                 plt.tight_layout()

#                 # --------------------------------------------------
#                 # SAVE
#                 # --------------------------------------------------
#                 save_path = os.path.join(
#                     save_dir,
#                     f"sample_{shown+1}.png"
#                 )

#                 plt.savefig(
#                     save_path,
#                     dpi=180,
#                     bbox_inches="tight"
#                 )

#                 plt.close()

#                 print(f"Saved: {save_path}")

#                 shown += 1

from operator import gt
import os
import math
import torch
import numpy as np
import matplotlib.pyplot as plt

import plotly.graph_objects as go
from plotly.subplots import make_subplots


# --------------------------------------------------
# SAVE REALISTIC 3D DEPTH HTML
# --------------------------------------------------
# def save_3d_phase_html(
#     pred_phase,
#     gt_phase,
#     mask,
#     save_path,
#     title="3D Reconstruction"
# ):

#     # # --------------------------------------------------
#     # # NORMALIZE HEIGHT
#     # # --------------------------------------------------
#     # pred = pred_phase.copy()
#     # gt = gt_phase.copy()

#     # pred[mask == 0] = np.nan
#     # gt[mask == 0] = np.nan

#     # # Normalize to [0,1]
#     # pred_min = np.nanmin(pred)
#     # pred_max = np.nanmax(pred)

#     # gt_min = np.nanmin(gt)
#     # gt_max = np.nanmax(gt)

#     # pred_norm = (pred - pred_min) / (
#     #     pred_max - pred_min + 1e-8
#     # )

#     # gt_norm = (gt - gt_min) / (
#     #     gt_max - gt_min + 1e-8
#     # )

#     # --------------------------------------------------
#     # USE ACTUAL DEPTH VALUES
#     # --------------------------------------------------
#     pred_norm = pred.copy()
#     gt_norm = gt.copy()

#     # --------------------------------------------------
#     # UPSCALE HEIGHT FOR BETTER VISIBILITY
#     # --------------------------------------------------
#     HEIGHT_SCALE = 1

#     pred_norm = pred_norm * HEIGHT_SCALE
#     gt_norm = gt_norm * HEIGHT_SCALE

#     # --------------------------------------------------
#     # XY GRID
#     # --------------------------------------------------
#     h, w = pred.shape

#     X, Y = np.meshgrid(
#         np.arange(w),
#         np.arange(h)
#     )

#     # --------------------------------------------------
#     # CREATE FIGURE
#     # --------------------------------------------------
#     fig = make_subplots(
#         rows=1,
#         cols=2,
#         specs=[
#             [{"type": "surface"}, {"type": "surface"}]
#         ],
#         subplot_titles=(
#             "Predicted 3D Surface",
#             "Ground Truth 3D Surface"
#         )
#     )

#     # --------------------------------------------------
#     # PREDICTED SURFACE
#     # --------------------------------------------------
#     fig.add_trace(
#         go.Surface(
#             z=pred_norm,
#             x=X,
#             y=Y,
#             surfacecolor=pred_norm,
#             colorscale="Jet",
#             showscale=False
#         ),
#         row=1,
#         col=1
#     )

#     # --------------------------------------------------
#     # GT SURFACE
#     # --------------------------------------------------
#     fig.add_trace(
#         go.Surface(
#             z=gt_norm,
#             x=X,
#             y=Y,
#             surfacecolor=gt_norm,
#             colorscale="Jet",
#             showscale=False
#         ),
#         row=1,
#         col=2
#     )

#     # --------------------------------------------------
#     # CAMERA SETTINGS
#     # --------------------------------------------------
#     camera = dict(
#         eye=dict(x=1.8, y=1.8, z=1.2)
#     )

#     # --------------------------------------------------
#     # LAYOUT
#     # --------------------------------------------------
#     fig.update_layout(
#         title=title,
#         height=800,
#         width=1600,

#         scene=dict(
#             camera=camera,
#             aspectmode='manual',
#             aspectratio=dict(x=1, y=1, z=0.5),
#             xaxis_title='X',
#             yaxis_title='Y',
#             zaxis_title='Depth'
#         ),

#         scene2=dict(
#             camera=camera,
#             aspectmode='manual',
#             aspectratio=dict(x=1, y=1, z=0.5),
#             xaxis_title='X',
#             yaxis_title='Y',
#             zaxis_title='Depth'
#         )
#     )

#     # --------------------------------------------------
#     # SAVE
#     # --------------------------------------------------
#     fig.write_html(save_path)

#     print(f"Saved 3D HTML: {save_path}")

# --------------------------------------------------
# SAVE REALISTIC 3D DEPTH HTML
# --------------------------------------------------
def save_3d_phase_html(
    pred_phase,
    gt_phase,
    mask,
    save_path,
    title="3D Reconstruction"
):

    # --------------------------------------------------
    # USE ACTUAL DEPTH VALUES
    # --------------------------------------------------
    pred = pred_phase.copy()
    gt = gt_phase.copy()

    pred[mask == 0] = np.nan
    gt[mask == 0] = np.nan

    # --------------------------------------------------
    # KEEP ACTUAL DEPTH (NO NORMALIZATION)
    # --------------------------------------------------
    pred_norm = pred.copy()
    gt_norm = gt.copy()

    # --------------------------------------------------
    # OPTIONAL HEIGHT SCALE
    # --------------------------------------------------
    HEIGHT_SCALE = 1

    pred_norm = pred_norm * HEIGHT_SCALE
    gt_norm = gt_norm * HEIGHT_SCALE

    # --------------------------------------------------
    # XY GRID
    # --------------------------------------------------
    h, w = pred.shape

    X, Y = np.meshgrid(
        np.arange(w),
        np.arange(h)
    )

    # --------------------------------------------------
    # CREATE FIGURE
    # --------------------------------------------------
    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[
            [{"type": "surface"}, {"type": "surface"}]
        ],
        subplot_titles=(
            "Predicted 3D Surface",
            "Ground Truth 3D Surface"
        )
    )

    # --------------------------------------------------
    # PREDICTED SURFACE
    # --------------------------------------------------
    fig.add_trace(
        go.Surface(
            z=pred_norm,
            x=X,
            y=Y,
            surfacecolor=pred_norm,
            colorscale="Jet",
            showscale=True
        ),
        row=1,
        col=1
    )

    # --------------------------------------------------
    # GT SURFACE
    # --------------------------------------------------
    fig.add_trace(
        go.Surface(
            z=gt_norm,
            x=X,
            y=Y,
            surfacecolor=gt_norm,
            colorscale="Jet",
            showscale=True
        ),
        row=1,
        col=2
    )

    # --------------------------------------------------
    # CAMERA SETTINGS
    # --------------------------------------------------
    camera = dict(
        eye=dict(x=1.8, y=1.8, z=1.2)
    )

    # --------------------------------------------------
    # GET ACTUAL DEPTH RANGE
    # --------------------------------------------------
    pred_min = np.nanmin(pred_norm)
    pred_max = np.nanmax(pred_norm)

    gt_min = np.nanmin(gt_norm)
    gt_max = np.nanmax(gt_norm)

    zmin = min(pred_min, gt_min)
    zmax = max(pred_max, gt_max)

    # --------------------------------------------------
    # LAYOUT
    # --------------------------------------------------
    fig.update_layout(
        title=title,
        height=800,
        width=1600,

        scene=dict(
            camera=camera,
            aspectmode='manual',
            aspectratio=dict(x=1, y=1, z=0.5),

            xaxis_title='X',
            yaxis_title='Y',
            zaxis_title='Actual Depth',

            zaxis=dict(
                range=[zmin, zmax]
            )
        ),

        scene2=dict(
            camera=camera,
            aspectmode='manual',
            aspectratio=dict(x=1, y=1, z=0.5),

            xaxis_title='X',
            yaxis_title='Y',
            zaxis_title='Actual Depth',

            zaxis=dict(
                range=[zmin, zmax]
            )
        )
    )

    # --------------------------------------------------
    # SAVE
    # --------------------------------------------------
    fig.write_html(save_path)

    print(f"Saved 3D HTML: {save_path}")

# --------------------------------------------------
# VISUALIZATION FUNCTION
# --------------------------------------------------
def visualize_fringe_reconstruction(
    model,
    dataloader,
    device,
    network_name="model",
    max_vis=6
):

    model.eval()

    save_dir = f"./visualizations/{network_name}"

    os.makedirs(save_dir, exist_ok=True)

    shown = 0

    with torch.no_grad():

        for batch in dataloader:

            # --------------------------------------------------
            # LOAD BATCH
            # --------------------------------------------------
            x = batch["image"].to(device)

            y = batch["k"].to(device)

            mask_gt = batch["mask"].to(device)

            # --------------------------------------------------
            # MODEL OUTPUT
            # --------------------------------------------------
            # out = model(x)

            # logits = (
            #     out[0]
            #     if isinstance(out, (list, tuple))
            #     else out
            # )

            out = model(x)

            if isinstance(out, (list, tuple)):
                logits = out[0]      # Decoder A
                reg_out = out[1]     # Decoder B
            else:
                logits = out
                reg_out = None

            num_classes = logits.shape[1]

            # --------------------------------------------------
            # HARD + SOFT PREDICTION
            # --------------------------------------------------
            k_pred = torch.argmax(logits, dim=1)

            probs = torch.softmax(logits, dim=1)

            classes = torch.arange(
                num_classes,
                device=device,
                dtype=torch.float32
            ).view(1, num_classes, 1, 1)

            k_soft = (probs * classes).sum(dim=1)

            # --------------------------------------------------
            # INPUT CHANNELS
            # --------------------------------------------------
            phi_wrapped = x[:, 0]

            grad = x[:, 1]

            mask = x[:, 2]

            # # --------------------------------------------------
            # # PHASE RECOVERY
            # # --------------------------------------------------
            # pred_phase = (
            #     phi_wrapped + 2 * math.pi * k_pred.float()
            # )

            if reg_out is not None:

                pred_phase = reg_out.squeeze(1)

            else:

                pred_phase = (
                    phi_wrapped + 2 * math.pi * k_pred.float()
                )

            gt_phase = (
                phi_wrapped + 2 * math.pi * y.float()
            )

            # --------------------------------------------------
            # PRED PHASE
            # --------------------------------------------------
            # pred_phase = (
            #     phi_wrapped + 2 * math.pi * k_soft
            # )

            # # --------------------------------------------------
            # # GT DEPTH
            # # --------------------------------------------------
            # gt_phase = batch["depth_inv"].to(device)
        
            # --------------------------------------------------
            # TO CPU
            # --------------------------------------------------
            x_np = x.cpu().numpy()

            y_np = y.cpu().numpy()

            k_pred_np = k_pred.cpu().numpy()

            pred_phase_np = pred_phase.cpu().numpy()

            gt_phase_np = gt_phase.cpu().numpy()

            mask_np = mask_gt.cpu().numpy()

            # --------------------------------------------------
            # LOOP INSIDE BATCH
            # --------------------------------------------------
            for b in range(x.shape[0]):

                if shown >= max_vis:
                    return

                # --------------------------------------------------
                # INPUTS
                # --------------------------------------------------
                wrapped = x_np[b, 0]

                grad_np = x_np[b, 1]

                mask_img = mask_np[b]

                gt_k = y_np[b]

                pred_k = k_pred_np[b]

                pred_phi = pred_phase_np[b]

                gt_phi = gt_phase_np[b]

                # --------------------------------------------------
                # APPLY MASK
                # --------------------------------------------------
                wrapped[mask_img == 0] = 0

                grad_np[mask_img == 0] = 0

                gt_k[mask_img == 0] = 0

                pred_k[mask_img == 0] = 0

                pred_phi[mask_img == 0] = 0

                gt_phi[mask_img == 0] = 0

                # --------------------------------------------------
                # K ERROR
                # --------------------------------------------------
                k_err = (
                    pred_k != gt_k
                ).astype(np.float32)

                k_err[mask_img == 0] = 0

                # --------------------------------------------------
                # DICE SCORE
                # --------------------------------------------------
                intersection = np.sum(
                    (pred_k == gt_k) & (mask_img > 0)
                )

                union = (
                    np.sum(mask_img > 0) * 2
                )

                dice_score = (
                    2 * intersection
                ) / (union + 1e-8)

                # --------------------------------------------------
                # PHASE DIFFERENCE
                # --------------------------------------------------
                phase_diff = np.abs(
                    pred_phi - gt_phi
                )

                phase_diff[mask_img == 0] = 0

                # --------------------------------------------------
                # RMSE
                # --------------------------------------------------
                diff = pred_phi - gt_phi

                rmse = np.sqrt(
                    np.mean(diff**2) + 1e-8
                )

                # --------------------------------------------------
                # PLOT
                # --------------------------------------------------
                plt.figure(figsize=(18, 10))

                plt.subplot(241)
                plt.title("Wrapped Phase")
                plt.imshow(wrapped, cmap="jet")
                plt.colorbar()

                plt.subplot(242)
                plt.title("Gradient")
                plt.imshow(grad_np, cmap="gray")
                plt.colorbar()

                from matplotlib.patches import Patch

                # --------------------------------------------------
                # GT K
                # --------------------------------------------------
                plt.subplot(243)
                plt.title("GT k")

                im1 = plt.imshow(
                    gt_k,
                    cmap="gist_ncar",
                    interpolation="nearest",
                    vmin=0,
                    vmax=num_classes - 1
                )

                # --------------------------------------------------
                # LEGEND FOR GT K
                # --------------------------------------------------
                colors_gt = [
                    im1.cmap(im1.norm(i))
                    for i in range(num_classes)
                ]

                legend_gt = [
                    Patch(facecolor=colors_gt[i], label=f"Class {i}")
                    for i in range(num_classes)
                ]

                plt.legend(
                    handles=legend_gt,
                    bbox_to_anchor=(1.05, 1),
                    loc='upper left',
                    fontsize=7
                )

                # --------------------------------------------------
                # PRED K
                # --------------------------------------------------
                plt.subplot(244)
                plt.title("Pred k")

                im2 = plt.imshow(
                    pred_k,
                    cmap="gist_ncar",
                    interpolation="nearest",
                    vmin=0,
                    vmax=num_classes - 1
                )

                # --------------------------------------------------
                # LEGEND FOR PRED K
                # --------------------------------------------------
                colors_pred = [
                    im2.cmap(im2.norm(i))
                    for i in range(num_classes)
                ]

                legend_pred = [
                    Patch(facecolor=colors_pred[i], label=f"Class {i}")
                    for i in range(num_classes)
                ]

                plt.legend(
                    handles=legend_pred,
                    bbox_to_anchor=(1.05, 1),
                    loc='upper left',
                    fontsize=7
                )
                plt.subplot(245)
                plt.title(
                    f"k Error | Dice={dice_score:.4f}"
                )
                plt.imshow(k_err, cmap="hot")
                plt.colorbar()

                plt.subplot(246)
                plt.title("GT Phase")
                plt.imshow(gt_phi, cmap="jet")
                plt.colorbar()

                plt.subplot(247)
                plt.title("Pred Phase")
                plt.imshow(pred_phi, cmap="jet")
                plt.colorbar()

                plt.subplot(248)
                plt.title(f"Phase Diff | RMSE={rmse:.4f}")
                plt.imshow(phase_diff, cmap="hot")
                plt.colorbar()

                plt.tight_layout()

                # --------------------------------------------------
                # SAVE IMAGE
                # --------------------------------------------------
                save_path = os.path.join(
                    save_dir,
                    f"sample_{shown+1}.png"
                )

                plt.savefig(
                    save_path,
                    dpi=180,
                    bbox_inches="tight"
                )

                plt.close()

                print(f"Saved: {save_path}")

                # --------------------------------------------------
                # SAVE 3D HTML
                # --------------------------------------------------
                html_path = os.path.join(
                    save_dir,
                    f"sample_{shown+1}_3d.html"
                )

                save_3d_phase_html(
                    pred_phase=pred_phi,
                    gt_phase=gt_phi,
                    mask=mask_img,
                    save_path=html_path,
                    title=f"Sample {shown+1} 3D Reconstruction"
                )

                shown += 1