# # # import os
# # # import numpy as np
# # # import torch
# # # from torch.utils.data import Dataset

# # # PI = np.pi


# # # def wrap_phase(phi):
# # #     return np.arctan2(np.sin(phi), np.cos(phi))


# # # class SAMPhaseDataset(Dataset):
# # #     def __init__(self, root, split="train", k_shift=1):
# # #         self.samples = []
# # #         self.root = os.path.join(root, split)
# # #         self.k_shift = k_shift

# # #         for obj in sorted(os.listdir(self.root)):
# # #             sample_dir = os.path.join(self.root, obj)

# # #             if not os.path.isdir(sample_dir):
# # #                 continue

# # #             self.samples.append(sample_dir)

# # #             if not os.path.isdir(depth_dir):
# # #                 continue

# # #             for f in sorted(os.listdir(depth_dir)):
# # #                 if f.startswith("depth_") and f.endswith(".npy"):
# # #                     self.samples.append(os.path.join(depth_dir, f))

# # #         print(f"[SAMPhaseDataset] {split} samples:", len(self.samples))

# # #     def __len__(self):
# # #         return len(self.samples)

# # #     def __getitem__(self, idx):

# # #         sample_dir = self.samples[idx]

# # #         # -------------------------------
# # #         # LOAD 4 PHASE SHIFTED IMAGES
# # #         # -------------------------------
# # #         I0   = np.load(os.path.join(sample_dir, "I0.npy")).astype(np.float32)
# # #         I90  = np.load(os.path.join(sample_dir, "I90.npy")).astype(np.float32)
# # #         I180 = np.load(os.path.join(sample_dir, "I180.npy")).astype(np.float32)
# # #         I270 = np.load(os.path.join(sample_dir, "I270.npy")).astype(np.float32)

# # #         # Normalize (important)
# # #         I0 /= 255.0
# # #         I90 /= 255.0
# # #         I180 /= 255.0
# # #         I270 /= 255.0

# # #         # -------------------------------
# # #         # PSP PHASE
# # #         # -------------------------------
# # #         phi_wrapped = np.arctan2(I270 - I90, I0 - I180)

# # #         # -------------------------------
# # #         # LOAD GROUND TRUTH k
# # #         # -------------------------------
# # #         k = np.load(os.path.join(sample_dir, "k.npy")).astype(np.int32)

# # #         # -------------------------------
# # #         # MASK (simple)
# # #         # -------------------------------
# # #         mask = (np.abs(phi_wrapped) > 0).astype(np.float32)

# # #         # -------------------------------
# # #         # GRADIENT
# # #         # -------------------------------
# # #         gx, gy = np.gradient(phi_wrapped)
# # #         grad_mag = np.sqrt(gx**2 + gy**2)
# # #         grad_mag = grad_mag / (grad_mag.max() + 1e-8)

# # #         # -------------------------------
# # #         # INPUT (BETTER REPRESENTATION)
# # #         # -------------------------------
# # #         sin_phi = np.sin(phi_wrapped)
# # #         cos_phi = np.cos(phi_wrapped)

# # #         input_3ch = np.stack([
# # #             sin_phi,
# # #             cos_phi,
# # #             grad_mag
# # #         ], axis=0)

# # #         # -------------------------------
# # #         # EDGE MASK (same logic)
# # #         # -------------------------------
# # #         gy_k, gx_k = np.gradient(k.astype(np.float32))
# # #         edge_mask = ((np.abs(gx_k) + np.abs(gy_k)) > 0).astype(np.float32)
# # #         edge_mask = edge_mask * mask

# # #         return (
# # #             torch.from_numpy(input_3ch).float(),
# # #             torch.from_numpy(mask).long(),
# # #             torch.from_numpy(k).long(),
# # #             torch.from_numpy(grad_mag).float(),
# # #             torch.from_numpy(phi_wrapped).float(),
# # #             torch.from_numpy(edge_mask).float()
# # #         )

# # # phase_wrapping.py

# # # import numpy as np
# # # import torch

# # # PI = np.pi

# # # def wrap_phase(phi):
# # #     return np.arctan2(np.sin(phi), np.cos(phi))


# # # def phase_wrapping_block(D, R, phi_gt):

# # #     D0, D90, D180, D270 = D
# # #     R0, R90, R180, R270 = R

# # #     # -------------------------------
# # #     # PSP
# # #     # -------------------------------
# # #     phi_ref = np.arctan2(R270 - R90, R0 - R180)
# # #     phi_def = np.arctan2(D270 - D90, D0 - D180)

# # #     phi_wrapped = wrap_phase(5*(phi_def - phi_ref))

# # #     # -------------------------------
# # #     # MASK
# # #     # -------------------------------
# # #     phi_gt = phi_gt.max() - phi_gt
# # #     mask = (phi_gt > 0).astype(np.float32)

# # #     # -------------------------------
# # #     # GRADIENT
# # #     # -------------------------------
# # #     gx, gy = np.gradient(phi_wrapped)
# # #     grad = np.sqrt(gx**2 + gy**2)
# # #     grad = grad / (grad.max() + 1e-8)

# # #     # -------------------------------
# # #     # FINAL INPUT
# # #     # -------------------------------
# # #     input_tensor = np.stack([
# # #         phi_wrapped,
# # #         grad,
# # #         mask
# # #     ], axis=0)

# # #     return input_tensor, phi_wrapped, mask

# # import numpy as np
# # from scipy.ndimage import gaussian_filter

# # PI = np.pi


# # def wrap_phase(phi):
# #     return np.arctan2(np.sin(phi), np.cos(phi))


# # def psp_function(R0, R90, R180, R270, D0, D90, D180, D270):
# #     phi_ref = np.arctan2(R270 - R90, R0 - R180)
# #     phi_def = np.arctan2(D270 - D90, D0 - D180)
# #     return phi_ref, phi_def


# # def phase_wrapping_block(D, R, phi_gt):

# #     D0, D90, D180, D270 = D
# #     R0, R90, R180, R270 = R

# #     # --------------------------------------------------
# #     # STEP 1: PSP Phase Computation (MATLAB exact)
# #     # --------------------------------------------------
# #     phi_ref, phi_def = psp_function(R0, R90, R180, R270,
# #                                     D0, D90, D180, D270)

# #     # --------------------------------------------------
# #     # STEP 2: Remove carrier (MATLAB exact — NO multiplier)
# #     # --------------------------------------------------
# #     phi_wrapped = wrap_phase(phi_def - phi_ref)

# #     # --------------------------------------------------
# #     # STEP 3: Mask from ground truth depth
# #     # --------------------------------------------------
# #     phi_gt_inv = phi_gt.max() - phi_gt
# #     mask = (phi_gt_inv > 0).astype(np.float32)

# #     # --------------------------------------------------
# #     # FIX 1: Zero out background using mask
# #     # Background phase offset (~π) gets removed here
# #     # --------------------------------------------------
# #     phi_wrapped_masked = phi_wrapped * mask

# #     # --------------------------------------------------
# #     # FIX 2: Compute gradient on MASKED phase only
# #     # Prevents boundary jumps dominating normalization
# #     # --------------------------------------------------
# #     gx, gy = np.gradient(phi_wrapped_masked)
# #     grad = np.sqrt(gx**2 + gy**2)
# #     grad = grad * mask                          # keep inside object only
# #     grad = grad / (grad.max() + 1e-8)          # normalize

# #     # --------------------------------------------------
# #     # Stack input tensor [3, H, W]
# #     # --------------------------------------------------
# #     input_tensor = np.stack([
# #         phi_wrapped_masked,   # ch0: masked wrapped phase
# #         grad,                  # ch1: masked gradient
# #         mask                   # ch2: object mask
# #     ], axis=0).astype(np.float32)

# #     return input_tensor, phi_wrapped_masked, mask

# # import cv2
# # import matplotlib.pyplot as plt

# # def main():

# #     # -------------------------------
# #     # LOAD DEFORMED IMAGES
# #     # -------------------------------
# #     img_dir = "/mnt/DATA/TIH/Desktop/GenDATA12/phase_data/test/dumbell/images/X_0"

# #     D0   = cv2.imread(f"{img_dir}/ref_0.tif", 0).astype(np.float32) / 255.0
# #     D90  = cv2.imread(f"{img_dir}/ref_90.tif", 0).astype(np.float32) / 255.0
# #     D180 = cv2.imread(f"{img_dir}/ref_180.tif", 0).astype(np.float32) / 255.0
# #     D270 = cv2.imread(f"{img_dir}/ref_270.tif", 0).astype(np.float32) / 255.0

# #     # -------------------------------
# #     # LOAD REFERENCE IMAGES
# #     # -------------------------------
# #     ref_dir = "/mnt/DATA/TIH/Desktop/GenDATA12/ref/blender"

# #     R0   = cv2.imread(f"{ref_dir}/ref_0.tif", 0).astype(np.float32) / 255.0
# #     R90  = cv2.imread(f"{ref_dir}/ref_90.tif", 0).astype(np.float32) / 255.0
# #     R180 = cv2.imread(f"{ref_dir}/ref_180.tif", 0).astype(np.float32) / 255.0
# #     R270 = cv2.imread(f"{ref_dir}/ref_270.tif", 0).astype(np.float32) / 255.0

# #     # -------------------------------
# #     # LOAD DEPTH (for mask)
# #     # -------------------------------
# #     depth_path = "/mnt/DATA/TIH/Desktop/GenDATA12/phase_data/test/dumbell/depths/depth_X_0.npy"
# #     phi_gt = np.load(depth_path).astype(np.float32)

# #     # -------------------------------
# #     # CALL PHASE WRAPPING
# #     # -------------------------------
# #     input_tensor, phi_wrapped, mask = phase_wrapping_block(
# #         (D0, D90, D180, D270),
# #         (R0, R90, R180, R270),
# #         phi_gt
# #     )

# #     # -------------------------------
# #     # EXTRACT GRAD
# #     # -------------------------------
# #     grad = input_tensor[1]

# #     # -------------------------------
# #     # COMPUTE EDGE (for visualization)
# #     # -------------------------------
# #     gy, gx = np.gradient(phi_wrapped)
# #     edge = ((np.abs(gx) + np.abs(gy)) > 0.05).astype(np.float32)
# #     edge = edge * mask

# #     # -------------------------------
# #     # PLOTTING
# #     # -------------------------------
# #     plt.figure(figsize=(15,10))

# #     plt.subplot(2,3,1)
# #     plt.imshow(phi_wrapped, cmap='jet')
# #     plt.title("Wrapped Phase")
# #     plt.colorbar()

# #     plt.subplot(2,3,2)
# #     plt.imshow(grad, cmap='jet')
# #     plt.title("Gradient")
# #     plt.colorbar()

# #     plt.subplot(2,3,3)
# #     plt.imshow(mask, cmap='gray')
# #     plt.title("Mask")

# #     plt.subplot(2,3,4)
# #     plt.imshow(edge, cmap='gray')
# #     plt.title("Edge")

# #     plt.subplot(2,3,5)
# #     plt.imshow(D0, cmap='gray')
# #     plt.title("Deformed (0°)")

# #     plt.subplot(2,3,6)
# #     plt.imshow(R0, cmap='gray')
# #     plt.title("Reference (0°)")

# #     plt.tight_layout()
# #     plt.show()


# # # -------------------------------
# # # RUN
# # # -------------------------------
# # if __name__ == "__main__":
# #     main()
# import numpy as np
# from scipy.ndimage import gaussian_filter
# import cv2
# import matplotlib.pyplot as plt

# PI = np.pi


# def wrap_phase(phi):
#     return np.arctan2(np.sin(phi), np.cos(phi))


# def psp_function(R0, R90, R180, R270, D0, D90, D180, D270):
#     phi_ref = np.arctan2(R270 - R90, R0 - R180)
#     phi_def = np.arctan2(D270 - D90, D0 - D180)
#     return phi_ref, phi_def


# def phase_wrapping_block(D, R, phi_gt):

#     D0, D90, D180, D270 = D
#     R0, R90, R180, R270 = R

#     # --------------------------------------------------
#     # STEP 1: PSP Phase Computation (MATLAB exact)
#     # --------------------------------------------------
#     phi_ref, phi_def = psp_function(R0, R90, R180, R270,
#                                     D0, D90, D180, D270)

#     # --------------------------------------------------
#     # STEP 2: Remove carrier (MATLAB exact — NO multiplier)
#     # --------------------------------------------------
#     phi_wrapped = wrap_phase(phi_def - phi_ref)

#     # --------------------------------------------------
#     # STEP 3: Mask from ground truth depth
#     # --------------------------------------------------
#     phi_gt_inv = phi_gt.max() - phi_gt
#     mask = (phi_gt_inv > 0).astype(np.float32)

#     # --------------------------------------------------
#     # FIX: Remove global background phase offset (~π)
#     # Measure mean phase in background and subtract it
#     # so background → 0, object values stay correct
#     # --------------------------------------------------
#     background_mask = (mask == 0)
#     if background_mask.sum() > 0:
#         bg_mean = phi_wrapped[background_mask].mean()
#         phi_wrapped = wrap_phase(phi_wrapped - bg_mean)

#         # Debug print — should print ~0.0 after fix
#         # print(f"[PhaseWrap] Background offset removed: {bg_mean:.4f} rad")

#     # --------------------------------------------------
#     # STEP 4: Zero out background using mask
#     # --------------------------------------------------
#     phi_wrapped_masked = phi_wrapped * mask

#     # --------------------------------------------------
#     # STEP 5: Gradient on masked phase only
#     # --------------------------------------------------
#     gx, gy = np.gradient(phi_wrapped_masked)
#     grad = np.sqrt(gx**2 + gy**2)
#     grad = grad * mask
#     grad = grad / (grad.max() + 1e-8)

#     # --------------------------------------------------
#     # Stack input tensor [3, H, W]
#     #   ch0 — masked wrapped phase
#     #   ch1 — gradient magnitude
#     #   ch2 — object mask
#     # --------------------------------------------------
#     input_tensor = np.stack([
#         phi_wrapped_masked,
#         grad,
#         mask
#     ], axis=0).astype(np.float32)

#     return input_tensor, phi_wrapped_masked, mask


# def main():

#     # -------------------------------
#     # LOAD DEFORMED IMAGES
#     # -------------------------------
#     img_dir = "/mnt/DATA/TIH/Desktop/GenDATA12/phase_data/test/Batman.Pen.Holder/images/X_15"

#     D0   = cv2.imread(f"{img_dir}/ref_0.tif", 0).astype(np.float32) / 255.0
#     D90  = cv2.imread(f"{img_dir}/ref_90.tif", 0).astype(np.float32) / 255.0
#     D180 = cv2.imread(f"{img_dir}/ref_180.tif", 0).astype(np.float32) / 255.0
#     D270 = cv2.imread(f"{img_dir}/ref_270.tif", 0).astype(np.float32) / 255.0

#     # -------------------------------
#     # LOAD REFERENCE IMAGES
#     # -------------------------------
#     ref_dir = "/mnt/DATA/TIH/Desktop/GenDATA12/ref/blender"

#     R0   = cv2.imread(f"{ref_dir}/ref_0.tif", 0).astype(np.float32) / 255.0
#     R90  = cv2.imread(f"{ref_dir}/ref_90.tif", 0).astype(np.float32) / 255.0
#     R180 = cv2.imread(f"{ref_dir}/ref_180.tif", 0).astype(np.float32) / 255.0
#     R270 = cv2.imread(f"{ref_dir}/ref_270.tif", 0).astype(np.float32) / 255.0

#     # -------------------------------
#     # LOAD DEPTH (for mask)
#     # -------------------------------
#     depth_path = "/mnt/DATA/TIH/Desktop/GenDATA12/phase_data/test/Batman.Pen.Holder/depths/depth_X_15.npy"
#     phi_gt = np.load(depth_path).astype(np.float32)

#     # -------------------------------
#     # CALL PHASE WRAPPING
#     # -------------------------------
#     input_tensor, phi_wrapped, mask = phase_wrapping_block(
#         (D0, D90, D180, D270),
#         (R0, R90, R180, R270),
#         phi_gt
#     )

#     # -------------------------------
#     # EXTRACT GRAD
#     # -------------------------------
#     grad = input_tensor[1]

#     # -------------------------------
#     # COMPUTE EDGE
#     # -------------------------------
#     gy, gx = np.gradient(phi_wrapped)
#     edge = ((np.abs(gx) + np.abs(gy)) > 0.05).astype(np.float32)
#     edge = edge * mask

#     # -------------------------------
#     # DIAGNOSTIC PRINT
#     # -------------------------------
#     bg_check = phi_wrapped[mask == 0]
#     obj_check = phi_wrapped[mask == 1]
#     # print(f"[Diagnostic] Background phase mean : {bg_check.mean():.4f}  (should be ~0)")
#     # print(f"[Diagnostic] Object phase mean     : {obj_check.mean():.4f}")
#     # print(f"[Diagnostic] Object phase range    : [{obj_check.min():.4f}, {obj_check.max():.4f}]")

#     # -------------------------------
#     # PLOTTING
#     # -------------------------------
#     plt.figure(figsize=(15, 10))

#     plt.subplot(2, 3, 1)
#     plt.imshow(phi_wrapped, cmap='jet')
#     plt.title("Wrapped Phase (Fixed)")
#     plt.colorbar()

#     plt.subplot(2, 3, 2)
#     plt.imshow(grad, cmap='jet')
#     plt.title("Gradient")
#     plt.colorbar()

#     plt.subplot(2, 3, 3)
#     plt.imshow(mask, cmap='gray')
#     plt.title("Mask")

#     plt.subplot(2, 3, 4)
#     plt.imshow(edge, cmap='gray')
#     plt.title("Edge")

#     plt.subplot(2, 3, 5)
#     plt.imshow(D0, cmap='gray')
#     plt.title("Deformed (0°)")

#     plt.subplot(2, 3, 6)
#     plt.imshow(R0, cmap='gray')
#     plt.title("Reference (0°)")

#     plt.tight_layout()
#     plt.show()


# if __name__ == "__main__":
#     main()

# import numpy as np
# from scipy.ndimage import gaussian_filter
# import cv2
# import matplotlib.pyplot as plt

# PI = np.pi


# def wrap_phase(phi):
#     return np.arctan2(np.sin(phi), np.cos(phi))


# def psp_function(R0, R90, R180, R270, D0, D90, D180, D270):
#     phi_ref = np.arctan2(R270 - R90, R0 - R180)
#     phi_def = np.arctan2(D270 - D90, D0 - D180)
#     return phi_ref, phi_def


# def phase_wrapping_block(D, R, phi_gt):

#     D0, D90, D180, D270 = D
#     R0, R90, R180, R270 = R

#     # --------------------------------------------------
#     # STEP 1: PSP Phase Computation (same)
#     # --------------------------------------------------
#     phi_ref, phi_def = psp_function(R0, R90, R180, R270,
#                                     D0, D90, D180, D270)

#     # --------------------------------------------------
#     # STEP 2: Remove carrier (same logic)
#     # --------------------------------------------------
#     phi_wrapped = phi_def - phi_ref
#     phi_wrapped = np.arctan2(np.sin(phi_wrapped), np.cos(phi_wrapped)).astype(np.float32)

#     # --------------------------------------------------
#     # STEP 3: Mask (same)
#     # --------------------------------------------------
#     phi_gt_inv = phi_gt.max() - phi_gt
#     mask = (phi_gt_inv > 0).astype(np.float32)

#     # --------------------------------------------------
#     # STEP 4: Background phase offset removal (same)
#     # --------------------------------------------------
#     background_mask = (mask == 0)
#     if np.any(background_mask):
#         bg_mean = phi_wrapped[background_mask].mean()
#         phi_wrapped = phi_wrapped - bg_mean
#         phi_wrapped = np.arctan2(np.sin(phi_wrapped), np.cos(phi_wrapped)).astype(np.float32)

#     # --------------------------------------------------
#     # STEP 5: Masked phase
#     # --------------------------------------------------
#     phi_wrapped_masked = phi_wrapped * mask

#     # --------------------------------------------------
#     # STEP 6: FAST Gradient (same meaning, faster)
#     # --------------------------------------------------
#     gx = np.diff(phi_wrapped_masked, axis=1, prepend=0)
#     gy = np.diff(phi_wrapped_masked, axis=0, prepend=0)

#     grad = np.sqrt(gx * gx + gy * gy)
#     grad *= mask
#     grad /= (grad.max() + 1e-8)

#     # --------------------------------------------------
#     # FINAL INPUT (same structure)
#     # --------------------------------------------------
#     input_tensor = np.stack([
#         phi_wrapped_masked,
#         grad,
#         mask
#     ], axis=0).astype(np.float32)

#     return input_tensor, phi_wrapped_masked, mask

import numpy as np

PI = np.pi


def wrap_phase(phi):
    return np.arctan2(np.sin(phi), np.cos(phi))


def psp_function(R0, R90, R180, R270, D0, D90, D180, D270):
    phi_ref = np.arctan2(R270 - R90, R0 - R180)
    phi_def = np.arctan2(D270 - D90, D0 - D180)
    return phi_ref, phi_def


def phase_wrapping_block(D, R, phi_gt):

    D0, D90, D180, D270 = D
    R0, R90, R180, R270 = R

    # --------------------------------------------------
    # STEP 1: PSP Phase Computation
    # --------------------------------------------------
    phi_ref, phi_def = psp_function(R0, R90, R180, R270,
                                    D0, D90, D180, D270)

    # --------------------------------------------------
    # STEP 2: Remove carrier
    # --------------------------------------------------
    phi_wrapped = phi_def - phi_ref
    phi_wrapped = wrap_phase(phi_wrapped).astype(np.float32)

    # --------------------------------------------------
    # STEP 3: Mask — guard against flat/zero depth map
    # --------------------------------------------------
    phi_gt_inv = phi_gt.max() - phi_gt
    mask = (phi_gt_inv > 0).astype(np.float32)

    if mask.sum() == 0:
        raise ValueError(
            "[phase_wrapping_block] Mask is all-zero — "
            "phi_gt may be blank or corrupt."
        )

    # --------------------------------------------------
    # STEP 4: Background phase offset removal
    # --------------------------------------------------
    background_mask = (mask == 0)
    if np.any(background_mask):
        bg_mean = phi_wrapped[background_mask].mean()
        phi_wrapped = wrap_phase(phi_wrapped - bg_mean).astype(np.float32)

    # --------------------------------------------------
    # STEP 5: Masked phase
    # --------------------------------------------------
    phi_wrapped_masked = phi_wrapped * mask

    # --------------------------------------------------
    # STEP 6: Gradient — use np.gradient to avoid boundary artifacts
    # --------------------------------------------------
    gy, gx = np.gradient(phi_wrapped_masked)   # ✅ no prepend artifact
    grad = np.sqrt(gx * gx + gy * gy)
    grad *= mask
    grad /= (grad.max() + 1e-8)

    # --------------------------------------------------
    # FINAL INPUT TENSOR: (3, H, W)
    # --------------------------------------------------
    input_tensor = np.stack([
        phi_wrapped_masked,
        grad,
        mask
    ], axis=0).astype(np.float32)

    # ✅ Return raw phi_wrapped (unmasked) — apply mask in loss, not here
    return input_tensor, phi_wrapped, mask