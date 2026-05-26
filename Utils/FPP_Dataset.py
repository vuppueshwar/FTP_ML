# import os
# import random
# import cv2
# import numpy as np
# import torch
# from torch.utils.data import Dataset
# import torchvision.transforms.functional as TF

# PI = np.pi


# # --------------------------------------------------
# # CORRECT DATASET (ANGLE-BASED)
# # --------------------------------------------------
# class FourStepDataset(Dataset):

#     def __init__(self, root, split="train"):
#         self.root = os.path.join(root, split)
#         self.samples = []

#         for obj in sorted(os.listdir(self.root)):
#             obj_path = os.path.join(self.root, obj)

#             if not os.path.isdir(obj_path):
#                 continue

#             img_root = os.path.join(obj_path, "images")
#             depth_root = os.path.join(obj_path, "depths")

#             if not os.path.isdir(img_root):
#                 continue

#             # 🔥 each folder (X_0, X_15, ...) = one sample
#             for folder in sorted(os.listdir(img_root)):
#                 folder_path = os.path.join(img_root, folder)

#                 if not os.path.isdir(folder_path):
#                     continue

#                 depth_file = os.path.join(depth_root, f"depth_{folder}.npy")

#                 if os.path.isfile(depth_file):
#                     self.samples.append((obj_path, folder))
#                 else:
#                     print(f"[Skipping] {obj}/{folder}")

#         print(f"[FourStepDataset] {split} samples:", len(self.samples))

#     def __len__(self):
#         return len(self.samples)

#     def __getitem__(self, idx):
#         base, folder = self.samples[idx]

#         # -------------------------------
#         # LOAD 4 PHASE SHIFTED IMAGES
#         # -------------------------------
#         img_dir = os.path.join(base, "images", folder)

#         I0 = cv2.imread(os.path.join(img_dir, "ref_0.tif"), 0)
#         I90 = cv2.imread(os.path.join(img_dir, "ref_90.tif"), 0)
#         I180 = cv2.imread(os.path.join(img_dir, "ref_180.tif"), 0)
#         I270 = cv2.imread(os.path.join(img_dir, "ref_270.tif"), 0)

#         if I0 is None:
#             raise ValueError(f"Missing images in {img_dir}")

#         I0 = I0.astype(np.float32) / 255.0
#         I90 = I90.astype(np.float32) / 255.0
#         I180 = I180.astype(np.float32) / 255.0
#         I270 = I270.astype(np.float32) / 255.0

#         # -------------------------------
#         # PSP
#         # -------------------------------
#         phi_wrapped = np.arctan2(I270 - I90, I0 - I180)

#         # -------------------------------
#         # LOAD DEPTH
#         # -------------------------------
#         phi_gt = np.load(os.path.join(base, "depths", f"depth_{folder}.npy")).astype(np.float32)

#         # normalize
#         phi_gt = phi_gt.max() - phi_gt
#         phi_norm = phi_gt / (phi_gt.max() + 1e-8)

#         phi_true = phi_norm * (2 * PI * 5)

#         # -------------------------------
#         # COMPUTE k
#         # -------------------------------
#         k = np.floor((phi_true - phi_wrapped) / (2 * PI)).astype(np.int32)

#         mask = (phi_gt > 0).astype(np.float32)
#         k[mask == 0] = 0

#         return phi_wrapped, k


# # --------------------------------------------------
# # MAIN DATASET (UNCHANGED PIPELINE)
# # --------------------------------------------------
# class KDataset(Dataset):
#     def __init__(
#         self,
#         mode: str,
#         base_path: str,
#         height: int = 512,
#         width: int = 512,
#         k_shift: int = 1,
#         preload_all: bool = False,
#     ):
#         self.mode = mode
#         self.base_path = base_path
#         self.height = height
#         self.width = width
#         self.k_shift = k_shift
#         self.preload_all = preload_all

#         self.dataset = FourStepDataset(
#             root=self.base_path,
#             split=self.mode
#         )

#         if self.preload_all:
#             self.data = [self._load_sample(i) for i in range(len(self.dataset))]

#     def __len__(self):
#         return len(self.dataset)

#     def crop(self, img, k):
#         _, H, W = img.shape

#         if self.mode == "train":
#             top = random.randint(0, H - self.height)
#             left = random.randint(0, W - self.width)

#             img = img[:, top:top + self.height, left:left + self.width]
#             k = k[top:top + self.height, left:left + self.width]

#         else:
#             img = TF.center_crop(img, (self.height, self.width))
#             k = TF.center_crop(k.unsqueeze(0), (self.height, self.width)).squeeze(0)

#         return img, k

#     def _load_sample(self, idx):

#         phi, k = self.dataset[idx]

#         # gradient
#         gx, gy = np.gradient(phi)
#         grad = np.sqrt(gx**2 + gy**2)
#         grad = grad / (grad.max() + 1e-8)

#         # sin/cos encoding
#         sin_phi = np.sin(phi)
#         cos_phi = np.cos(phi)

#         input_3ch = np.stack([sin_phi, cos_phi, grad], axis=0)

#         input_3ch = torch.from_numpy(input_3ch).float()
#         k = torch.from_numpy(k).long()

#         input_3ch, k = self.crop(input_3ch, k)

#         return {
#             "image": input_3ch,
#             "depth": k
#         }

#     def __getitem__(self, idx):
#         if self.preload_all:
#             return self.data[idx]
#         return self._load_sample(idx)

#     def summary(self):
#         sample = self[0]
#         return {
#             "samples": len(self),
#             "image_shape": tuple(sample["image"].shape),
#             "k_shape": tuple(sample["depth"].shape),
#         }

# dataset.py

# import os
# import cv2
# import numpy as np
# import torch
# from torch.utils.data import Dataset
# from Utils.phasewrapping import phase_wrapping_block

# PI = np.pi


# class KDataset(Dataset):
#     def __init__(self, mode="train", base_path=None, height=None, width=None):
#         self.root = os.path.join(base_path, mode)
#         self.samples = []
#         self.ref_dir = "/mnt/DATA/TIH/Desktop/GenDATA12/ref/blender"

#         for obj in sorted(os.listdir(self.root)):
#             obj_path = os.path.join(self.root, obj)

#             if not os.path.isdir(obj_path):
#                 continue

#             img_root = os.path.join(obj_path, "images")
#             depth_root = os.path.join(obj_path, "depths")

#             for folder in sorted(os.listdir(img_root)):
#                 depth_file = os.path.join(depth_root, f"depth_{folder}.npy")

#                 if os.path.isfile(depth_file):
#                     self.samples.append((obj_path, folder))

#         print(f"[Dataset] {mode} samples:", len(self.samples))

#     def __len__(self):
#         return len(self.samples)

#     def __getitem__(self, idx):

#         base, folder = self.samples[idx]

#         img_dir = os.path.join(base, "images", folder)

#         # -------------------------------
#         # LOAD DEFORMED
#         # -------------------------------
#         D0   = cv2.imread(os.path.join(img_dir, "ref_0.tif"), 0).astype(np.float32) / 255.0
#         D90  = cv2.imread(os.path.join(img_dir, "ref_90.tif"), 0).astype(np.float32) / 255.0
#         D180 = cv2.imread(os.path.join(img_dir, "ref_180.tif"), 0).astype(np.float32) / 255.0
#         D270 = cv2.imread(os.path.join(img_dir, "ref_270.tif"), 0).astype(np.float32) / 255.0

#         # -------------------------------
#         # LOAD REFERENCE
#         # -------------------------------
#         R0   = cv2.imread(os.path.join(self.ref_dir, "ref_0.tif"), 0).astype(np.float32) / 255.0
#         R90  = cv2.imread(os.path.join(self.ref_dir, "ref_90.tif"), 0).astype(np.float32) / 255.0
#         R180 = cv2.imread(os.path.join(self.ref_dir, "ref_180.tif"), 0).astype(np.float32) / 255.0
#         R270 = cv2.imread(os.path.join(self.ref_dir, "ref_270.tif"), 0).astype(np.float32) / 255.0

#         # -------------------------------
#         # LOAD DEPTH
#         # -------------------------------
#         phi_gt = np.load(os.path.join(base, "depths", f"depth_{folder}.npy")).astype(np.float32)

#         # -------------------------------
#         # COMPUTE k (DO IN DATALOADER ✔)
#         # -------------------------------
#         phi_tmp = phi_gt.max() - phi_gt
#         phi_norm = phi_tmp / (phi_tmp.max() + 1e-8)
#         phi_true = phi_norm * (2 * PI * 5)

#         phi_wrapped_tmp = np.arctan2(np.sin(phi_true), np.cos(phi_true))

#         k = np.round((phi_true - phi_wrapped_tmp) / (2 * PI)).astype(np.int32)

#         # -------------------------------
#         # CALL PHASE WRAPPING BLOCK ✔
#         # -------------------------------
#         input_tensor, phi_wrapped, mask = phase_wrapping_block(
#             (D0, D90, D180, D270),
#             (R0, R90, R180, R270),
#             phi_gt
#         )

#         # -------------------------------
#         # EDGE MASK
#         # -------------------------------
#         gy_k, gx_k = np.gradient(k.astype(np.float32))
#         edge = ((np.abs(gx_k) + np.abs(gy_k)) > 0).astype(np.float32)
#         edge = edge * mask

#         return {
#             "image": torch.from_numpy(input_tensor).float(),
#             "k": torch.from_numpy(k).long(),
#             "mask": torch.from_numpy(mask).float(),
#             "edge": torch.from_numpy(edge).float(),
#             "phi_wrapped": torch.from_numpy(phi_wrapped).float()
#         }

# import os
# import cv2
# import numpy as np
# import torch
# from torch.utils.data import Dataset
# from Utils.phasewrapping import phase_wrapping_block

# PI = np.pi


# class KDataset(Dataset):
#     def __init__(self, mode="train", base_path=None, height=None, width=None):
#         self.root = os.path.join(base_path, mode)
#         self.samples = []
#         self.ref_dir = "/mnt/DATA/TIH/Desktop/GenDATA12/ref/blender"

#         # -----------------------------------------------
#         # CACHE REFERENCE IMAGES ONCE (not per sample)
#         # -----------------------------------------------
#         self.R0   = cv2.imread(os.path.join(self.ref_dir, "ref_0.tif"), 0).astype(np.float32) / 255.0
#         self.R90  = cv2.imread(os.path.join(self.ref_dir, "ref_90.tif"), 0).astype(np.float32) / 255.0
#         self.R180 = cv2.imread(os.path.join(self.ref_dir, "ref_180.tif"), 0).astype(np.float32) / 255.0
#         self.R270 = cv2.imread(os.path.join(self.ref_dir, "ref_270.tif"), 0).astype(np.float32) / 255.0

#         print(f"[Dataset] Reference images cached from: {self.ref_dir}")

#         for obj in sorted(os.listdir(self.root)):
#             obj_path = os.path.join(self.root, obj)

#             if not os.path.isdir(obj_path):
#                 continue

#             img_root   = os.path.join(obj_path, "images")
#             depth_root = os.path.join(obj_path, "depths")

#             for folder in sorted(os.listdir(img_root)):
#                 depth_file = os.path.join(depth_root, f"depth_{folder}.npy")

#                 if os.path.isfile(depth_file):
#                     self.samples.append((obj_path, folder))

#         print(f"[Dataset] {mode} samples: {len(self.samples)}")

#     def __len__(self):
#         return len(self.samples)

#     def __getitem__(self, idx):

#         base, folder = self.samples[idx]
#         img_dir = os.path.join(base, "images", folder)

#         # -------------------------------
#         # LOAD DEFORMED (per sample)
#         # -------------------------------
#         D0   = cv2.imread(os.path.join(img_dir, "ref_0.tif"), 0).astype(np.float32) / 255.0
#         D90  = cv2.imread(os.path.join(img_dir, "ref_90.tif"), 0).astype(np.float32) / 255.0
#         D180 = cv2.imread(os.path.join(img_dir, "ref_180.tif"), 0).astype(np.float32) / 255.0
#         D270 = cv2.imread(os.path.join(img_dir, "ref_270.tif"), 0).astype(np.float32) / 255.0

#         # -------------------------------
#         # USE CACHED REFERENCE (no file I/O)
#         # -------------------------------
#         R0, R90, R180, R270 = self.R0, self.R90, self.R180, self.R270

#         # -------------------------------
#         # LOAD DEPTH
#         # -------------------------------
#         phi_gt = np.load(
#             os.path.join(base, "depths", f"depth_{folder}.npy")
#         ).astype(np.float32)

#         # -------------------------------
#         # COMPUTE k
#         # -------------------------------
#         phi_tmp  = phi_gt.max() - phi_gt
#         phi_norm = phi_tmp / (phi_tmp.max() + 1e-8)
#         phi_true = phi_norm * (2 * PI * 5)

#         phi_wrapped_tmp = np.arctan2(np.sin(phi_true), np.cos(phi_true))
#         k = np.round((phi_true - phi_wrapped_tmp) / (2 * PI)).astype(np.int32)

#         # -------------------------------
#         # PHASE WRAPPING BLOCK
#         # -------------------------------
#         input_tensor, phi_wrapped, mask = phase_wrapping_block(
#             (D0,  D90,  D180,  D270),
#             (R0,  R90,  R180,  R270),
#             phi_gt
#         )

#         # -------------------------------
#         # EDGE MASK
#         # -------------------------------
#         gy_k, gx_k = np.gradient(k.astype(np.float32))
#         edge = ((np.abs(gx_k) + np.abs(gy_k)) > 0).astype(np.float32)
#         edge = edge * mask

#         return {
#             "image":       torch.from_numpy(input_tensor).float(),
#             "k":           torch.from_numpy(k).long(),
#             "mask":        torch.from_numpy(mask).float(),
#             "edge":        torch.from_numpy(edge).float(),
#             "phi_wrapped": torch.from_numpy(phi_wrapped).float()
#         }

# import os
# import cv2
# import numpy as np
# import torch
# from torch.utils.data import Dataset
# from Utils.phasewrapping import phase_wrapping_block

# PI = np.pi


# class KDataset(Dataset):
#     def __init__(self, mode="train", base_path=None, height=None, width=None):
#         self.root = os.path.join(base_path, mode)
#         self.samples = []

#         self.ref_dir = "/mnt/DATA/TIH/Desktop/GenDATA12/ref/blender"

#         # -----------------------------------------------
#         # CACHE REFERENCE IMAGES (once)
#         # -----------------------------------------------
#         self.R = [
#             cv2.imread(os.path.join(self.ref_dir, f"ref_{a}.tif"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
#             for a in [0, 90, 180, 270]
#         ]

#         print(f"[Dataset] Reference cached")

#         # -----------------------------------------------
#         # PREBUILD SAMPLE LIST (avoid joins in __getitem__)
#         # -----------------------------------------------
#         for obj in sorted(os.listdir(self.root)):
#             obj_path = os.path.join(self.root, obj)

#             if not os.path.isdir(obj_path):
#                 continue

#             img_root   = os.path.join(obj_path, "images")
#             depth_root = os.path.join(obj_path, "depths")

#             for folder in sorted(os.listdir(img_root)):
#                 img_dir = os.path.join(img_root, folder)
#                 depth_file = os.path.join(depth_root, f"depth_{folder}.npy")

#                 if os.path.isfile(depth_file):
#                     self.samples.append((img_dir, depth_file))

#         print(f"[Dataset] {mode} samples: {len(self.samples)}")

#     def __len__(self):
#         return len(self.samples)

#     def __getitem__(self, idx):

#         img_dir, depth_file = self.samples[idx]

#         # -------------------------------
#         # LOAD DEFORMED (fast path)
#         # -------------------------------
#         D = [
#             cv2.imread(os.path.join(img_dir, f"ref_{a}.tif"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
#             for a in [0, 90, 180, 270]
#         ]

#         R0, R90, R180, R270 = self.R
#         D0, D90, D180, D270 = D

#         # -------------------------------
#         # LOAD DEPTH
#         # -------------------------------
#         phi_gt = np.load(depth_file).astype(np.float32)

#         # -------------------------------
#         # COMPUTE k (same logic)
#         # -------------------------------
#         phi_tmp  = phi_gt.max() - phi_gt
#         phi_norm = phi_tmp / (phi_tmp.max() + 1e-8)
#         phi_true = phi_norm * (2 * PI * 5)

#         phi_wrapped_tmp = np.arctan2(np.sin(phi_true), np.cos(phi_true))
#         k = np.round((phi_true - phi_wrapped_tmp) / (2 * PI)).astype(np.int32)

#         # -------------------------------
#         # PHASE WRAPPING BLOCK (same)
#         # -------------------------------
#         input_tensor, phi_wrapped, mask = phase_wrapping_block(
#             (D0, D90, D180, D270),
#             (R0, R90, R180, R270),
#             phi_gt
#         )

#         # -------------------------------
#         # EDGE MASK
#         # -------------------------------
#         gy_k, gx_k = np.gradient(k.astype(np.float32))
#         edge = ((np.abs(gx_k) + np.abs(gy_k)) > 0).astype(np.float32)
#         edge = edge * mask

#         return {
#             "image": torch.from_numpy(input_tensor).float(),
#             "k": torch.from_numpy(k).long(),
#             "mask": torch.from_numpy(mask).float(),
#             "edge": torch.from_numpy(edge).float(),
#             "phi_wrapped": torch.from_numpy(phi_wrapped).float()
#         }

import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from Utils.phasewrapping import phase_wrapping_block

PI = np.pi


def load_gray(path):
    """Safe grayscale loader — raises clear error if file missing or unreadable."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"[Dataset] Could not read image: {path}")
    return img.astype(np.float32) / 255.0


class KDataset(Dataset):
    def __init__(self, mode="train", base_path=None, height=None, width=None):
        assert base_path is not None, "base_path must be provided"
        
        self.root = os.path.join(base_path, mode)
        self.height = height
        self.width = width
        self.samples = []

        # Reference dir derived from base_path — NOT hardcoded
        self.ref_dir = os.path.join(os.path.dirname(base_path), "ref", "blender")

        # -----------------------------------------------
        # VALIDATE PATHS EARLY
        # -----------------------------------------------
        if not os.path.isdir(self.root):
            raise FileNotFoundError(f"[Dataset] Root not found: {self.root}")
        if not os.path.isdir(self.ref_dir):
            raise FileNotFoundError(f"[Dataset] Reference dir not found: {self.ref_dir}")

        # -----------------------------------------------
        # CACHE REFERENCE IMAGES (with safe loader)
        # -----------------------------------------------
        self.R = [load_gray(os.path.join(self.ref_dir, f"ref_{a}.tif")) for a in [0, 90, 180, 270]]
        print(f"[Dataset] Reference images cached from: {self.ref_dir}")

        # -----------------------------------------------
        # PREBUILD SAMPLE LIST
        # -----------------------------------------------
        for obj in sorted(os.listdir(self.root)):
            obj_path = os.path.join(self.root, obj)
            if not os.path.isdir(obj_path):
                continue

            img_root   = os.path.join(obj_path, "images")
            depth_root = os.path.join(obj_path, "depths")

            if not os.path.isdir(img_root):      # ✅ guard added
                print(f"[Dataset] Skipping {obj}: no 'images/' subfolder")
                continue

            for folder in sorted(os.listdir(img_root)):
                img_dir    = os.path.join(img_root, folder)
                depth_file = os.path.join(depth_root, f"depth_{folder}.npy")

                # ✅ Check all 4 images AND depth exist before adding
                imgs_ok = all(
                    os.path.isfile(os.path.join(img_dir, f"ref_{a}.tif"))
                    for a in [0, 90, 180, 270]
                )
                if imgs_ok and os.path.isfile(depth_file):
                    self.samples.append((img_dir, depth_file))
                else:
                    print(f"[Dataset] Skipping incomplete sample: {img_dir}")

        print(f"[Dataset] {mode} samples: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_dir, depth_file = self.samples[idx]

        # Safe load deformed images
        D = [load_gray(os.path.join(img_dir, f"ref_{a}.tif")) for a in [0, 90, 180, 270]]

        R0, R90, R180, R270 = self.R
        D0, D90, D180, D270 = D

        # Load depth
        phi_gt = np.load(depth_file).astype(np.float32)

        # ✅ Resize all images if height/width specified (ensures consistent batch sizes)
        if self.height and self.width:
            size = (self.width, self.height)
            R0, R90, R180, R270 = [cv2.resize(r, size) for r in [R0, R90, R180, R270]]
            D0, D90, D180, D270 = [cv2.resize(d, size) for d in [D0, D90, D180, D270]]
            phi_gt = cv2.resize(phi_gt, size)

        # Compute k
        phi_tmp  = phi_gt.max() - phi_gt
        phi_norm = phi_tmp / (phi_tmp.max() + 1e-8)
        phi_true = phi_norm * (2 * PI * 5)

        phi_wrapped_tmp = np.arctan2(np.sin(phi_true), np.cos(phi_true))
        k = np.round((phi_true - phi_wrapped_tmp) / (2 * PI)).astype(np.int32)

        # Phase wrapping block
        input_tensor, phi_wrapped, mask = phase_wrapping_block(
            (D0, D90, D180, D270),
            (R0, R90, R180, R270),
            phi_gt
        )

        # Edge mask
        gy_k, gx_k = np.gradient(k.astype(np.float32))
        edge = ((np.abs(gx_k) + np.abs(gy_k)) > 0).astype(np.float32)
        edge = edge * mask

        return {
            "image":       torch.from_numpy(input_tensor).float(),
            "k":           torch.from_numpy(k).long(),
            "mask":        torch.from_numpy(mask).float(),
            "edge":        torch.from_numpy(edge).float(),
            "phi_wrapped": torch.from_numpy(phi_wrapped).float()
        }