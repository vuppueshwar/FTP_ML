import os
import cv2
import torch
import numpy as np

from torch.utils.data import Dataset
from pathlib import Path
from typing import List, Optional, Tuple, Callable

class PhaseDepthDataset(Dataset):
    def __init__(self,
                 mode: str,
                 base_path: str = "/Data4/EE24M308/phase_data_shadow",
                 img_transform: Optional[Callable] = None,
                 depth_transform: Optional[Callable] = None,
                 ) -> None:
        """
        Dataset for Phase Depth Regression.
        
        Directory structure expected:
            base_path/
              {mode}/
                {object_name}/
                  images/
                    {AXIS}_{ANGLE}/
                      ref_0.tif   <-- only this is used as input
                  depths/
                    depth_{AXIS}_{ANGLE}.npy  <-- regression target
        
        Args:
            mode          : 'train', 'val', or 'test'
            base_path     : root directory of the dataset
            img_transform : transform applied to the input image tensor
            depth_transform: transform applied to the depth tensor
        """
        self.base_path = Path(base_path) / mode
        self.img_transform   = img_transform
        self.depth_transform = depth_transform

        # Build list of (image_path, depth_path) pairs
        self.samples: List[Tuple[Path, Path]] = []
        self._build_sample_list()

    def _build_sample_list(self) -> None:
        """
        Walk through every object folder and collect
        (ref_0.tif path, corresponding depth .npy path) pairs.
        """
        for obj_dir in sorted(self.base_path.iterdir()):
            if not obj_dir.is_dir():
                continue

            images_dir = obj_dir / "images"
            depths_dir = obj_dir / "depths"

            if not images_dir.exists() or not depths_dir.exists():
                continue

            for angle_dir in sorted(images_dir.iterdir()):
                if not angle_dir.is_dir():
                    continue

                img_path = angle_dir / "ref_0.tif"
                if not img_path.exists():
                    continue

                # angle_dir.name is like  'X_0', 'Y_135', 'Z_270'
                axis_angle     = angle_dir.name          # e.g. "X_0"
                depth_filename = f"depth_{axis_angle}.npy"  # e.g. "depth_X_0.npy"
                depth_path     = depths_dir / depth_filename

                if not depth_path.exists():
                    continue

                self.samples.append((img_path, depth_path))

    def __len__(self) -> int:
        return len(self.samples)

    def get_path(self, idx: int) -> Tuple[Path, Path]:
        return self.samples[idx]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path, depth_path = self.samples[idx]

        # ── Load image (ref_0.tif) ──────────────────────────────────────────
        img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"Could not read image: {img_path}")

        img = img.astype(np.float32)

        # If multi-channel (e.g. RGB/RGBA tif), convert to grayscale
        if img.ndim == 3:
            img = img.mean(axis=2)   # (H, W)

        img = img[None, :, :]        # (1, H, W)

        # ── Load depth (.npy) ───────────────────────────────────────────────
        depth = np.load(str(depth_path)).astype(np.float32)  # (H, W) or (1, H, W)
        if depth.ndim == 2:
            depth = depth[None, :, :]  # (1, H, W)

        # ── Apply transforms ────────────────────────────────────────────────
        if self.img_transform:
            img = self.img_transform(img)
        if self.depth_transform:
            depth = self.depth_transform(depth)
        depth_inv =depth.max() - depth
        seg_gt = torch.zeros_like(depth_inv).long()

        return img, seg_gt, depth_inv
        # return img, depth_inv  


# ── Quick sanity check ──────────────────────────────────────────────────────
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import torchvision.transforms as T

    img_transform = T.Compose([
        T.Lambda(lambda x: torch.from_numpy(x).float())
    ])

    depth_transform = T.Compose([
        T.Lambda(lambda x: torch.from_numpy(x).float()),
    ])

    dataset = PhaseDepthDataset(
        mode="train",
        base_path="/Data4/EE24M308/phase_data_shadow",
        img_transform=img_transform,
        depth_transform=depth_transform,
    )

    print(f"Total samples: {len(dataset)}")
    img, depth = dataset[0]
    print(f"Image  shape : {img.shape},  min={img.min():.3f}, max={img.max():.3f}")
    print(f"Depth  shape : {depth.shape}, min={depth.min():.3f}, max={depth.max():.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].imshow(img[0].numpy(), cmap="gray")
    axes[0].set_title("Input: ref_0.tif")
    axes[0].axis("off")

    im = axes[1].imshow(depth[0].numpy(), cmap="turbo")
    axes[1].set_title("Target: Depth Map")
    axes[1].axis("off")
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig("sanity_check.png", dpi=100)
    plt.show()