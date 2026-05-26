import os
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

PI = np.pi

class KDataset(Dataset):

    def __init__(self, mode="train", base_path=None, **kwargs):

        self.root = os.path.join(base_path, mode)

        # Grab target crop size
        self.img_size = kwargs.get('img_size', 512)

        self.samples = []

        # ==========================================
        # LOOP OVER OBJECTS
        # ==========================================
        for obj in sorted(os.listdir(self.root)):

            obj_root = os.path.join(self.root, obj)

            if not os.path.isdir(obj_root):
                continue

            image_root = os.path.join(obj_root, "images")
            depth_root = os.path.join(obj_root, "depths")

            if not os.path.exists(image_root):
                continue

            if not os.path.exists(depth_root):
                continue

            # ==========================================
            # LOOP OVER VIEW FOLDERS
            # Example:
            # X_0, X_15, Y_30 ...
            # ==========================================
            for view in sorted(os.listdir(image_root)):

                view_path = os.path.join(image_root, view)

                if not os.path.isdir(view_path):
                    continue

                # ==========================================
                # FIND INPUT FILE
                # ==========================================
                mat_files = [
                    f for f in os.listdir(view_path)
                    if f.endswith(".mat")
                ]

                if len(mat_files) == 0:
                    continue

                mat_path = os.path.join(view_path, mat_files[0])

                # ==========================================
                # FIND DEPTH FILE
                # ==========================================
                depth_file = f"depth_{view}.npy"

                depth_path = os.path.join(
                    depth_root,
                    depth_file
                )

                if os.path.exists(depth_path):
                    self.samples.append((mat_path, depth_path))

        print(f"Samples: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):

        mat_path, depth_path = self.samples[idx]

        # -----------------------------
        # LOAD INPUT (Channels 0 and 1)
        # -----------------------------
        with h5py.File(mat_path, 'r') as f:
            data = f['input_tensor'][:]

        data = np.squeeze(data)

        # Transpose (2, 1, 0) moves channels to front AND swaps W and H back.
        if data.shape[0] != 2:
            data = np.transpose(data, (2, 1, 0))

        x = data.astype(np.float32)

        # -----------------------------
        # LOAD DEPTH
        # -----------------------------
        depth = np.load(depth_path).astype(np.float32)

        # ==========================================
        # ✂️ CENTER CROP TO 512x512
        # ==========================================
        _, H, W = x.shape
        crop_size = self.img_size

        # Calculate starting coordinates for the center crop
        start_y = max(0, (H - crop_size) // 2)
        start_x = max(0, (W - crop_size) // 2)

        # Apply the crop
        x = x[:, start_y : start_y + crop_size, start_x : start_x + crop_size]
        depth = depth[start_y : start_y + crop_size, start_x : start_x + crop_size]

        # -----------------------------
        # K FROM DEPTH (Now calculates on 512x512)
        # -----------------------------
        depth_inv = depth.max() - depth
        print("Depth max:", depth.max(), "Depth min:", depth.min(), "Depth inv max:", depth_inv.max(), "Depth inv min:", depth_inv.min())
        depth_norm = depth_inv / (depth_inv.max() + 1e-8)
        phi_wrapped=x[0]*np.pi
        phi_true = depth_norm * (2 * PI * 5)

        k = np.floor((phi_true - phi_wrapped) / (2 * PI)).astype(np.int64)

        # -----------------------------
        # MASK (Channel 2)
        # -----------------------------
        mask = (depth > 0).astype(np.float32)
        
        # Expand mask from (H, W) to (1, H, W)
        mask_expanded = np.expand_dims(mask, axis=0)
        
        # Concatenate to create a 3-channel input: [3, 512, 512]
        x_3_channel = np.concatenate((x, mask_expanded), axis=0)

        # -----------------------------
        # EDGE (ONLY FROM K)
        # -----------------------------
        gy, gx = np.gradient(k.astype(np.float32))
        edge = ((np.abs(gx) + np.abs(gy)) > 0).astype(np.float32)
        edge *= mask

        return {
            "image": torch.from_numpy(x_3_channel).float(),
            "k": torch.from_numpy(k).long(),
            "mask": torch.from_numpy(mask).float(),
            "edge": torch.from_numpy(edge).float(),
            "depth_inv": torch.from_numpy(depth_inv).float() # Adding depth to the returned dictionary for debugging
        }
    
if __name__ == "__main__":

    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    # =========================
    # PATHS
    # =========================
    mat_path = "/mnt/DATA/TIH/Desktop/GenDATA12/wrapped_phase_shadow/test/adiyogi/channel_input/X_0.mat"

    depth_path = "/mnt/DATA/TIH/Desktop/GenDATA12/phase_data_shadow/test/adiyogi/depths/depth_X_0.npy"

    # =========================
    # LOAD INPUT (.mat)
    # =========================
    with h5py.File(mat_path, 'r') as f:
        data = f['input_tensor'][:]

    data = np.squeeze(data)

    if data.shape[0] != 2:
        data = np.transpose(data, (2, 1, 0))

    # =========================
    # LOAD DEPTH
    # =========================
    depth = np.load(depth_path).astype(np.float32)

    # ==========================================
    # CENTER CROP TO 512x512
    # ==========================================
    _, H, W = data.shape

    crop_size = 512

    start_y = max(0, (H - crop_size) // 2)
    start_x = max(0, (W - crop_size) // 2)

    data = data[
        :,
        start_y:start_y + crop_size,
        start_x:start_x + crop_size
    ]

    depth = depth[
        start_y:start_y + crop_size,
        start_x:start_x + crop_size
    ]

    # =========================
    # INPUT CHANNELS
    # =========================
    phi_wrapped = data[0] * np.pi

    # =========================
    # DEPTH INV
    # =========================
    depth_inv = depth.max() - depth

    depth_norm = (depth_inv / 14.0)
    print(
        "Depth max:", depth.max(),
        "Depth min:", depth.min(),
        "Depth inv max:", depth_inv.max(),
        "Depth inv min:", depth_inv.min()
    )

    # =========================
    # COMPUTE K
    # =========================
    phi_true = depth_norm * (2 * PI * 5)

    k = np.floor(
        (phi_true - phi_wrapped) / (2 * PI)
    ).astype(np.int64)

    # =========================
    # DEBUG
    # =========================
    unique_classes = np.unique(k)

    print("k classes:", unique_classes)

    # =========================
    # PLOT
    # =========================
    plt.figure(figsize=(18, 6))

    # ------------------------------------------------
    # WRAPPED PHASE
    # ------------------------------------------------
    plt.subplot(1, 3, 1)

    plt.imshow(phi_wrapped, cmap='jet')

    plt.title("Wrapped Phase")

    plt.colorbar()

    # ------------------------------------------------
    # DEPTH INV
    # ------------------------------------------------
    plt.subplot(1, 3, 2)

    plt.imshow(depth_inv, cmap='jet')

    plt.title("Depth Inv")

    plt.colorbar()

    # ------------------------------------------------
    # K GT
    # ------------------------------------------------
    plt.subplot(1, 3, 3)

    im = plt.imshow(
        k,
        cmap='gist_ncar',
        interpolation='nearest',
        vmin=k.min(),
        vmax=k.max()
    )

    plt.title("GT K Classes")

    # ==========================================
    # LEGEND
    # ==========================================
    colors = [
        im.cmap(im.norm(i))
        for i in unique_classes
    ]

    legend_elements = [
        Patch(
            facecolor=colors[idx],
            label=f"Class {cls}"
        )
        for idx, cls in enumerate(unique_classes)
    ]

    plt.legend(
        handles=legend_elements,
        bbox_to_anchor=(1.05, 1),
        loc='upper left',
        fontsize=8
    )

    # ------------------------------------------------
    # FINAL
    # ------------------------------------------------
    plt.tight_layout()

    plt.show()