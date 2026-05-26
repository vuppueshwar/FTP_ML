import os
import cv2
import numpy as np
from tqdm import tqdm
from Utils.phasewrapping import phase_wrapping_block

BASE = "/mnt/DATA/TIH/Desktop/GenDATA12/phase_data"
REF_DIR = "/mnt/DATA/TIH/Desktop/GenDATA12/ref/blender"

R = [
    cv2.imread(os.path.join(REF_DIR, f"ref_{a}.tif"), 0).astype(np.float32)/255.0
    for a in [0, 90, 180, 270]
]

for split in ["train", "val", "test"]:

    root = os.path.join(BASE, split)

    for obj in tqdm(os.listdir(root)):

        obj_path = os.path.join(root, obj)
        img_root = os.path.join(obj_path, "images")
        depth_root = os.path.join(obj_path, "depths")

        for folder in os.listdir(img_root):

            img_dir = os.path.join(img_root, folder)
            depth_file = os.path.join(depth_root, f"depth_{folder}.npy")

            if not os.path.isfile(depth_file):
                continue

            save_file = os.path.join(img_dir, "cached.npz")

            if os.path.exists(save_file):
                continue

            D = [
                cv2.imread(os.path.join(img_dir, f"ref_{a}.tif"), 0).astype(np.float32)/255.0
                for a in [0, 90, 180, 270]
            ]

            phi_gt = np.load(depth_file).astype(np.float32)

            input_tensor, phi_wrapped, mask = phase_wrapping_block(D, R, phi_gt)

            np.savez_compressed(
                save_file,
                input=input_tensor,
                phi_wrapped=phi_wrapped,
                mask=mask,
                phi_gt=phi_gt
            )