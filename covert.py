import os
import glob
import cv2

input_dir = "/mnt/DATA/EE24M308/Downloads/RGBrefsZIP/RGBrefs/"
output_dir = "/mnt/DATA/EE24M308/Downloads/RGBrefsZIP/RGBrefs_clean/"

os.makedirs(output_dir, exist_ok=True)

v = 20

for p1 in glob.glob(os.path.join(input_dir, "*.tiff")):

    img = cv2.imread(p1, cv2.IMREAD_UNCHANGED)

    h, w = img.shape[:2]
    cy, cx = h // 2, w // 2

    y1, y2 = cy - v, cy + v
    x1, x2 = cx - v, cx + v

    top_block = img[y1 - v*2:y1, x1:x2].copy()
    img[y1:y2, x1:x2] = top_block

    p2 = os.path.join(output_dir, os.path.basename(p1))
    cv2.imwrite(p2, img)

    print("Saved:", p2)
