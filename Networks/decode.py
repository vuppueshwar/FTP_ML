# debug_sam2_encoder.py
import torch
import os
import sys

sys.path.insert(0, '/mnt/DATA/TIH/Desktop/IIT_TP/sam2_repo')
from sam2.build_sam import build_sam2

# Load model
config_path = "/mnt/DATA/TIH/Desktop/IIT_TP/sam2_repo/sam2/sam2_hiera_l.yaml"
ckpt_path = "/mnt/DATA/TIH/Desktop/IIT_TP/sam2_repo/checkpoints/sam2_hiera_large.pt"

original_cwd = os.getcwd()
os.chdir("/mnt/DATA/TIH/Desktop/IIT_TP/sam2_repo")

sam = build_sam2(config_file=config_path, ckpt_path=ckpt_path)
encoder = sam.image_encoder

print("Encoder type:", type(encoder))
print("\nEncoder attributes:", dir(encoder))
print("\nEncoder modules:")
for name, module in encoder.named_modules():
    if isinstance(module, torch.nn.Conv2d):
        print(f"  {name}: {module}")

os.chdir(original_cwd)