import torch
import psutil
import yaml

from Utils.Datafpp import FPPDataset
from Networks import fpp_networks
# from train import train_model
# from test import test_model
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# -------------------------------
# LOAD CONFIG
# -------------------------------
with open("config.yaml", "r") as f:
    cfg = yaml.safe_load(f)

ROOT = cfg["ds"]["data_path"]
BATCH_SIZE = cfg["batch_size"]
EPOCHS = cfg["epochs"]
NETWORK_NAME = cfg["network"]


# -------------------------------
# DATASETS
# -------------------------------
print("\nLoading datasets...")

trainset = FPPDataset(ROOT, "train")
valset   = FPPDataset(ROOT, "val")
testset  = FPPDataset(ROOT, "test")


# -------------------------------
# FIND NUM CLASSES
# -------------------------------
print("\nEstimating k range...")

kmax = 0

for i in range(min(len(trainset), 200)):
    _, k = trainset[i]
    kmax = max(kmax, k.max().item())

NUM_K_CLASSES = int(kmax + 1)

print("NUM_K_CLASSES:", NUM_K_CLASSES)


# -------------------------------
# LOAD MODEL FROM YAML
# -------------------------------
print(f"\nUsing model: {NETWORK_NAME}")

model_class = fpp_networks[NETWORK_NAME]
model = model_class(num_classes=NUM_K_CLASSES)
model = model.cuda()


# -------------------------------
# TRAIN
# -------------------------------
print("\nStarting Training...")

torch.cuda.empty_cache()
print("RAM usage:", psutil.virtual_memory().percent)

# model = train_model(
#     trainset,
#     valset,
#     model=model,
#     num_k_classes=NUM_K_CLASSES,
#     epochs=EPOCHS,
#     batch_size=BATCH_SIZE
# )


# -------------------------------
# TEST
# -------------------------------
print("\nTesting model...")

# test_model(
#     testset,
#     model=model,
#     num_k_classes=NUM_K_CLASSES,
#     model_path="best_model.pth",
#     max_vis=3
# )