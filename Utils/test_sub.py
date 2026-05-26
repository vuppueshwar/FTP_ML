import matplotlib.pyplot as plt
import torch
from phasewrapping import SAMPhaseDataset

# -------------------------------
# CONFIG
# -------------------------------
DATA_PATH = "/mnt/DATA/TIH/Desktop/segmentation/DATA12"  # change if needed

# -------------------------------
# LOAD DATASET
# -------------------------------
dataset = SAMPhaseDataset(
    root=DATA_PATH,
    split="test",
    k_shift=1
)

print("Total samples:", len(dataset))

# -------------------------------
# GET ONE SAMPLE
# -------------------------------
input_3ch, mask, k, grad, phi_wrapped, edge = dataset[0]

# convert to numpy
input_3ch = input_3ch.numpy()
mask = mask.numpy()
k = k.numpy()
grad = grad.numpy()
phi_wrapped = phi_wrapped.numpy()
edge = edge.numpy()

# -------------------------------
# PLOT
# -------------------------------
plt.figure(figsize=(12, 8))

plt.subplot(2, 3, 1)
plt.title("Wrapped Phase")
plt.imshow(phi_wrapped, cmap="jet")
plt.colorbar()

plt.subplot(2, 3, 2)
plt.title("Gradient Magnitude")
plt.imshow(grad, cmap="gray")
plt.colorbar()

plt.subplot(2, 3, 3)
plt.title("Mask")
plt.imshow(mask, cmap="gray")

plt.subplot(2, 3, 4)
plt.title("K (Fringe Order)")
plt.imshow(k, cmap="jet")
plt.colorbar()

plt.subplot(2, 3, 5)
plt.title("Edge Mask")
plt.imshow(edge, cmap="gray")

plt.subplot(2, 3, 6)
plt.title("Input Channel 0 (phi_wrapped)")
plt.imshow(input_3ch[0], cmap="jet")
plt.colorbar()

plt.tight_layout()
plt.show()

# -------------------------------
# PRINT INFO
# -------------------------------
print("\n--- DEBUG INFO ---")
print("Input shape:", input_3ch.shape)
print("K min/max:", k.min(), k.max())
print("Unique K values:", torch.unique(torch.tensor(k)))
