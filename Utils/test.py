import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
import torchvision.transforms as transforms

sys.path.append("/mnt/DATA/EE24M308/Desktop/code/IIT_TP/")

from Networks import fpp_networks
from Utils.FPP_Dataset import FPPBDataset2


# ----------------------------------------------------------
# SETTINGS
# ----------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

WEIGHTS = "./Logs/DATA12new/UNetPlusPlus/real_experiment_01/best.pt"
DATA_PATH = "/mnt/DATA/EE24M308/Desktop/code/IIT_TP/DATA12new/"

HEIGHT = 512
WIDTH = 512


# ----------------------------------------------------------
# VISUALIZATION FUNCTION (embedded here)
# ----------------------------------------------------------
def visualize1(model, dataset, device, save_path):
    fig, axs = plt.subplots(5, 4, figsize=(16, 22))

    col_titles = ["Image", "Prediction", "Ground Truth", "Error"]
    for c, t in enumerate(col_titles):
        axs[0, c].set_title(t, fontsize=14, pad=10)

    model.eval()

    with torch.no_grad():
        for row, data in enumerate(dataset):
            if row == 5:
                break

            img = data["image"]
            gt = data["depth"]

            df = img.to(device).unsqueeze(0)

            pred = model(df)

            img_np = df.squeeze(0).cpu().numpy()[0]
            gt_np = gt.squeeze(0).cpu().numpy()
            pred_np = pred.squeeze(0).cpu().numpy()[0]

            error_np = np.abs(pred_np - gt_np)

            mae = error_np.mean()
            rmse = np.sqrt(((pred_np - gt_np) ** 2).mean())

            v_min = min(gt_np.min(), pred_np.min())
            v_max = max(gt_np.max(), pred_np.max())

            ims = [
                axs[row, 0].imshow(img_np, cmap="gray", vmin=0, vmax=1),
                axs[row, 1].imshow(pred_np, cmap="turbo", vmin=v_min, vmax=v_max),
                axs[row, 2].imshow(gt_np, cmap="turbo", vmin=v_min, vmax=v_max),
                axs[row, 3].imshow(error_np, cmap="viridis", vmin=0, vmax=0.5),
            ]

            for col, im in enumerate(ims):
                ax = axs[row, col]
                ax.set_xticks([])
                ax.set_yticks([])
                fig.colorbar(im, ax=ax, orientation="vertical", fraction=0.046, pad=0.03)

            axs[row, 1].set_xlabel(f"MAE: {mae:.4f}   RMSE: {rmse:.4f}", fontsize=12)

    plt.subplots_adjust(wspace=0.2, hspace=0.05)
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()


# ----------------------------------------------------------
# LOAD MODEL
# ----------------------------------------------------------
def load_model():
    model = fpp_networks["UNetPlusPlus"]()
    model.to(DEVICE)

    state_dict = torch.load(WEIGHTS, map_location=DEVICE)

    new_sd = {k.replace("module.", "", 1): v for k, v in state_dict.items()}

    model.load_state_dict(new_sd, strict=False)
    model.eval()

    print("✅ Model loaded successfully")
    return model


# ----------------------------------------------------------
# DATASET
# ----------------------------------------------------------
img_transform = transforms.Compose([
    transforms.CenterCrop((HEIGHT, WIDTH)),
    transforms.Lambda(lambda x: x / 255.0),
])

depth_transform = transforms.Compose([
    transforms.CenterCrop((HEIGHT, WIDTH)),
    transforms.Lambda(lambda x: (x.max() - x) / 14.000999),
])

dataset = FPPBDataset2(
    mode="visual",
    base_path=DATA_PATH,
    img_transform=img_transform,
    depth_transform=depth_transform,
)


# ----------------------------------------------------------
# MAIN TEST
# ----------------------------------------------------------
def run_test():
    model = load_model()

    visualize1(
        model=model,
        dataset=dataset,
        device=DEVICE,
        save_path="test_result1.png"
    )

    print("✅ Saved visualization → test_result.png")


# ----------------------------------------------------------
# MAIN
# ----------------------------------------------------------
if __name__ == "__main__":
    run_test()

