# import torch
# import torch.utils.data as data
# import yaml
# from types import SimpleNamespace

# from Networks import fpp_networks
# from Utils.Datafpp import KDataset
# from Utils.visualize import visualize_fringe_reconstruction

# # LOSS FUNCTIONS
# from Utils.losses import FocalLoss, DiceLoss, FocalDiceLoss


# def load_config(config_path="config.yaml"):
#     with open(config_path, "r") as f:
#         cfg = yaml.safe_load(f)

#     def dict_to_obj(d):
#         for k, v in d.items():
#             if isinstance(v, dict):
#                 d[k] = dict_to_obj(v)
#         return SimpleNamespace(**d)

#     return dict_to_obj(cfg)


# def test_model():

#     args = load_config()

#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#     test_loader = data.DataLoader(
#         KDataset(mode="test", base_path=args.ds.data_path),
#         batch_size=args.batch_size,
#         shuffle=False,
#         num_workers=args.num_workers
#     )

#     print("Computing NUM_K_CLASSES...")

#     kmax = 0
#     for i in range(100):
#         sample = test_loader.dataset[i]
#         k = sample["depth"]
#         kmax = max(kmax, int(k.max()))

#     num_classes = kmax + 1
#     print("NUM_K_CLASSES:", num_classes)

#     kwargs = vars(args.N_kwargs) if args.N_kwargs is not None else {}
#     kwargs["out_channels"] = num_classes

#     model = fpp_networks[args.network](**kwargs)

#     if torch.cuda.device_count() > 1:
#         print("Using", torch.cuda.device_count(), "GPUs")
#         model = torch.nn.DataParallel(model)

#     model = model.to(device)

#     print("Loading weights...")
#     model.load_state_dict(torch.load("best_model_UHRNet.pth", map_location=device))

#     model.eval()

#     # LOSS INIT
#     focal_loss_fn = FocalLoss()
#     dice_loss_fn = DiceLoss()
#     combined_loss_fn = FocalDiceLoss(dice_weight=2.0, focal_weight=1.0)

#     correct = 0
#     total = 0

#     focal_total = 0
#     dice_total = 0
#     combined_total = 0

#     with torch.no_grad():
#         for batch_idx, batch in enumerate(test_loader):

#             x = batch["image"].to(device)
#             y = batch["depth"].long().to(device)

#             out = model(x)
#             pred = torch.argmax(out, dim=1)

#             # Accuracy
#             mask = (y > 0)
#             correct += (pred[mask] == y[mask]).sum().item()
#             total += mask.sum().item()

#             # Losses
#             loss_focal = focal_loss_fn(out, y)
#             loss_dice = dice_loss_fn(out, y)
#             loss_combined = combined_loss_fn(out, y)

#             focal_total += loss_focal.item()
#             dice_total += loss_dice.item()
#             combined_total += loss_combined.item()

#             if batch_idx % 50 == 0:
#                 print(f"[Batch {batch_idx}] Focal: {loss_focal.item():.4f}, Dice: {loss_dice.item():.4f}, Combined: {loss_combined.item():.4f}")

#     acc = correct / total if total > 0 else 0
#     print(f"\n🎯 Test Accuracy: {acc*100:.2f}%")

#     print("\n📊 Test Loss Summary:")
#     print(f"Avg Focal Loss: {focal_total/len(test_loader):.4f}")
#     print(f"Avg Dice Loss: {dice_total/len(test_loader):.4f}")
#     print(f"Avg Combined Loss: {combined_total/len(test_loader):.4f}")

#     visualize_fringe_reconstruction(
#         model=model,
#         dataloader=test_loader,
#         device=device,
#         network_name=args.network,
#         k_shift=1
#     )


# if __name__ == "__main__":
#     test_model()
# import torch
# import torch.utils.data as data
# import yaml
# from types import SimpleNamespace

# from Networks import fpp_networks
# from Utils.Datafpp import KDataset
# from Utils.visualize import visualize_fringe_reconstruction

# # LOSS FUNCTIONS
# from Utils.losses import FocalLoss, DiceLoss, FocalDiceLoss


# def load_config(config_path="config.yaml"):
#     with open(config_path, "r") as f:
#         cfg = yaml.safe_load(f)

#     def dict_to_obj(d):
#         for k, v in d.items():
#             if isinstance(v, dict):
#                 d[k] = dict_to_obj(v)
#         return SimpleNamespace(**d)

#     return dict_to_obj(cfg)


# def test_model():

#     args = load_config()

#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#     test_loader = data.DataLoader(
#         KDataset(mode="test", base_path=args.ds.data_path),
#         batch_size=args.batch_size,
#         shuffle=False,
#         num_workers=args.num_workers
#     )

#     print("Computing NUM_K_CLASSES...")

#     kmax = 0
#     for i in range(100):
#         sample = test_loader.dataset[i]
#         k = sample["depth"]
#         kmax = max(kmax, int(k.max()))

#     num_classes = kmax + 1
#     print("NUM_K_CLASSES:", num_classes)

#     kwargs = vars(args.N_kwargs) if args.N_kwargs is not None else {}
#     kwargs["out_channels"] = num_classes

#     model = fpp_networks[args.network](**kwargs)

#     if torch.cuda.device_count() > 1:
#         print("Using", torch.cuda.device_count(), "GPUs")
#         model = torch.nn.DataParallel(model)

#     model = model.to(device)

#     print("Loading weights...")
#     model.load_state_dict(torch.load("best_model_UHRNet.pth", map_location=device))

#     model.eval()

#     # LOSS INIT
#     focal_loss_fn = FocalLoss()
#     dice_loss_fn = DiceLoss()
#     combined_loss_fn = FocalDiceLoss(dice_weight=2.0, focal_weight=1.0)

#     correct = 0
#     total = 0

#     focal_total = 0
#     dice_total = 0
#     combined_total = 0

#     # NEW: depth mse accumulator
#     mse_total = 0
#     mse_batches = 0

#     with torch.no_grad():
#         for batch_idx, batch in enumerate(test_loader):

#             x = batch["image"].to(device)
#             y = batch["depth"].long().to(device)

#             out = model(x)

#             # -----------------------------------
#             # If model returns list:
#             # out[0] = segmentation
#             # out[1] = depth regression
#             # -----------------------------------
#             if isinstance(out, (list, tuple)):
#                 seg_out = out[0]
#                 depth_out = out[1]
#             else:
#                 seg_out = out
#                 depth_out = None

#             pred = torch.argmax(seg_out, dim=1)

#             # Accuracy
#             mask = (y > 0)
#             correct += (pred[mask] == y[mask]).sum().item()
#             total += mask.sum().item()

#             # Segmentation losses
#             loss_focal = focal_loss_fn(seg_out, y)
#             loss_dice = dice_loss_fn(seg_out, y)
#             loss_combined = combined_loss_fn(seg_out, y)

#             focal_total += loss_focal.item()
#             dice_total += loss_dice.item()
#             combined_total += loss_combined.item()

#             # -----------------------------------
#             # MSE between predicted depth and GT
#             # -----------------------------------
#             if depth_out is not None:

#                 gt_depth = batch["depth"].float().to(device)

#                 pred_depth = depth_out.squeeze(1)

#                 mse = torch.mean((pred_depth - gt_depth) ** 2)

#                 mse_total += mse.item()
#                 mse_batches += 1

#             if batch_idx % 50 == 0:

#                 msg = (
#                     f"[Batch {batch_idx}] "
#                     f"Focal: {loss_focal.item():.4f}, "
#                     f"Dice: {loss_dice.item():.4f}, "
#                     f"Combined: {loss_combined.item():.4f}"
#                 )

#                 if depth_out is not None:
#                     msg += f", Depth MSE: {mse.item():.4f}"

#                 print(msg)

#     acc = correct / total if total > 0 else 0

#     print(f"\n🎯 Test Accuracy: {acc*100:.2f}%")

#     print("\n📊 Test Loss Summary:")
#     print(f"Avg Focal Loss: {focal_total/len(test_loader):.4f}")
#     print(f"Avg Dice Loss: {dice_total/len(test_loader):.4f}")
#     print(f"Avg Combined Loss: {combined_total/len(test_loader):.4f}")

#     if mse_batches > 0:
#         print(f"Avg Depth MSE: {mse_total/mse_batches:.4f}")

#     visualize_fringe_reconstruction(
#         model=model,
#         dataloader=test_loader,
#         device=device,
#         network_name=args.network,
#         k_shift=1
#     )


# if __name__ == "__main__":
#     test_model()
# ✅ Add at very top of file, before all imports
import os
os.environ["NCCL_P2P_DISABLE"] = "1"
os.environ["NCCL_IB_DISABLE"]  = "1"
import math
import yaml
import torch
import numpy as np
import torch.utils.data as data

from types import SimpleNamespace

from Networks import fpp_networks
from Utils.Datafpp import KDataset
from Utils.visualize import visualize_fringe_reconstruction

from Utils.losses import (
    FocalLoss,
    DiceLoss,
    PhaseRMSELoss,
    EdgeLoss,
    TotalLoss
)


# --------------------------------------------------
# LOAD CONFIG
# --------------------------------------------------
def load_config(config_path="config.yaml"):

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    def dict_to_obj(d):
        for k, v in d.items():
            if isinstance(v, dict):
                d[k] = dict_to_obj(v)
        return SimpleNamespace(**d)

    return dict_to_obj(cfg)


# --------------------------------------------------
# GET LOGITS
# --------------------------------------------------
def get_logits(out):

    if isinstance(out, (list, tuple)):
        return out[0]

    return out


# --------------------------------------------------
# BUILD PHASE
# --------------------------------------------------
def build_phase(seg_out, x, y, num_classes, device):

    probs = torch.softmax(seg_out, dim=1)

    classes = torch.arange(
        num_classes,
        device=device,
        dtype=torch.float32
    ).view(1, num_classes, 1, 1)

    k_soft = (probs * classes).sum(dim=1)

    phi_wrapped = x[:, 0]

    pred_phase = phi_wrapped + 2 * math.pi * k_soft
    gt_phase   = phi_wrapped + 2 * math.pi * y.float()

    return pred_phase, gt_phase


# --------------------------------------------------
# TEST
# --------------------------------------------------
def test_model():

    args = load_config()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # --------------------------------------------------
    # DATASET
    # --------------------------------------------------
    test_loader = data.DataLoader(
        KDataset(
            mode="visual",
            base_path=args.ds.data_path,
            height=args.ds.height,
            width=args.ds.width
        ),
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available()
    )

    # --------------------------------------------------
    # COMPUTE NUM_CLASSES
    # --------------------------------------------------
    print("Computing NUM_K_CLASSES...")

    kmax = 0

    for _, depth_file in test_loader.dataset.samples:

        phi_gt = np.load(depth_file).astype(np.float32)

        phi_tmp = phi_gt.max() - phi_gt
        phi_norm = phi_tmp / (phi_tmp.max() + 1e-8)

        phi_true = phi_norm * (2 * np.pi * 5)

        phi_wrapped_tmp = np.arctan2(
            np.sin(phi_true),
            np.cos(phi_true)
        )

        k = np.round(
            (phi_true - phi_wrapped_tmp) / (2 * np.pi)
        ).astype(np.int32)

        kmax = max(kmax, int(k.max()))

    num_classes = kmax + 1

    print("NUM_K_CLASSES:", num_classes)

    # --------------------------------------------------
    # MODEL
    # --------------------------------------------------
    kwargs = vars(args.N_kwargs) if args.N_kwargs else {}

    if "TransUNet" in args.network:
        kwargs["n_classes"] = num_classes
    else:
        kwargs["out_channels"] = num_classes

    # ✅ Replace the model + weights loading block
    model = fpp_networks[args.network](**kwargs).to(device)

    # Load weights
    state_dict = torch.load(
        f"best_model_{args.network}.pth",
        map_location=device
    )

    # Strip 'module.' prefix if saved from DataParallel
    if list(state_dict.keys())[0].startswith("module."):
        state_dict = {k[7:]: v for k, v in state_dict.items()}

    model.load_state_dict(state_dict, strict=True)
    model.eval()

    # Single GPU inference — no DataParallel needed for batch_size=1
    print(f"Model loaded on {device}")

    # --------------------------------------------------
    # LOSSES
    # --------------------------------------------------
    focal_loss = FocalLoss()
    dice_loss  = DiceLoss()
    rmse_loss  = PhaseRMSELoss()
    edge_loss  = EdgeLoss()
    total_loss = TotalLoss()

    # --------------------------------------------------
    # METRICS
    # --------------------------------------------------
    correct = 0
    total   = 0

    focal_total = 0
    dice_total  = 0
    rmse_total  = 0
    edge_total  = 0
    final_total = 0

    batches = 0

    # --------------------------------------------------
    # TEST LOOP
    # --------------------------------------------------
    with torch.no_grad():

        with torch.amp.autocast(
            "cuda",
            enabled=torch.cuda.is_available()
        ):

            for batch_idx, batch in enumerate(test_loader):

                x = batch["image"].to(device)

                y = batch["k"].long().to(device)

                y = torch.clamp(
                    y,
                    min=0,
                    max=num_classes - 1
                )

                mask_gt = (y > 0).long()

                edge_mask = batch["edge"].to(device)

                # -----------------------------------
                # FORWARD
                # -----------------------------------
                out = model(x)

                seg_out = get_logits(out)

                # -----------------------------------
                # PHASE
                # -----------------------------------
                pred_phase, gt_phase = build_phase(
                    seg_out,
                    x,
                    y,
                    num_classes,
                    device
                )

                # -----------------------------------
                # LOSSES
                # -----------------------------------
                focal = focal_loss(
                    seg_out,
                    y,
                    mask_gt
                )

                dice = dice_loss(
                    seg_out,
                    y
                )

                rmse = rmse_loss(
                    pred_phase,
                    gt_phase
                )

                edge = edge_loss(
                    seg_out,
                    y,
                    edge_mask
                )

                final = total_loss(
                    seg_out,
                    y,
                    mask_gt,
                    pred_phase,
                    gt_phase,
                    edge_mask
                )

                # -----------------------------------
                # ACCURACY
                # -----------------------------------
                pred = torch.argmax(seg_out, dim=1)

                valid = (y > 0)

                correct += (
                    pred[valid] == y[valid]
                ).sum().item()

                total += valid.sum().item()

                # -----------------------------------
                # ACCUMULATE
                # -----------------------------------
                focal_total += focal.item()
                dice_total  += dice.item()
                rmse_total  += rmse.item()
                edge_total  += edge.item()
                final_total += final.item()

                batches += 1

                # -----------------------------------
                # PRINT
                # -----------------------------------
                if batch_idx % 50 == 0:

                    print(
                        f"[{batch_idx}] "
                        f"Focal={focal.item():.4f}, "
                        f"Dice={dice.item():.4f}, "
                        f"RMSE={rmse.item():.4f}, "
                        f"Edge={edge.item():.4f}, "
                        f"Total={final.item():.4f}"
                    )

    # --------------------------------------------------
    # FINAL RESULTS
    # --------------------------------------------------
    acc = 100 * correct / (total + 1e-8)

    print("\n========== TEST RESULTS ==========")

    print(f"Test Accuracy : {acc:.2f}%")
    print(f"Avg Focal Loss: {focal_total/batches:.4f}")
    print(f"Avg Dice Loss : {dice_total/batches:.4f}")
    print(f"Avg RMSE Loss : {rmse_total/batches:.4f}")
    print(f"Avg Edge Loss : {edge_total/batches:.4f}")
    print(f"Avg Total Loss: {final_total/batches:.4f}")

    # --------------------------------------------------
    # VISUALIZATION
    # --------------------------------------------------
    visualize_fringe_reconstruction(
        model=model,
        dataloader=test_loader,
        device=device,
        network_name=args.network,
        max_vis=6
    )


# --------------------------------------------------
# MAIN
# --------------------------------------------------
if __name__ == "__main__":

    test_model()