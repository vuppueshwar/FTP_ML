# import os
# import math
# import time
# import yaml
# import torch
# import torch.utils.data as data
# from argparse import ArgumentParser
# from tqdm import tqdm

# from Networks import fpp_networks
# from Utils.Datafpp import KDataset
# from Utils.losses import (
#     KLoss,
#     FocalLoss,
#     DiceLoss,
#     PhaseRMSELoss,
#     EdgeLoss,
#     FocalDiceLoss,
#     TotalLoss,
#     loss_functions
# )

# from Utils.visualize import visualize_fringe_reconstruction

# pin_memory = torch.cuda.is_available()


# # --------------------------------------------------
# # TRAINER
# # --------------------------------------------------
# class Trainer:

#     def __init__(self, args):

#         self.args = args
        

#         self.device = torch.device(
#             "cuda" if torch.cuda.is_available() else "cpu"
#         )

#         print(f"Device       : {self.device}")
#         print(f"GPUs available: {torch.cuda.device_count()}")
#         for i in range(torch.cuda.device_count()):
#             print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")

#         # --------------------------------
#         # DATASET
#         # --------------------------------
#         ds = KDataset

#         self.train_loader = data.DataLoader(
#             ds(
#                 mode="train",
#                 base_path=args.ds.data_path,
#                 height=args.ds.height,
#                 width=args.ds.width
#             ),
#             batch_size=args.batch_size,
#             shuffle=True,
#             num_workers=args.num_workers,
#             pin_memory=pin_memory
#         )

#         self.val_loader = data.DataLoader(
#             ds(
#                 mode="val",
#                 base_path=args.ds.data_path,
#                 height=args.ds.height,
#                 width=args.ds.width
#             ),
#             batch_size=args.batch_size,
#             shuffle=False,
#             num_workers=args.num_workers,
#             pin_memory=pin_memory
#         )

#         self.test_loader = data.DataLoader(
#             ds(
#                 mode="test",
#                 base_path=args.ds.data_path,
#                 height=args.ds.height,
#                 width=args.ds.width
#             ),
#             batch_size=1,
#             shuffle=False,
#             num_workers=args.num_workers,
#             pin_memory=pin_memory
#         )

#         # --------------------------------
#         # NUM CLASSES
#         # --------------------------------
#         print("\nComputing NUM_K_CLASSES...")

#         kmax = 0

#         for i in range(len(self.train_loader.dataset)):
#             sample = self.train_loader.dataset[i]
#             kmax = max(
#                 kmax,
#                 int(sample["k"].max())
#             )

#         self.num_classes = kmax + 1

#         print("NUM_K_CLASSES:", self.num_classes)

#         # --------------------------------
#         # MODEL
#         # --------------------------------
#         kwargs = vars(args.N_kwargs) if args.N_kwargs else {}

#         if "TransUNet" in args.network:
#             kwargs["n_classes"] = self.num_classes
#         else:
#             kwargs["out_channels"] = self.num_classes

#         self.model = fpp_networks[
#             args.network
#         ](**kwargs)

#         if torch.cuda.device_count() > 1:
#             print(f"Using {torch.cuda.device_count()} GPUs")
#             self.model = torch.nn.DataParallel(
#                 self.model,
#                 device_ids=list(range(torch.cuda.device_count()))
#             )

#         self.model = self.model.to(
#             self.device
#         )

#         # --------------------------------
#         # LOSSES FROM losses.py
#         # --------------------------------
#         self.focal_loss = FocalLoss()
#         self.dice_loss = DiceLoss()
#         self.rmse_loss = PhaseRMSELoss()
#         self.edge_loss = EdgeLoss()
#         self.total_loss = TotalLoss()

#         # --------------------------------
#         # OPTIMIZER
#         # --------------------------------
#         self.optimizer = torch.optim.AdamW(
#             self.model.parameters(),
#             lr=args.lr,
#             weight_decay=1e-4
#         )

#         # --------------------------------
#         # SCHEDULER
#         # --------------------------------
#         self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
#             self.optimizer,
#             T_max=args.epochs
#         )

#         self.use_amp = torch.cuda.is_available()

#         self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

#         self.patience = args.patience
#         self.no_improve = 0

#     # --------------------------------------------------
#     # GET LOGITS
#     # --------------------------------------------------
#     def get_logits(self, out):

#         if isinstance(out, (list, tuple)):
#             return out[0]

#         return out

#     # --------------------------------------------------
#     # EDGE MASK
#     # --------------------------------------------------
#     def build_edge_mask(self, y):

#         gy = y[:, 1:, :] - y[:, :-1, :]
#         gx = y[:, :, 1:] - y[:, :, :-1]

#         edge_mask = torch.zeros_like(
#             y,
#             dtype=torch.float32
#         )

#         edge_mask[:, 1:, :] += (
#             gy != 0
#         ).float()

#         edge_mask[:, :, 1:] += (
#             gx != 0
#         ).float()

#         return (edge_mask > 0).float()

#     # --------------------------------------------------
#     # SOFT PHASE
#     # --------------------------------------------------
#     def build_phase(self, seg_out, x, y):

#         probs = torch.softmax(
#             seg_out,
#             dim=1
#         )

#         classes = torch.arange(
#             self.num_classes,
#             device=self.device,
#             dtype=torch.float32
#         ).view(
#             1,
#             self.num_classes,
#             1,
#             1
#         )

#         k_soft = (
#             probs * classes
#         ).sum(dim=1)

#         phi_wrapped = x[:, 0]
#         # sin_phi = x[:, 0]
#         # cos_phi = x[:, 1]

#         # phi_wrapped = torch.atan2(sin_phi, cos_phi)

#         pred_phase = (
#             phi_wrapped
#             + 2 * math.pi * k_soft
#         )

#         gt_phase = (
#             phi_wrapped
#             + 2 * math.pi * y.float()
#         )

#         return pred_phase, gt_phase

#     # --------------------------------------------------
#     # TRAIN
#     # --------------------------------------------------
#     def train(self):

#         start = time.time()
#         best_val = float("inf")

#         for epoch in range(
#             self.args.epochs
#         ):

#             self.model.train()

#             train_loss = 0
#             correct = 0
#             total = 0

#             for batch in tqdm(
#                 self.train_loader,
#                 desc=f"Epoch {epoch+1}"
#             ):

#                 x = batch["image"].to(
#                     self.device
#                 )

#                 y = batch["k"].long().to(
#                     self.device
#                 )
#                 y = torch.clamp(y, min=0, max=self.num_classes - 1)

#                 mask_gt = (y > 0).long()

#                 self.optimizer.zero_grad(
#                     set_to_none=True
#                 )

#                 with torch.amp.autocast("cuda", enabled=self.use_amp):

#                     out = self.model(x)
#                     seg_out = self.get_logits(out)

#                     pred_phase, gt_phase = self.build_phase(
#                         seg_out, x, y
#                     )

#                     edge_mask = self.build_edge_mask(
#                         y
#                     )

#                     loss = self.total_loss(
#                         seg_out,
#                         y,
#                         mask_gt,
#                         pred_phase,
#                         gt_phase,
#                         edge_mask
#                     )

#                 self.scaler.scale(
#                     loss
#                 ).backward()

#                 torch.nn.utils.clip_grad_norm_(
#                     self.model.parameters(),
#                     1.0
#                 )

#                 self.scaler.step(
#                     self.optimizer
#                 )

#                 self.scaler.update()

#                 train_loss += loss.item()

#                 pred = torch.argmax(
#                     seg_out,
#                     dim=1
#                 )

#                 valid = (y > 0)

#                 correct += (
#                     pred[valid] == y[valid]
#                 ).sum().item()

#                 total += valid.sum().item()

#             self.scheduler.step()

#             train_loss /= len(
#                 self.train_loader
#             )

#             train_acc = (
#                 100 * correct /
#                 (total + 1e-8)
#             )

#             val_loss, val_acc = self.validate()

#             print(f"\nEpoch {epoch+1}")
#             print(f"Train Loss: {train_loss:.4f}")
#             print(f"Val Loss: {val_loss:.4f}")
#             print(f"Train Acc: {train_acc:.2f}%")
#             print(f"Val Acc: {val_acc:.2f}%")

#             if val_loss < best_val:

#                 best_val = val_loss
#                 self.no_improve = 0

#                 torch.save(
#                     self.model.state_dict(),
#                     f"best_model_{self.args.network}.pth"
#                 )

#                 print("Saved best model")

#             else:

#                 self.no_improve += 1

#                 print(
#                     f"No improvement "
#                     f"({self.no_improve}/"
#                     f"{self.patience})"
#                 )

#                 if self.no_improve >= self.patience:
#                     print("Early stopping")
#                     break

#         end = time.time()

#         print(
#             f"\nTraining Time: "
#             f"{(end-start)/60:.2f} mins"
#         )

#         self.test()

#     # --------------------------------------------------
#     # VALIDATE
#     # --------------------------------------------------
#     def validate(self):

#         self.model.eval()

#         val_loss = 0
#         correct = 0
#         total = 0

#         with torch.no_grad():

#             for batch in self.val_loader:

#                 x = batch["image"].to(
#                     self.device
#                 )

#                 y = batch["k"].long().to(
#                     self.device
#                 )
#                 y = torch.clamp(y, min=0, max=self.num_classes - 1)
#                 mask_gt = (y > 0).long()

#                 out = self.model(x)
#                 seg_out = self.get_logits(out)

#                 pred_phase, gt_phase = self.build_phase(
#                     seg_out, x, y
#                 )

#                 edge_mask = self.build_edge_mask(
#                     y
#                 )

#                 loss = self.total_loss(
#                     seg_out,
#                     y,
#                     mask_gt,
#                     pred_phase,
#                     gt_phase,
#                     edge_mask
#                 )

#                 val_loss += loss.item()

#                 pred = torch.argmax(
#                     seg_out,
#                     dim=1
#                 )

#                 valid = (y > 0)

#                 correct += (
#                     pred[valid] == y[valid]
#                 ).sum().item()

#                 total += valid.sum().item()

#         val_loss /= len(self.val_loader)

#         val_acc = (
#             100 * correct /
#             (total + 1e-8)
#         )

#         return val_loss, val_acc

#     # --------------------------------------------------
#     # TEST
#     # --------------------------------------------------
#     def test(self):

#         print("\nTesting...")

#         self.model.load_state_dict(
#             torch.load(
#                 f"best_model_{self.args.network}.pth",
#                 map_location=self.device,
#                 weights_only=True
#             )
#         )

#         self.model.eval()

#         correct = 0
#         total = 0

#         focal_total = 0
#         dice_total = 0
#         rmse_total = 0
#         edge_total = 0
#         final_total = 0

#         batches = 0

#         with torch.no_grad():

#             for batch in self.test_loader:

#                 x = batch["image"].to(
#                     self.device
#                 )

#                 y = batch["k"].long().to(
#                     self.device
#                 )
#                 y = torch.clamp(y, min=0, max=self.num_classes - 1)

#                 mask_gt = (y > 0).long()

#                 out = self.model(x)
#                 seg_out = self.get_logits(out)

#                 pred_phase, gt_phase = self.build_phase(
#                     seg_out, x, y
#                 )

#                 edge_mask = self.build_edge_mask(
#                     y
#                 )

#                 focal = self.focal_loss(
#                     seg_out, y, mask_gt
#                 )

#                 dice = self.dice_loss(
#                     seg_out, y
#                 )

#                 rmse = self.rmse_loss(
#                     pred_phase, gt_phase
#                 )

#                 edge = self.edge_loss(
#                     seg_out,
#                     y,
#                     edge_mask
#                 )

#                 loss = self.total_loss(
#                     seg_out,
#                     y,
#                     mask_gt,
#                     pred_phase,
#                     gt_phase,
#                     edge_mask
#                 )

#                 pred = torch.argmax(
#                     seg_out,
#                     dim=1
#                 )

#                 valid = (y > 0)

#                 correct += (
#                     pred[valid] == y[valid]
#                 ).sum().item()

#                 total += valid.sum().item()

#                 focal_total += focal.item()
#                 dice_total += dice.item()
#                 rmse_total += rmse.item()
#                 edge_total += edge.item()
#                 final_total += loss.item()

#                 batches += 1

#         acc = (
#             100 * correct /
#             (total + 1e-8)
#         )

#         print(f"\nTest Accuracy   : {acc:.2f}%")
#         print(f"Avg Focal Loss  : {focal_total/batches:.4f}")
#         print(f"Avg Dice Loss   : {dice_total/batches:.4f}")
#         print(f"Avg RMSE Loss   : {rmse_total/batches:.4f}")
#         print(f"Avg Edge Loss   : {edge_total/batches:.4f}")
#         print(f"Avg Total Loss  : {final_total/batches:.4f}")

#         visualize_fringe_reconstruction(
#             model=self.model,
#             dataloader=self.test_loader,
#             device=self.device,
#             network_name=self.args.network,
#             max_vis=3
#         )


# # --------------------------------------------------
# # MAIN
# # --------------------------------------------------
# if __name__ == "__main__":

#     parser = ArgumentParser()

#     parser.add_argument(
#         "--config",
#         type=str,
#         default="config.yaml"
#     )

#     args = parser.parse_args()

#     with open(args.config, "r") as f:
#         cfg = yaml.safe_load(f)

#     from types import SimpleNamespace

#     def dict_to_obj(d):

#         for k, v in d.items():

#             if isinstance(v, dict):
#                 d[k] = dict_to_obj(v)

#         return SimpleNamespace(**d)

#     args = dict_to_obj(cfg)

#     trainer = Trainer(args)
#     trainer.train()

import os
import math
import time
import yaml
import numpy as np
import torch
import torch.utils.data as data
from argparse import ArgumentParser
from tqdm import tqdm

from Networks import fpp_networks
from Utils.Datafpp import KDataset
from Utils.losses import (
    KLoss,
    FocalLoss,
    DiceLoss,
    PhaseRMSELoss,
    EdgeLoss,
    FocalDiceLoss,
    TotalLoss,
    loss_functions
)

from Utils.visualize import visualize_fringe_reconstruction

pin_memory = torch.cuda.is_available()


# --------------------------------------------------
# TRAINER
# --------------------------------------------------
class Trainer:

    def __init__(self, args):

        self.args = args

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        print(f"Device       : {self.device}")
        print(f"GPUs available: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")

        # --------------------------------
        # DATASET
        # --------------------------------
        ds = KDataset

        # FIX 4: Added persistent_workers + prefetch_factor to all loaders
        self.train_loader = data.DataLoader(
            ds(
                mode="train",
                base_path=args.ds.data_path,
                height=args.ds.height,
                width=args.ds.width
            ),
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=pin_memory,
            persistent_workers=(args.num_workers > 0),
            prefetch_factor=2 if args.num_workers > 0 else None
        )

        self.val_loader = data.DataLoader(
            ds(
                mode="val",
                base_path=args.ds.data_path,
                height=args.ds.height,
                width=args.ds.width
            ),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=pin_memory,
            persistent_workers=(args.num_workers > 0),
            prefetch_factor=2 if args.num_workers > 0 else None
        )

        self.test_loader = data.DataLoader(
            ds(
                mode="test",
                base_path=args.ds.data_path,
                height=args.ds.height,
                width=args.ds.width
            ),
            batch_size=1,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=pin_memory,
            persistent_workers=(args.num_workers > 0),
            prefetch_factor=2 if args.num_workers > 0 else None
        )

        # --------------------------------
        # NUM CLASSES
        # FIX 1: Scan only .npy depth files — no image loading, no phase_wrapping_block
        # --------------------------------
        print("\nComputing NUM_K_CLASSES from depth files...")

        kmax = 0

        for _, depth_file in tqdm(
            self.train_loader.dataset.samples,
            desc="Scanning k values"
        ):
            phi_gt      = np.load(depth_file).astype(np.float32)
            phi_tmp     = phi_gt.max() - phi_gt
            phi_norm    = phi_tmp / (phi_tmp.max() + 1e-8)
            phi_true    = phi_norm * (2 * np.pi * 5)
            phi_wrapped_tmp = np.arctan2(np.sin(phi_true), np.cos(phi_true))
            k = np.round(
                (phi_true - phi_wrapped_tmp) / (2 * np.pi)
            ).astype(np.int32)
            kmax = max(kmax, int(k.max()))

        self.num_classes = kmax + 1

        print("NUM_K_CLASSES:", self.num_classes)

        # --------------------------------
        # MODEL
        # --------------------------------
        kwargs = vars(args.N_kwargs) if args.N_kwargs else {}

        if "TransUNet" in args.network:
            kwargs["n_classes"] = self.num_classes
        else:
            kwargs["out_channels"] = self.num_classes

        self.model = fpp_networks[
            args.network
        ](**kwargs)

        if torch.cuda.device_count() > 1:
            print(f"Using {torch.cuda.device_count()} GPUs")
            self.model = torch.nn.DataParallel(
                self.model,
                device_ids=list(range(torch.cuda.device_count()))
            )

        self.model = self.model.to(self.device)

        # --------------------------------
        # LOSSES FROM losses.py
        # --------------------------------
        self.focal_loss = FocalLoss()
        self.dice_loss  = DiceLoss()
        self.rmse_loss  = PhaseRMSELoss()
        self.edge_loss  = EdgeLoss()
        self.total_loss = TotalLoss()

        # --------------------------------
        # OPTIMIZER
        # --------------------------------
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=args.lr,
            weight_decay=1e-4
        )

        # --------------------------------
        # SCHEDULER
        # --------------------------------
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=args.epochs
        )

        self.use_amp    = torch.cuda.is_available()
        self.scaler     = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.patience   = args.patience
        self.no_improve = 0

    # --------------------------------------------------
    # GET LOGITS
    # --------------------------------------------------
    def get_logits(self, out):

        if isinstance(out, (list, tuple)):
            return out[0]

        return out

    # --------------------------------------------------
    # SOFT PHASE
    # --------------------------------------------------
    def build_phase(self, seg_out, x, y):

        probs = torch.softmax(seg_out, dim=1)

        classes = torch.arange(
            self.num_classes,
            device=self.device,
            dtype=torch.float32
        ).view(1, self.num_classes, 1, 1)

        k_soft = (probs * classes).sum(dim=1)

        phi_wrapped = x[:, 0]*math.pi

        pred_phase = phi_wrapped + 2 * math.pi * k_soft
        gt_phase   = phi_wrapped + 2 * math.pi * y.float()

        return pred_phase, gt_phase

    # --------------------------------------------------
    # TRAIN
    # --------------------------------------------------
    def train(self):

        start    = time.time()
        best_val = float("inf")

        for epoch in range(self.args.epochs):

            self.model.train()

            train_loss = 0
            correct    = 0
            total      = 0

            for batch in tqdm(
                self.train_loader,
                desc=f"Epoch {epoch+1}"
            ):

                x = batch["image"].to(self.device)
                y = batch["k"].long().to(self.device)
                y = torch.clamp(y, min=0, max=self.num_classes - 1)

                mask_gt = (y > 0).long()

                # FIX 2: Use precomputed edge from dataset — no recomputation
                edge_mask = batch["edge"].to(self.device)

                self.optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast("cuda", enabled=self.use_amp):

                    out     = self.model(x)
                    seg_out = self.get_logits(out)

                    pred_phase, gt_phase = self.build_phase(seg_out, x, y)

                    loss = self.total_loss(
                        seg_out,
                        y,
                        mask_gt,
                        pred_phase,
                        gt_phase,
                        edge_mask
                    )

                self.scaler.scale(loss).backward()

                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), 1.0
                )

                self.scaler.step(self.optimizer)
                self.scaler.update()

                train_loss += loss.item()

                pred  = torch.argmax(seg_out, dim=1)
                valid = (y > 0)

                correct += (pred[valid] == y[valid]).sum().item()
                total   += valid.sum().item()

            self.scheduler.step()

            train_loss /= len(self.train_loader)
            train_acc   = 100 * correct / (total + 1e-8)

            val_loss, val_acc = self.validate()

            print(f"\nEpoch {epoch+1}")
            print(f"Train Loss: {train_loss:.4f}")
            print(f"Val Loss  : {val_loss:.4f}")
            print(f"Train Acc : {train_acc:.2f}%")
            print(f"Val Acc   : {val_acc:.2f}%")

            if val_loss < best_val:
                best_val        = val_loss
                self.no_improve = 0

                torch.save(
                    self.model.state_dict(),
                    f"best_model_{self.args.network}.pth"
                )
                print("Saved best model")

            else:
                self.no_improve += 1
                print(f"No improvement ({self.no_improve}/{self.patience})")

                if self.no_improve >= self.patience:
                    print("Early stopping")
                    break

        end = time.time()
        print(f"\nTraining Time: {(end-start)/60:.2f} mins")

        self.test()

    # --------------------------------------------------
    # VALIDATE
    # --------------------------------------------------
    def validate(self):

        self.model.eval()

        val_loss = 0
        correct  = 0
        total    = 0

        with torch.no_grad():
            # FIX 3: Added autocast to validation (same speed as train forward pass)
            with torch.amp.autocast("cuda", enabled=self.use_amp):

                for batch in self.val_loader:

                    x = batch["image"].to(self.device)
                    y = batch["k"].long().to(self.device)
                    y = torch.clamp(y, min=0, max=self.num_classes - 1)

                    mask_gt = (y > 0).long()

                    # FIX 2: Use precomputed edge from dataset
                    edge_mask = batch["edge"].to(self.device)

                    out     = self.model(x)
                    seg_out = self.get_logits(out)

                    pred_phase, gt_phase = self.build_phase(seg_out, x, y)

                    loss = self.total_loss(
                        seg_out,
                        y,
                        mask_gt,
                        pred_phase,
                        gt_phase,
                        edge_mask
                    )

                    val_loss += loss.item()

                    pred  = torch.argmax(seg_out, dim=1)
                    valid = (y > 0)

                    correct += (pred[valid] == y[valid]).sum().item()
                    total   += valid.sum().item()

        val_loss /= len(self.val_loader)
        val_acc   = 100 * correct / (total + 1e-8)

        return val_loss, val_acc

    # --------------------------------------------------
    # TEST
    # --------------------------------------------------
    def test(self):

        print("\nTesting...")

        self.model.load_state_dict(
            torch.load(
                f"best_model_{self.args.network}.pth",
                map_location=self.device,
                weights_only=True
            )
        )

        self.model.eval()

        correct     = 0
        total       = 0
        focal_total = 0
        dice_total  = 0
        rmse_total  = 0
        edge_total  = 0
        final_total = 0
        batches     = 0

        with torch.no_grad():
            # FIX 3: Added autocast to test (same speed as train forward pass)
            with torch.amp.autocast("cuda", enabled=self.use_amp):

                for batch in self.test_loader:

                    x = batch["image"].to(self.device)
                    y = batch["k"].long().to(self.device)
                    y = torch.clamp(y, min=0, max=self.num_classes - 1)

                    mask_gt = (y > 0).long()

                    # FIX 2: Use precomputed edge from dataset
                    edge_mask = batch["edge"].to(self.device)

                    out     = self.model(x)
                    seg_out = self.get_logits(out)

                    pred_phase, gt_phase = self.build_phase(seg_out, x, y)

                    focal = self.focal_loss(seg_out, y, mask_gt)
                    dice  = self.dice_loss(seg_out, y)
                    rmse  = self.rmse_loss(pred_phase, gt_phase)
                    edge  = self.edge_loss(seg_out, y, edge_mask)
                    loss  = self.total_loss(
                        seg_out, y, mask_gt,
                        pred_phase, gt_phase, edge_mask
                    )

                    pred  = torch.argmax(seg_out, dim=1)
                    valid = (y > 0)

                    correct     += (pred[valid] == y[valid]).sum().item()
                    total       += valid.sum().item()
                    focal_total += focal.item()
                    dice_total  += dice.item()
                    rmse_total  += rmse.item()
                    edge_total  += edge.item()
                    final_total += loss.item()
                    batches     += 1

        acc = 100 * correct / (total + 1e-8)

        print(f"\nTest Accuracy   : {acc:.2f}%")
        print(f"Avg Focal Loss  : {focal_total/batches:.4f}")
        print(f"Avg Dice Loss   : {dice_total/batches:.4f}")
        print(f"Avg RMSE Loss   : {rmse_total/batches:.4f}")
        print(f"Avg Edge Loss   : {edge_total/batches:.4f}")
        print(f"Avg Total Loss  : {final_total/batches:.4f}")

        visualize_fringe_reconstruction(
            model=self.model,
            dataloader=self.test_loader,
            device=self.device,
            network_name=self.args.network,
            max_vis=6
        )


# --------------------------------------------------
# MAIN
# --------------------------------------------------
if __name__ == "__main__":

    parser = ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    from types import SimpleNamespace

    def dict_to_obj(d):
        for k, v in d.items():
            if isinstance(v, dict):
                d[k] = dict_to_obj(v)
        return SimpleNamespace(**d)

    args = dict_to_obj(cfg)

    trainer = Trainer(args)
    trainer.train()

