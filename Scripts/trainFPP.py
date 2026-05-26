import os
import argparse
import math
import numpy as np
from omegaconf import OmegaConf
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data as data
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.tensorboard import SummaryWriter

from FPPD.FPPD50.FPPD50_dataset import FringeProjectionDataset as FppDataset
from Networks import fpp_networks
from Utils import loss_functions
from Utils.FPP_Dataset import FppDataset
from Utils.visualize import visualize2


class Trainer:
    def __init__(self, loss_type, model, device=None, log_dir="./log/UNet/tensorboard"):
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model = (
            nn.DataParallel(model).to(self.device)
            if torch.cuda.device_count() > 1
            else model.to(self.device)
        )

        # TensorBoard for logging
        self.log_dir = log_dir
        os.makedirs(self.log_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir=self.log_dir)

        self.global_step = 0
        self.criterion = loss_functions[loss_type]()
        self.optimizer = None
        self.scheduler = None

    # --- core training ---
    def train(
        self,
        val_path=True,
        epochs=50,
        batch_size=4,
        lr=1e-4,
        log_every_steps=200,
        save_path="./log/UNet/models",
    ):
        if save_path:
            os.makedirs(save_path, exist_ok=True)

        # dataset & dataloader
        print(f"Loading dataset and dataloader...")
        train_dataset = FppDataset("train")
        train_loader = data.DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=min(8, os.cpu_count() or 1),
            pin_memory=torch.cuda.is_available(),
            drop_last=False,
        )

        val_loader = None
        if val_path:
            val_dataset = FppDataset("val")
            val_loader = data.DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=min(8, os.cpu_count() or 1),
                pin_memory=torch.cuda.is_available(),
                drop_last=False,
            )

        # early stopping variables
        
        best_val = float('inf')
        epochs_no_improve = 0
        patience = 10

        # optimizer & scheduler (AdamW + warmup + cosine)
        decay, no_decay = [], []
        for n, p in self.model.named_parameters():
            if p.dim() > 1:
                decay.append(p)
            else:
                no_decay.append(p)

        self.optimizer = torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": 1e-3},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=lr,                 # peak learning rate
            betas=(0.9, 0.99),
        )

        steps_per_epoch = max(1, len(train_loader))
        total_steps = steps_per_epoch * epochs
        warmup = int(0.1 * total_steps)

        def lr_lambda(s):
            if s < warmup:
                return (s + 1) / max(1, warmup)
            t = (s - warmup) / max(1, total_steps - warmup)
            return 0.5 * (1 + math.cos(math.pi * t))  # cosine to ~0

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

        # training loop variables
        accum_loss = 0.0
        accum_count = 0
        self.global_step = 0

        for epoch in range(epochs):
            self.model.train()
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                self.optimizer.zero_grad(set_to_none=True)
                outputs = self.model(inputs)

                loss = self.criterion(outputs, labels)
                loss.backward()
                # torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                self.scheduler.step()

                accum_loss += loss.item()
                accum_count += 1
                self.global_step += 1

                if (
                    self.global_step % log_every_steps
                ) == 0 or self.global_step == total_steps:
                    avg_train_loss = accum_loss / max(1, accum_count)
                    self.writer.add_scalar("Loss/Train", avg_train_loss, self.global_step)
                    self.writer.add_scalar("Loss/LR", self.optimizer.param_groups[0]["lr"], self.global_step)

                    print(
                        f"[step {self.global_step}/{total_steps}] avg train loss: {avg_train_loss:.6f}"
                    )

                    accum_loss = 0.0
                    accum_count = 0

                    if val_loader is not None:
                        self.model.eval()
                        val_loss_sum = 0.0
                        val_count = 0
                        with torch.no_grad():
                            for v_inp, v_lbl in val_loader:
                                v_inp, v_lbl = v_inp.to(self.device), v_lbl.to(
                                    self.device
                                )
                                v_out = self.model(v_inp)
                                v_loss = self.criterion(v_out, v_lbl).item()
                                val_loss_sum += v_loss
                                val_count += 1
                        avg_val_loss = val_loss_sum / max(1, val_count)
                        self.writer.add_scalar("Loss/Val", avg_val_loss, self.global_step)
                        print(
                            f"[step {self.global_step}/{total_steps}] avg val loss:   {avg_val_loss:.6f}"
                        )
                        self.model.train()
            # model checkpointing
            if avg_val_loss < best_val - 1e-6:
                best_val = avg_val_loss
                epochs_no_improve = 0
                if save_path:
                    sd = (self.model.module.state_dict() if isinstance(self.model, nn.DataParallel)
                        else self.model.state_dict())
                    torch.save(sd, os.path.join(save_path, "best.pth"))
                    print(f"Model saved at {os.path.join(save_path, 'best.pth')}")
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    print(f"Early stopping at epoch {epoch+1}. Best val loss: {best_val:.6f}")
                    break

            # model checkpointing
            # if ((epoch + 1) % save_every) == 0 and save_path:
            #     sd = (
            #         self.model.module.state_dict()
            #         if isinstance(self.model, nn.DataParallel)
            #         else self.model.state_dict()
            #     )
            #     model_path = os.path.join(save_path, f"epoch_{epoch+1}.pth")
            #     torch.save(sd, model_path)
            #     print(f"Model saved at {model_path}")

        if self.writer is not None:
            self.writer.flush()
        self.writer.close()

    def test(self, batch_size=1, ids = [2393,1543,2618,2249], surf_stride=4):

        test_dataset = FppDataset("test")
        test_loader = data.DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False
        )
        self.model.eval()

        mae_sum, mse_sum, n = 0.0, 0.0, 0
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = self.model(inputs)
            
                if outputs.dim()==4 and outputs.size(1)==1: outputs = outputs.squeeze(1)
                if labels.dim()==4 and labels.size(1)==1: labels = labels.squeeze(1)
                
                # per-sample means, then average
                b = outputs.size(0)
                per_img_mae = (outputs - labels).abs().view(b, -1).mean(dim=1).sum().item()
                per_img_mse = (outputs - labels).pow(2).view(b, -1).mean(dim=1).sum().item()
                mae_sum += per_img_mae; mse_sum += per_img_mse; n += b
        mae = mae_sum / n
        rmse = float(np.sqrt(mse_sum / n))
        print(f"Test MAE: {mae:.6f}, Test RMSE: {rmse:.6f}")
      

        # visualization
        valid_ids = [i for i in ids if 0 <= i < len(test_dataset)]
        rows = len(valid_ids)   
        if rows > 0:
            fig = plt.figure(figsize=(12, 4 * rows))

            # fetch sample and run inference
            for r, ds_idx in enumerate(valid_ids, start=1):

                inp, gt, mk = test_dataset[ds_idx]
                if gt.dim() == 3:
                    gt = gt.squeeze(0)

                with torch.no_grad():
                    pred = self.model(inp.unsqueeze(0).to(self.device))
                    
                    pred = pred.squeeze(0)
                    
                    if pred.dim() == 3:
                        pred = pred.squeeze(0)
                    pred_np = pred.detach().cpu().float().numpy()
                    mk_np = mk.cpu().float().numpy()
                    pred_np = pred_np * mk_np  # mask invalid regions
                    pred_plot = pred_np[0,:,:]
                    # print(f"pred_np shape: {pred_np.shape}, mk shape: {mk_np.shape}")

                inp_np = inp.cpu().float().numpy()
                gt_plot = gt.cpu().float().numpy()
                inp_np = inp_np.transpose(1,2,0)

                # # choose a fringe channel to display
                # if inp_np.ndim == 3:
                #     C, H, W = inp_np.shape
                #     fringe_img = inp_np[0] if C >= 1 else inp_np.mean(0)
                # else:
                #     fringe_img = inp_np
                #     H, W = fringe_img.shape

                # meshgrid for surfaces
                Hgt, Wgt = gt_plot.shape
                Y, X = np.mgrid[0:Hgt, 0:Wgt]
                s = max(1, int(surf_stride))

                # mask invalid values for plotting
                # gt_plot = np.where(np.isfinite(gt_np), gt_np, np.nan)
                # pred_plot = np.where(np.isfinite(pred_np), pred_np, np.nan)

                gt_plot = -gt_plot
                gt_plot = gt_plot - gt_plot.min()

                # pred_plot = -pred_plot
                # pred_plot = pred_plot - pred_plot.min()

                # Column 1: fringe image (2D)
                ax1 = fig.add_subplot(rows, 4, 4* (r - 1) + 1)
                ax1.imshow(inp_np, cmap="gray")
                ax1.set_title(f"Fringe idx {int(ds_idx)}")
                ax1.axis("off")

                # Column 2: Ground Truth surface
                ax2 = fig.add_subplot(rows, 4, 4 * (r - 1) + 2, projection="3d")
                ax2.plot_surface(
                    X[::s, ::s],
                    Y[::s, ::s],
                    gt_plot[::s, ::s],
                    rstride=1,
                    cstride=1,
                    cmap="viridis",
                    linewidth=0,
                    antialiased=False,
                )
                ax2.set_title(f"Ground Truth{int(ds_idx)}")
                # ax2.set_xlabel("X")
                # ax2.set_ylabel("Y")
                # print("gt.shape",gt_plot[::s, ::s].shape)
                # print("pred.shape",pred_plot[::s, ::s].shape)
                # Column 3: Prediction surface
                ax3 = fig.add_subplot(rows, 4, 4 * (r - 1) + 3, projection="3d")
                ax3.plot_surface(
                    X[::s, ::s],
                    Y[::s, ::s],
                    pred_plot[::s, ::s],
                    rstride=1,
                    cstride=1,
                    cmap="viridis",
                    linewidth=0,
                    antialiased=False,
                )
                ax3.set_title(f"Prediction{int(ds_idx)}")
                # ax3.set_xlabel("X")
                # ax3.set_ylabel("Y")

                # --- Compute error map ---
                error_map = np.sqrt((gt_plot - pred_plot) ** 2)  # per-pixel RMSE (same as abs for single prediction)
                mae_value = np.mean(error_map)               # single MAE scalar

                # --- Column 4: Error visualization ---
                ax4 = fig.add_subplot(rows, 4, 4 * (r - 1) + 4)  # (add a new column if you want 4 columns per row)
                im = ax4.imshow(error_map, cmap="plasma")
                ax4.set_title(f"Error (MAE={mae_value:.3f})")
                ax4.axis("off")

                # # Add colorbar for error map
                # fig.colorbar(im, ax=ax4, fraction=0.046, pad=0.04)

            # plt.tight_layout()
            fig.subplots_adjust(hspace=0.5)
            plt.show()

    def test2(self, batch_size=1, ids = [10], surf_stride=4):

            test_dataset = FppDataset("test")
            test_loader = data.DataLoader(
                test_dataset, batch_size=batch_size, shuffle=False
            )
            self.model.eval()

            mae_sum, mse_sum, n = 0.0, 0.0, 0
            with torch.no_grad():
                for inputs, labels in test_loader:
                    inputs, labels = inputs.to(self.device), labels.to(self.device)
                    outputs = self.model(inputs)
                    # outputs = outputs * masks
                    # labels = labels * masks
                    if outputs.dim()==4 and outputs.size(1)==1: outputs = outputs.squeeze(1)
                    if labels.dim()==4 and labels.size(1)==1: labels = labels.squeeze(1)
                    # per-sample means, then average
                    b = outputs.size(0)
                    per_img_mae = (outputs - labels).abs().view(b, -1).mean(dim=1).sum().item()
                    per_img_mse = (outputs - labels).pow(2).view(b, -1).mean(dim=1).sum().item()
                    mae_sum += per_img_mae; mse_sum += per_img_mse; n += b
            mae = mae_sum / n
            rmse = float(np.sqrt(mse_sum / n))
            print(f"Test MAE: {mae:.6f}, Test RMSE: {rmse:.6f}")
        

            # visualization
            valid_ids = [i for i in ids if 0 <= i < len(test_dataset)]
            rows = len(valid_ids)   
            if rows > 0:
                fig = plt.figure(figsize=(12, 4 * rows))

                # fetch sample and run inference
                for r, ds_idx in enumerate(valid_ids, start=1):

                    inp, gt = test_dataset[ds_idx]
                    if gt.dim() == 3:
                        gt = gt.squeeze(0)

                    with torch.no_grad():
                        pred = self.model(inp.unsqueeze(0).to(self.device))
                        
                        pred = pred.squeeze(0)
                        
                        if pred.dim() == 3:
                            pred = pred.squeeze(0)
                        pred_np = pred.detach().cpu().float().numpy()
                        # mk_np = mk.cpu().float().numpy()
                        # pred_np = pred_np * mk_np  # mask invalid regions
                        pred_plot = pred_np
                        # print(f"pred_np shape: {pred_np.shape}, mk shape: {mk_np.shape}")

                    inp_np = inp.cpu().float().numpy()
                    gt_plot = gt.cpu().float().numpy()
                    inp_np = inp_np.transpose(1,2,0)

                    # # choose a fringe channel to display
                    # if inp_np.ndim == 3:
                    #     C, H, W = inp_np.shape
                    #     fringe_img = inp_np[0] if C >= 1 else inp_np.mean(0)
                    # else:
                    #     fringe_img = inp_np
                    #     H, W = fringe_img.shape

                    # meshgrid for surfaces
                    Hgt, Wgt = gt_plot.shape
                    Y, X = np.mgrid[0:Hgt, 0:Wgt]
                    s = max(1, int(surf_stride))

                    # mask invalid values for plotting
                    # gt_plot = np.where(np.isfinite(gt_np), gt_np, np.nan)
                    # pred_plot = np.where(np.isfinite(pred_np), pred_np, np.nan)

                    gt_plot = -gt_plot
                    gt_plot = gt_plot - gt_plot.min()

                    pred_plot = -pred_plot
                    pred_plot = pred_plot - pred_plot.min()

                    # Column 1: fringe image (2D)
                    ax1 = fig.add_subplot(rows, 4, 4* (r - 1) + 1)
                    ax1.imshow(inp_np, cmap="gray")
                    ax1.set_title(f"Fringe idx {int(ds_idx)}")
                    ax1.axis("off")

                    # Column 2: Ground Truth surface
                    ax2 = fig.add_subplot(rows, 4, 4 * (r - 1) + 2, projection="3d")
                    ax2.plot_surface(
                        X[::s, ::s],
                        Y[::s, ::s],
                        gt_plot[::s, ::s],
                        rstride=1,
                        cstride=1,
                        cmap="viridis",
                        linewidth=0,
                        antialiased=False,
                    )
                    ax2.set_title(f"Ground Truth{int(ds_idx)}")
                    # ax2.set_xlabel("X")
                    # ax2.set_ylabel("Y")
                    # print("gt.shape",gt_plot[::s, ::s].shape)
                    # print("pred.shape",pred_plot[::s, ::s].shape)
                    # Column 3: Prediction surface
                    ax3 = fig.add_subplot(rows, 4, 4 * (r - 1) + 3, projection="3d")
                    ax3.plot_surface(
                        X[::s, ::s],
                        Y[::s, ::s],
                        pred_plot[::s, ::s],
                        rstride=1,
                        cstride=1,
                        cmap="viridis",
                        linewidth=0,
                        antialiased=False,
                    )
                    ax3.set_title(f"Prediction{int(ds_idx)}")
                    # ax3.set_xlabel("X")
                    # ax3.set_ylabel("Y")

                    # --- Compute error map ---
                    error_map = np.sqrt((gt_plot - pred_plot) ** 2)  # per-pixel RMSE (same as abs for single prediction)
                    mae_value = np.mean(error_map)               # single MAE scalar

                    # --- Column 4: Error visualization ---
                    ax4 = fig.add_subplot(rows, 4, 4 * (r - 1) + 4)  # (add a new column if you want 4 columns per row)
                    im = ax4.imshow(error_map, cmap="plasma")
                    ax4.set_title(f"Error (MAE={mae_value:.3f})")
                    ax4.axis("off")

                    # # Add colorbar for error map
                    # fig.colorbar(im, ax=ax4, fraction=0.046, pad=0.04)

                # plt.tight_layout()
                fig.subplots_adjust(hspace=0.5)
                plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="U-Net Training or Testing with YAML config")
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        default="./config.yaml",
        help="Path to YAML config file",
    )
    args = parser.parse_args()

    # Load YAML config with OmegaConf and expose as args.input
    cfg = OmegaConf.load(args.config)
    args = cfg

    # model = UNet()
    # model = UNetVanilla()
    # model = NestedUNetsmall()
    model = fpp_networks[args.network]()

    # print model parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model total parameters: {total_params}, trainable parameters: {trainable_params}")

    trainer = Trainer(args.loss_type, model, log_dir=args.log_dir)

    mode = args.mode

    if mode == "train":
        trainer.train(
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            log_every_steps=args.log_every_steps,
            # save_every=args.save_every,
            save_path=args.save_path,
        )
    elif mode == "test":
        model_path = args.model_path
        if model_path:
            state_dict = torch.load(model_path, map_location=trainer.device)
            model_keys = list(state_dict.keys())
            needs_module = not any(
                k.startswith("module.") for k in model_keys
            ) and isinstance(trainer.model, nn.DataParallel)
            needs_unmodule = any(
                k.startswith("module.") for k in model_keys
            ) and not isinstance(trainer.model, nn.DataParallel)

            if needs_module:
                state_dict = {f"module.{k}": v for k, v in state_dict.items()}
            if needs_unmodule:
                state_dict = {
                    k.replace("module.", "", 1): v for k, v in state_dict.items()
                }

            trainer.model.load_state_dict(state_dict, strict=False)
            print(f"Loaded model from {model_path}")
        # test_file = args.test_file
        # if not test_file:
        #     raise ValueError("Please provide test_file in the YAML config for testing mode")
        trainer.test2()