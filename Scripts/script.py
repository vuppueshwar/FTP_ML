import os
import sys
import shutil
import time
import logging
from pathlib import Path
import argparse
import math
import numpy as np
from omegaconf import OmegaConf
import matplotlib.pyplot as plt

sys.path.append("/mnt/DATA/TIH/aE2EfppDL/IIT_TP")

import torch
import torch.nn as nn
import torch.utils.data as data
from torch.utils.tensorboard import SummaryWriter

from FPPDatasets import DatasetsFPP
from Networks import NetworksFPP
from losses import LossesFPP
from tqdm import tqdm


def prepare_experiment_dir(base_dir: str, dataset_name: str, model_name: str, clean: bool = False) -> Path:
    base = Path(base_dir) / dataset_name
    base.mkdir(parents=True, exist_ok=True)

    def init_exp_dir(exp_dir: Path) -> Path:
        exp_dir.mkdir(parents=True, exist_ok=True)
        (exp_dir / "tensorboard").mkdir(parents=True, exist_ok=True)
        (exp_dir / "models").mkdir(parents=True, exist_ok=True)
        return exp_dir

    if clean:
        existing = sorted(
            [p for p in base.glob(f"{model_name}_*") if p.is_dir()],
            key=lambda x: int(x.name.split("_")[-1])
        )
        if existing:
            exp_dir = existing[-1]
            shutil.rmtree(exp_dir)
        else:
            exp_dir = base / f"{model_name}_1"
        return init_exp_dir(exp_dir)

    else:
        count = 1
        while True:
            exp_dir = base / f"{model_name}_{count}"
            if exp_dir.exists():
                count += 1
            else:
                return init_exp_dir(exp_dir)


def setup_logger(log_file: Path):
    logger = logging.getLogger("TrainerLogger")
    logger.setLevel(logging.INFO)

    # file handler
    fh = logging.FileHandler(log_file, mode="a")
    fh.setLevel(logging.INFO)

    # console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)

    formatter = logging.Formatter("%(asctime)s - %(message)s", "%Y-%m-%d %H:%M:%S")
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)

    if not logger.handlers:
        logger.addHandler(fh)
        logger.addHandler(ch)

    return logger


def format_time(seconds):
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


class Trainer:
    def __init__(self, args):
        self.args = args

        assert torch.cuda.is_available(), "No GPU available. Training requires at least one CUDA device."
        self.device = torch.device("cuda")
        self.model = NetworksFPP[args.model]()

        if torch.cuda.device_count() > 1:
            print(f"Using {torch.cuda.device_count()} GPUs for Training")
            self.model = nn.DataParallel(self.model).to(self.device)
        else:
            print("Using single GPU for Trainingd")
            self.model = self.model.to(self.device)

        self.global_step = 0
        self.writer = None
        self.criterion = None
        self.optimizer = None
        self.scheduler = None
        self.logger = None
        self.save_path = None

        if args.mode == "train":
            # --------------------- setting up logging and directories ---------------------
            log_dir = prepare_experiment_dir(args.log_dir, args.dataset, args.model, clean=args.clean)
            self.writer = SummaryWriter(log_dir=str(log_dir / "tensorboard"))
            self.save_path = str(log_dir / "models")
            self.logger = setup_logger(log_dir / "log.txt")
            self.logger.info(f"Experiment Directory: {log_dir}")

            #----------------- model parameter count -----------------
            param_count = sum(p.numel() for p in self.model.parameters())
            self.logger.info(f"Model '{args.model}' parameter count: {param_count:,}")

            #----------------- loss function and dataset -----------------
            self.criterion = LossesFPP[args.losstype]()
            self.logger.info("Loading Dataset...")
            self.dataset = DatasetsFPP[args.dataset](mode="train", load_all=args.load_all)
            self.val_dataset = DatasetsFPP[args.dataset](mode="val", load_all=args.load_all)

        elif args.mode == "test":
            # ----------------- loading dataset  -----------------
            self.test_dataset = DatasetsFPP[args.dataset](mode="test", load_all=args.load_all)

            # ---------------- loading saved weights -----------------
            if args.model_path:
                state_dict = torch.load(args.model_path, map_location=self.device)
                model_keys = list(state_dict.keys())
                needs_module = not any(
                    k.startswith("module.") for k in model_keys
                ) and isinstance(self.model, nn.DataParallel)
                needs_unmodule = any(
                    k.startswith("module.") for k in model_keys
                ) and not isinstance(self.model, nn.DataParallel)

                if needs_module:
                    state_dict = {f"module.{k}": v for k, v in state_dict.items()}
                if needs_unmodule:
                    state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}

                missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
                if missing: print(f"Missing keys: {missing}")
                if unexpected: print(f"Unexpected keys: {unexpected}")
                print(f"Loaded model from {args.model_path}")

        else:
            raise ValueError("Invalid mode. Choose 'train' or 'test'.")

    def train(self, epochs=50, batch_size=4, lr=1e-4, save_every=10):
        
        # --------------------- setting up train and val data loaders ---------------------
        train_loader = data.DataLoader(
            self.dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=min(8, os.cpu_count() or 1),
            pin_memory=torch.cuda.is_available(),
            drop_last=False,
        )

        val_loader = data.DataLoader(
            self.val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=min(8, os.cpu_count() or 1),
            pin_memory=torch.cuda.is_available(),
            drop_last=False,
        )

        # --------------------- early stopping parameters ---------------------
        best_val = float("inf")
        epochs_no_improve = 0
        patience = 10

        # --------------------- setting up optimizer and scheduler ---------------------
        self.logger.info("Setting up optimizer and scheduler...")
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
            lr=lr,
            betas=(0.9, 0.99),
        )

        steps_per_epoch = len(train_loader)
        total_steps = steps_per_epoch * epochs
        warmup = int(0.1 * total_steps)

        def lr_lambda(s):
            if s < warmup:
                return (s + 1) / max(1, warmup)
            t = (s - warmup) / max(1, total_steps - warmup)
            return 0.5 * (1 + math.cos(math.pi * t))

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

        # --------------------- loss plotting parameters ---------------------
        accum_loss = 0.0
        accum_count = 0
        self.global_step = 0
        epoch_times = []

        # --------------------- training loop ---------------------
        self.logger.info("Starting training...")
        for epoch in range(epochs):
            self.model.train()
            epoch_start_time = time.time()

            for inputs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
                inputs, labels = inputs.to(self.device), labels.to(self.device)

                self.optimizer.zero_grad(set_to_none=True)
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()
                self.scheduler.step()

                accum_loss += loss.item()
                accum_count += 1
                self.global_step += 1

                self.writer.add_scalar("Loss/Train", loss.item(), self.global_step)
                self.writer.add_scalar("Loss/LR", self.optimizer.param_groups[0]["lr"], self.global_step)

            # --------------------- validation and checkpointing ---------------------
            if (epoch % save_every) == 0 or (epoch == epochs - 1):
                self.model.eval()
                val_loss_sum = 0.0
                val_count = 0
                with torch.no_grad():
                    for v_inp, v_lbl in val_loader:
                        v_inp, v_lbl = v_inp.to(self.device), v_lbl.to(self.device)
                        v_out = self.model(v_inp)
                        v_loss = self.criterion(v_out, v_lbl).item()
                        val_loss_sum += v_loss
                        val_count += 1
                avg_val_loss = val_loss_sum / max(1, val_count)
                self.writer.add_scalar("Loss/Val", avg_val_loss, self.global_step)
                self.logger.info(f"Epoch {epoch+1}/{epochs}[steps {self.global_step}], Val Loss: {avg_val_loss:.6f}")
                self.model.train()

                # ------------------------- saving best model and early stopping -------------------------
                if avg_val_loss < best_val:
                    best_val = avg_val_loss
                    epochs_no_improve = 0
                    if self.save_path:
                        sd = (
                            self.model.module.state_dict()
                            if isinstance(self.model, nn.DataParallel)
                            else self.model.state_dict()
                        )
                        torch.save(sd, os.path.join(self.save_path, "best.pth"))
                        
                        # Calculate timing information
                        avg_epoch_time = sum(epoch_times) / len(epoch_times) if epoch_times else 0
                        remaining_epochs = epochs - (epoch + 1)
                        estimated_remaining_time = avg_epoch_time * remaining_epochs
                        
                        self.logger.info(f"Model saved at {os.path.join(self.save_path, 'best.pth')} | "
                                       f"Avg epoch time: {format_time(avg_epoch_time)} | "
                                       f"Estimated remaining: {format_time(estimated_remaining_time)}")
                else:
                    epochs_no_improve += 1
                    self.logger.info(f"No improvement for {epochs_no_improve + 1} epoch(s).")
                    if epochs_no_improve >= patience:
                        self.logger.info(f"Early stopping at epoch {epoch+1}. Best val loss: {best_val:.6f}")
                        break

            avg_loss = accum_loss / max(1, accum_count)
            self.logger.info(f"Epoch {epoch+1}/{epochs}[steps {self.global_step}], Train Loss: {avg_loss:.6f}")

            # --------------------- resetting accumulators ---------------------
            accum_loss = 0.0
            accum_count = 0
            epoch_end_time = time.time()
            epoch_duration = epoch_end_time - epoch_start_time
            epoch_times.append(epoch_duration)

        if self.writer is not None:
            self.writer.flush()
            self.writer.close()

    def test(self, batch_size=8, ids=[10, 20, 30, 40]):
        
        # --------------------- setting up test data loader ---------------------
        test_loader = data.DataLoader(self.test_dataset, batch_size=batch_size, shuffle=False)
        self.model.eval()
        
        # --------------------- testing loop ---------------------
        mae_sum, mse_sum, n = 0.0, 0.0, 0
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = self.model(inputs)

                if outputs.dim() == 4 and outputs.size(1) == 1:
                    outputs = outputs.squeeze(1)
                if labels.dim() == 4 and labels.size(1) == 1:
                    labels = labels.squeeze(1)

                per_img_mae = (outputs - labels).abs().view(outputs.size(0), -1).mean(dim=1)
                per_img_mse = (outputs - labels).pow(2).view(outputs.size(0), -1).mean(dim=1)

                mae_sum += per_img_mae.sum().item()
                mse_sum += per_img_mse.sum().item()
                n += outputs.size(0)

        # --------------------- reporting results ---------------------
        mae = mae_sum / n
        rmse = float(np.sqrt(mse_sum / n))
        print(f"Test MAE: {mae:.6f}, Test RMSE: {rmse:.6f}")

        # ---------------------- visualization of selected samples ---------------------
        valid_ids = [i for i in ids if 0 <= i < len(self.test_dataset)]
        rows = len(valid_ids)

        if rows > 0:
            fig = plt.figure(figsize=(12, 4 * rows))

            for r, ds_idx in enumerate(valid_ids, start=1):

                inp, gt = self.test_dataset[ds_idx] 
                
                with torch.no_grad():
                    pred = self.model(inp.unsqueeze(0).to(self.device))
                    pred = pred.squeeze(0)
                    if pred.dim() == 3 and pred.size(0) == 1:
                        pred = pred.squeeze(0)

                if gt.dim() == 3 and gt.size(0) == 1:
                    gt = gt.squeeze(0)
                if inp.dim() == 3 and inp.size(0) == 1:
                    inp = inp.squeeze(0)

                fringe_img = inp.cpu().float().numpy()
                gt_np = gt.cpu().float().numpy()
                pred_np = pred.detach().cpu().float().numpy()

                H, W = gt_np.shape
                Y, X = np.mgrid[0:H, 0:W]

                # normalize GT for better visualization
                gt_plot = -gt_np
                gt_plot = gt_plot - gt_plot.min()

                pred_plot = -pred_np
                pred_plot = pred_plot - pred_plot.min()

                # Column 1: input image
                ax1 = fig.add_subplot(rows, 4, 4 * (r - 1) + 1)
                ax1.imshow(fringe_img, cmap="gray")
                ax1.set_title(f"Fringe idx {int(ds_idx)}")
                ax1.axis("off")

                # Column 2: Ground Truth surface
                ax2 = fig.add_subplot(rows, 4, 4 * (r - 1) + 2, projection="3d")
                surf1 = ax2.plot_surface(X, Y, gt_plot, cmap="viridis",
                                        linewidth=0, antialiased=False)
                ax2.set_title(f"Ground Truth {int(ds_idx)}")
                fig.colorbar(surf1, ax=ax2, shrink=0.7, aspect=10, pad=0.2)

                # Column 3: Prediction surface
                ax3 = fig.add_subplot(rows, 4, 4 * (r - 1) + 3, projection="3d")
                surf2 = ax3.plot_surface(X, Y, pred_plot, cmap="viridis",
                                        linewidth=0, antialiased=False)
                ax3.set_title(f"Prediction {int(ds_idx)}")
                fig.colorbar(surf2, ax=ax3, shrink=0.7, aspect=10, pad=0.2)

                # Column 4: Error map
                error_map = np.abs(gt_plot - pred_plot)
                mae_value = np.mean(error_map)

                ax4 = fig.add_subplot(rows, 4, 4 * (r - 1) + 4)
                im = ax4.imshow(error_map, cmap="plasma")
                ax4.set_title(f"Error (MAE={mae_value:.3f})")
                ax4.axis("off")
                fig.colorbar(im, ax=ax4, fraction=0.046, pad=0.04)

            fig.subplots_adjust(hspace=0.5)
            plt.show()

    def test2(self, batch_size=8, top_k=4):
        # --------------------- setting up test data loader ---------------------
        test_loader = data.DataLoader(self.test_dataset, batch_size=batch_size, shuffle=False)
        self.model.eval()

        # --------------------- testing loop ---------------------
        mae_sum, mse_sum, n = 0.0, 0.0, 0
        per_image_maes = []  # store (idx, mae) for each sample

        with torch.no_grad():
            start_idx = 0
            for inputs, labels in test_loader:
                bsz = inputs.size(0)
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = self.model(inputs)

                if outputs.dim() == 4 and outputs.size(1) == 1:
                    outputs = outputs.squeeze(1)
                if labels.dim() == 4 and labels.size(1) == 1:
                    labels = labels.squeeze(1)

                # shape [batch_size]
                per_img_mae = (outputs - labels).abs().view(bsz, -1).mean(dim=1)
                per_img_mse = (outputs - labels).pow(2).view(bsz, -1).mean(dim=1)

                mae_sum += per_img_mae.sum().item()
                mse_sum += per_img_mse.sum().item()
                n += bsz

                # record each image's mae
                for j in range(bsz):
                    per_image_maes.append((start_idx + j, per_img_mae[j].item()))

                start_idx += bsz

        # --------------------- reporting results ---------------------
        mae = mae_sum / n
        rmse = float(np.sqrt(mse_sum / n))
        print(f"Test MAE: {mae:.6f}, Test RMSE: {rmse:.6f}")

        # ---------------------- visualization: lowest MAE samples ---------------------
        # per_image_maes.sort(key=lambda x: x[1])  # sort by mae ascending
        per_image_maes.sort(key=lambda x: x[1], reverse=True)  # sort by mae descending
        selected = per_image_maes[:top_k]
        rows = len(selected)

        if rows > 0:
            fig = plt.figure(figsize=(12, 4 * rows))

            for r, (ds_idx, mae_value) in enumerate(selected, start=1):
                inp, gt = self.test_dataset[ds_idx]

                with torch.no_grad():
                    pred = self.model(inp.unsqueeze(0).to(self.device))
                    pred = pred.squeeze(0)
                    if pred.dim() == 3 and pred.size(0) == 1:
                        pred = pred.squeeze(0)

                if gt.dim() == 3 and gt.size(0) == 1:
                    gt = gt.squeeze(0)
                if inp.dim() == 3 and inp.size(0) == 1:
                    inp = inp.squeeze(0)

                fringe_img = inp.cpu().float().numpy()
                gt_np = gt.cpu().float().numpy()
                pred_np = pred.detach().cpu().float().numpy()

                H, W = gt_np.shape
                Y, X = np.mgrid[0:H, 0:W]

                # normalize for visualization
                gt_plot = -gt_np
                gt_plot = gt_plot - gt_plot.min()

                pred_plot = -pred_np
                pred_plot = pred_plot - pred_plot.min()

                # Column 1: input image
                ax1 = fig.add_subplot(rows, 4, 4 * (r - 1) + 1)
                ax1.imshow(fringe_img, cmap="gray")
                ax1.set_title(f"Fringe idx {ds_idx}")
                ax1.axis("off")

                # Column 2: Ground Truth surface
                ax2 = fig.add_subplot(rows, 4, 4 * (r - 1) + 2, projection="3d")
                surf1 = ax2.plot_surface(X, Y, gt_plot, cmap="viridis", linewidth=0, antialiased=False)
                ax2.set_title(f"Ground Truth {ds_idx}")
                fig.colorbar(surf1, ax=ax2, shrink=0.7, aspect=10, pad=0.2)

                # Column 3: Prediction surface
                ax3 = fig.add_subplot(rows, 4, 4 * (r - 1) + 3, projection="3d")
                surf2 = ax3.plot_surface(X, Y, pred_plot, cmap="viridis", linewidth=0, antialiased=False)
                ax3.set_title(f"Prediction {ds_idx}")
                fig.colorbar(surf2, ax=ax3, shrink=0.7, aspect=10, pad=0.2)

                # Column 4: Error map
                error_map = np.abs(gt_plot - pred_plot)
                ax4 = fig.add_subplot(rows, 4, 4 * (r - 1) + 4)
                im = ax4.imshow(error_map, cmap="plasma")
                ax4.set_title(f"Error (MAE={mae_value:.3f})")
                ax4.axis("off")
                fig.colorbar(im, ax=ax4, fraction=0.046, pad=0.04)

            fig.subplots_adjust(hspace=0.5)
            plt.show()

if __name__ == "__main__":

    #--------------------- passing arguments as yaml config file ---------------------
    parser = argparse.ArgumentParser(description="Training or Testing with YAML config")
    parser.add_argument("--config", "-c", type=str, default="./config.yaml", help="Path to YAML config file")
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    args = cfg

    #--------------------- creating Trainer and calling train/test ---------------------
    trainer = Trainer(args)

    if args.mode == "train":
        trainer.train(
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            save_every=args.save_every,
        )
    elif args.mode == "test":
        trainer.test2()
