import os
import sys
import logging
import math
import numpy as np
from omegaconf import OmegaConf
from argparse import ArgumentParser
from tqdm import tqdm
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import GradScaler, autocast

from Networks import fpp_networks
from Utils import loss_functions
from Utils.FPP_Dataset import get_dataloaders
from Utils.visualize import visualize_fringe_reconstruction


class Trainer:
    def __init__(self, args):
        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required")

        self.use_amp = getattr(args, 'use_amp', True)
        self.scaler = GradScaler() if self.use_amp else None

        # ---------------- LOGGING ----------------
        base = args.log_dir
        self.root_dir = os.path.join(base, args.dataset_type, args.network, args.experiment)
        os.makedirs(self.root_dir, exist_ok=True)

        self.log_path = os.path.join(self.root_dir, "log.txt")
        self.logger = self._setup_logger(self.log_path)
        self.writer = SummaryWriter(os.path.join(self.root_dir, "tensorboard"))

        # Log training configuration
        self.logger.info("=" * 60)
        self.logger.info("Initializing Trainer")
        self.logger.info(f"Configuration: {OmegaConf.to_yaml(args)}")
        self.logger.info("=" * 60)

        # ---------------- DATA ----------------
        self.train_loader, self.val_loader, self.test_loader, self.num_classes, self.k_shift = get_dataloaders(self.args)

        if len(self.train_loader) == 0:
            raise RuntimeError("Empty train loader")
        
        if len(self.val_loader) == 0:
            self.logger.warning("Validation loader is empty. Validation will be skipped.")
        
        if len(self.test_loader) == 0:
            self.logger.warning("Test loader is empty. Testing will be skipped.")

        self.logger.info(f"Dataset: Train={len(self.train_loader)} batches, Val={len(self.val_loader)} batches, Test={len(self.test_loader)} batches")
        self.logger.info(f"Number of classes: {self.num_classes}, K-shift: {self.k_shift}")

        # ---------------- MODEL ----------------
        network_kwargs = args.N_kwargs or {}
        network_kwargs['in_channels'] = 3
        network_kwargs['out_channels'] = self.num_classes

        self.model = fpp_networks[args.network](**network_kwargs).to(self.device)

        if torch.cuda.device_count() > 1:
            self.model = nn.DataParallel(self.model)
            self.logger.info(f"Using DataParallel with {torch.cuda.device_count()} GPUs")
        else:
            self.logger.info(f"Using single GPU")

        # Count parameters
        total_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.logger.info(f"Total trainable parameters: {total_params:,}")

        # ---------------- LOSS (FIXED) ----------------
        loss_kwargs = getattr(args, 'loss_kwargs', {})
        # Set reduction to 'none' for per-pixel masking if not specified
        if 'reduction' not in loss_kwargs:
            loss_kwargs['reduction'] = 'none'
        
        # Keep ignore_index if provided (for background class)
        self.criterion = loss_functions[args.loss_type](**loss_kwargs)
        self.logger.info(f"Loss function: {args.loss_type} with kwargs: {loss_kwargs}")

        # ---------------- OPTIMIZER & SCHEDULER ----------------
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), 
            lr=self.args.lr,
            weight_decay=getattr(args, 'weight_decay', 1e-4)
        )
        
        # Learning rate scheduler with cosine annealing
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, 
            T_max=self.args.epochs,
            eta_min=getattr(args, 'min_lr', 1e-6)
        )
        
        # Early stopping parameters
        self.patience = getattr(args, 'patience', 15)
        self.best_val_loss = float('inf')
        self.epochs_no_improve = 0
        
        # Gradient clipping
        self.grad_clip = getattr(args, 'grad_clip', 1.0)
        
        self.global_step = 0

    def _setup_logger(self, log_path):
        logger = logging.getLogger("Trainer")
        logger.setLevel(logging.INFO)
        if logger.handlers:
            return logger

        fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
        ch = logging.StreamHandler()
        ch.setFormatter(fmt)
        logger.addHandler(ch)

        fh = logging.FileHandler(log_path, mode='a')
        fh.setFormatter(fmt)
        logger.addHandler(fh)

        return logger

    def calculate_accuracy(self, preds, targets, mask):
        """Calculate accuracy on valid foreground pixels only"""
        valid = mask == 1
        if valid.sum() == 0:
            return 0.0
        return (preds[valid] == targets[valid]).float().mean().item()

    def calculate_iou(self, preds, targets, mask):
        """Calculate IoU for each class (excluding background if needed)"""
        valid = mask == 1
        if valid.sum() == 0:
            return [0.0] * self.num_classes
        
        ious = []
        for cls in range(self.num_classes):
            pred_cls = (preds == cls) & valid
            target_cls = (targets == cls) & valid
            intersection = (pred_cls & target_cls).sum().item()
            union = (pred_cls | target_cls).sum().item()
            iou = intersection / (union + 1e-8)
            ious.append(iou)
        return ious

    def validate(self):
        """Validation function with proper error handling"""
        if len(self.val_loader) == 0:
            self.logger.warning("No validation data available")
            return float('inf'), 0.0, 0.0
            
        self.model.eval()
        total_loss = 0.0
        total_acc = 0.0
        total_iou = None
        num_batches = 0

        with torch.no_grad():
            loop = tqdm(self.val_loader, desc="Validation", leave=False)
            for batch in loop:
                inputs, mask, k_target, _, _, _ = batch
                inputs = inputs.to(self.device)
                mask = mask.to(self.device)
                k_target = k_target.to(self.device)

                outputs = self.model(inputs)
                
                # Handle different loss output shapes
                self.criterion = nn.CrossEntropyLoss(ignore_index=0)
                loss = self.criterion(outputs, k_target)
                if loss.dim() == 4:  # rare custom loss
                    loss = loss.sum(dim=1)
                elif loss.dim() == 3:  # normal case
                    pass # Sum over classes to get per-pixel loss
                

                preds = torch.argmax(outputs, dim=1)
                acc = self.calculate_accuracy(preds, k_target, mask)
                
                # Calculate IoU
                ious = self.calculate_iou(preds, k_target, mask)
                if total_iou is None:
                    total_iou = [0.0] * self.num_classes
                for i, iou in enumerate(ious):
                    total_iou[i] += iou

                total_loss += loss.item()
                total_acc += acc
                num_batches += 1
                
                loop.set_postfix(loss=loss.item(), acc=acc)

        avg_loss = total_loss / num_batches
        avg_acc = total_acc / num_batches
        avg_iou = [iou / num_batches for iou in total_iou]
        mean_iou = sum(avg_iou[1:]) / max(1, len(avg_iou[1:]))  # Exclude background

        self.model.train()
        return avg_loss, avg_acc, mean_iou

    def save_checkpoint(self, epoch, is_best=False):
        """Save checkpoint with full training state"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'num_classes': self.num_classes,
            'k_shift': self.k_shift,
            'global_step': self.global_step,
            'args': self.args
        }
        
        # Save regular checkpoint
        checkpoint_path = os.path.join(self.root_dir, f"checkpoint_epoch_{epoch}.pt")
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model if applicable
        if is_best:
            best_path = os.path.join(self.root_dir, "best_model.pt")
            torch.save(checkpoint, best_path)
            self.logger.info(f"Saved best model to {best_path} (Epoch {epoch})")
        
        # Also save just weights for easier loading
        weights_path = os.path.join(self.root_dir, f"weights_epoch_{epoch}.pt")
        torch.save(self.model.state_dict(), weights_path)
        
        return checkpoint_path

    def load_checkpoint(self, checkpoint_path, load_optimizer=True):
        """Load checkpoint and optionally resume training"""
        if not os.path.exists(checkpoint_path):
            self.logger.error(f"Checkpoint not found: {checkpoint_path}")
            return None
            
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # Load model state
        if isinstance(self.model, nn.DataParallel):
            self.model.module.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        
        if load_optimizer:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            self.best_val_loss = checkpoint['best_val_loss']
            self.global_step = checkpoint.get('global_step', 0)
            
            self.logger.info(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
            self.logger.info(f"Best validation loss so far: {self.best_val_loss:.6f}")
            return checkpoint['epoch']
        else:
            self.logger.info(f"Loaded model weights from {checkpoint_path}")
            return None

    def train(self):
        """Main training loop with all improvements"""
        self.logger.info("=" * 60)
        self.logger.info("Starting training...")
        self.logger.info("=" * 60)
        
        start_epoch = 0
        
        # Resume from checkpoint if specified
        if hasattr(self.args, 'resume_from') and self.args.resume_from:
            start_epoch = self.load_checkpoint(self.args.resume_from, load_optimizer=True)
            if start_epoch is not None:
                start_epoch += 1  # Resume from next epoch
            else:
                start_epoch = 0
        
        for epoch in range(start_epoch, self.args.epochs):
            self.model.train()
            epoch_loss = 0.0
            epoch_acc = 0.0
            num_batches = 0

            loop = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{self.args.epochs}")
            
            # Reset gradients
            self.optimizer.zero_grad()

            for batch_idx, batch in enumerate(loop):
                inputs, mask, k_target, _, _, _ = batch
                inputs = inputs.to(self.device)
                mask = mask.to(self.device)
                k_target = k_target.to(self.device)

                # Forward pass with mixed precision
                with autocast(enabled=self.use_amp):
                    outputs = self.model(inputs)
                    loss = self.criterion(outputs, k_target)
                    
                    # Handle different loss output shapes
                    if loss.dim() == 4:  # [B, C, H, W]
                        loss = loss.sum(dim=1)  # Sum over classes
                    
                    valid = (mask == 1)
                    loss = (loss * valid).sum() / (valid.sum() + 1e-8)

                # Backward pass with gradient scaling
                self.scaler.scale(loss).backward()
                
                # Gradient clipping
                if self.grad_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                
                # Optimizer step
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()

                # Calculate accuracy
                preds = torch.argmax(outputs, dim=1)
                acc = self.calculate_accuracy(preds, k_target, mask)

                epoch_loss += loss.item()
                epoch_acc += acc
                num_batches += 1
                self.global_step += 1

                # Update progress bar
                current_lr = self.optimizer.param_groups[0]['lr']
                loop.set_postfix(loss=loss.item(), acc=acc, lr=f"{current_lr:.2e}")
                
                # TensorBoard logging (every 10 steps)
                if self.global_step % 10 == 0:
                    self.writer.add_scalar("Train/Loss", loss.item(), self.global_step)
                    self.writer.add_scalar("Train/Accuracy", acc, self.global_step)
                    self.writer.add_scalar("Train/LearningRate", current_lr, self.global_step)

            # End of epoch - update scheduler
            self.scheduler.step()
            
            # Calculate epoch averages
            avg_epoch_loss = epoch_loss / num_batches
            avg_epoch_acc = epoch_acc / num_batches
            
            # Validation
            if len(self.val_loader) > 0:
                val_loss, val_acc, val_miou = self.validate()
                
                # Log to tensorboard
                self.writer.add_scalar("Val/Loss", val_loss, epoch)
                self.writer.add_scalar("Val/Accuracy", val_acc, epoch)
                self.writer.add_scalar("Val/MeanIoU", val_miou, epoch)
                
                # Log to console
                self.logger.info(
                    f"Epoch {epoch+1}/{self.args.epochs} | "
                    f"Train Loss: {avg_epoch_loss:.4f} | Train Acc: {avg_epoch_acc:.4f} | "
                    f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val mIoU: {val_miou:.4f}"
                )
                
                # Early stopping check
                if val_loss < self.best_val_loss - 1e-6:
                    self.best_val_loss = val_loss
                    self.epochs_no_improve = 0
                    self.save_checkpoint(epoch + 1, is_best=True)
                    self.logger.info(f"New best model! Validation loss: {val_loss:.6f}")
                else:
                    self.epochs_no_improve += 1
                    self.logger.info(f"No improvement for {self.epochs_no_improve} epoch(s). Best: {self.best_val_loss:.6f}")
                    
                    if self.epochs_no_improve >= self.patience:
                        self.logger.info(f"Early stopping triggered at epoch {epoch+1}")
                        break
            else:
                # No validation - save checkpoint periodically
                self.logger.info(
                    f"Epoch {epoch+1}/{self.args.epochs} | "
                    f"Train Loss: {avg_epoch_loss:.4f} | Train Acc: {avg_epoch_acc:.4f}"
                )
            
            # Save checkpoint every N epochs
            save_every = getattr(self.args, 'save_every', 10)
            if (epoch + 1) % save_every == 0:
                self.save_checkpoint(epoch + 1, is_best=False)
                self.logger.info(f"Saved checkpoint at epoch {epoch+1}")

        # End of training
        if self.writer:
            self.writer.close()
        
        self.logger.info("=" * 60)
        self.logger.info("Training completed!")
        self.logger.info(f"Best validation loss: {self.best_val_loss:.6f}")
        self.logger.info("=" * 60)
        
        # Run testing
        self.test()

    def test(self):
        """Comprehensive testing with error handling"""
        if len(self.test_loader) == 0:
            self.logger.error("Test loader is empty. Skipping testing.")
            return
        
        self.logger.info("Starting evaluation on test set...")
        
        # Load best model
        best_model_path = os.path.join(self.root_dir, "best_model.pt")
        if os.path.exists(best_model_path):
            self.logger.info(f"Loading best model from {best_model_path}")
            checkpoint = torch.load(best_model_path, map_location=self.device)
            
            # Handle both full checkpoint and state dict
            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
            else:
                state_dict = checkpoint
            
            # Remove 'module.' prefix if necessary
            if isinstance(self.model, nn.DataParallel):
                new_state_dict = {}
                for k, v in state_dict.items():
                    name = k.replace('module.', '')
                    new_state_dict[name] = v
                self.model.module.load_state_dict(new_state_dict)
            else:
                self.model.load_state_dict(state_dict)
        else:
            self.logger.warning(f"Best model not found at {best_model_path}. Using current model.")
        
        self.model.eval()
        
        fringe_period = self.args.ds.get('fringe_period', 640/31)
        mae_sum = 0.0
        mse_sum = 0.0
        valid_pixel_count = 0
        
        # Per-class error tracking
        class_errors = {i: [] for i in range(self.num_classes)}

        with torch.no_grad():
            loop = tqdm(self.test_loader, desc="Testing")
            for batch in loop:
                inputs, mask, k_target, _, phi_wrapped, _ = batch
                inputs = inputs.to(self.device)
                mask = mask.to(self.device)
                phi_wrapped = phi_wrapped.to(self.device)
                k_target = k_target.to(self.device)  # FIXED: Move to device

                outputs = self.model(inputs)
                k_pred_shifted = torch.argmax(outputs, dim=1)

                # Reverse k-shift
                k_pred = k_pred_shifted.float() - self.k_shift
                k_target = k_target.float() - self.k_shift

                # Reconstruct depth
                phi_pred = k_pred * 2 * np.pi + phi_wrapped
                phi_true = k_target * 2 * np.pi + phi_wrapped

                depth_pred = phi_pred * (fringe_period / (2 * np.pi))
                depth_true = phi_true * (fringe_period / (2 * np.pi))

                # Calculate errors on valid pixels
                valid = (mask == 1)
                if valid.sum() > 0:
                    abs_error = (depth_pred[valid] - depth_true[valid]).abs()
                    sq_error = (depth_pred[valid] - depth_true[valid]).pow(2)
                    
                    # Per-class error
                    for class_id in range(self.num_classes):
                        class_mask = (k_target_shifted == class_id) & valid
                        if class_mask.sum() > 0:
                            class_error = abs_error[class_mask].mean().item()
                            class_errors[class_id].append(class_error)

                    mae_sum += abs_error.sum().item()
                    mse_sum += sq_error.sum().item()
                    valid_pixel_count += valid.sum().item()
                    
                    loop.set_postfix(MAE=f"{mae_sum/valid_pixel_count:.6f}")

        # Calculate final metrics
        if valid_pixel_count > 0:
            mae = mae_sum / valid_pixel_count
            rmse = np.sqrt(mse_sum / valid_pixel_count)
            
            # Calculate per-class MAE
            per_class_mae = {}
            for class_id, errors in class_errors.items():
                if errors:
                    per_class_mae[class_id] = np.mean(errors)
            
            # Log results
            self.logger.info("=" * 60)
            self.logger.info("FINAL TEST RESULTS")
            self.logger.info(f"Test MAE: {mae:.6f}")
            self.logger.info(f"Test RMSE: {rmse:.6f}")
            self.logger.info(f"Valid pixels: {valid_pixel_count:,}")
            self.logger.info("\nPer-Class MAE:")
            for class_id, error in sorted(per_class_mae.items()):
                self.logger.info(f"  Class {class_id}: {error:.6f}")
            self.logger.info("=" * 60)
            
            # Also log to file
            with open(self.log_path, 'a') as f:
                f.write("\n" + "=" * 60 + "\n")
                f.write("FINAL TEST RESULTS\n")
                f.write(f"Test MAE: {mae:.6f}\n")
                f.write(f"Test RMSE: {rmse:.6f}\n")
                f.write(f"Valid pixels: {valid_pixel_count:,}\n")
                f.write("Per-Class MAE:\n")
                for class_id, error in sorted(per_class_mae.items()):
                    f.write(f"  Class {class_id}: {error:.6f}\n")
                f.write("=" * 60 + "\n")
        else:
            self.logger.error("No valid pixels found in test set!")
            mae, rmse = float('inf'), float('inf')

        # Generate visualization
        try:
            model_to_use = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
            
            vis_save_path = os.path.join(self.root_dir, "final_visualization.png")
            self.logger.info(f"Generating visualization at {vis_save_path}")
            
            visualize_fringe_reconstruction(
                model=model_to_use,
                dataloader=self.test_loader,
                device=self.device,
                save_path=vis_save_path,
                k_shift=self.k_shift,
                fringe_period=fringe_period
            )
            self.logger.info("Visualization completed successfully")
        except Exception as e:
            self.logger.error(f"Visualization failed: {e}")
        
        return {'mae': mae, 'rmse': rmse, 'per_class_mae': per_class_mae}


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--config", type=str, default="./config.yaml")
    parser.add_argument("--test-only", action="store_true", help="Run only testing")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    
    # Override with command line arguments
    if args.resume:
        cfg.resume_from = args.resume
    
    trainer = Trainer(cfg)
    
    if args.test_only:
        trainer.test()
    else:
        trainer.train()