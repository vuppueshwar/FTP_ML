import os
import yaml
import torch
import torch.nn as nn
import torch.utils.data as data
from argparse import ArgumentParser
from tqdm import tqdm
from Utils.losses import loss_functions   # adjust path if needed
from Networks import fpp_networks
from Utils.Datafpp import KDataset
pin_memory=False
import time
from Utils.losses import FocalLoss, DiceLoss, FocalDiceLoss, KPhaseLoss, PhaseRMSELoss
# -------------------------------
# TRAINER
# -------------------------------
class Trainer:
    def __init__(self, args):
        
        self.args = args
        
        # -------------------------------
        # DATASET
        # -------------------------------
        ds = KDataset
        self.train_loader = data.DataLoader(
            ds(mode="train", base_path=args.ds.data_path),
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=pin_memory
        )
        
        

        self.val_loader = data.DataLoader(
            ds(mode="val", base_path=args.ds.data_path),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=pin_memory
        )

        self.test_loader = data.DataLoader(
            ds(mode="test", base_path=args.ds.data_path),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=pin_memory
        )

        # -------------------------------
        # COMPUTE NUM_K_CLASSES
        # -------------------------------
        print("\nComputing NUM_K_CLASSES...")

        kmax = 0
        for i in range(100):
            sample = self.train_loader.dataset[i]
            k = sample["depth"]
            kmax = max(kmax, int(k.max()))

        self.num_classes = kmax + 1
        print("NUM_K_CLASSES:", self.num_classes)

        # -------------------------------
        # MODEL
        # -------------------------------
        kwargs = vars(args.N_kwargs) if args.N_kwargs is not None else {}
        if self.args.network == "TransUNetFPP":
            kwargs["n_classes"] = self.num_classes
        else:
            kwargs["out_channels"] = self.num_classes
        

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.model = fpp_networks[args.network](**kwargs)

        if torch.cuda.device_count() > 1:
            print("Using", torch.cuda.device_count(), "GPUs")
            self.model = torch.nn.DataParallel(self.model)

        self.model = self.model.to(self.device)

        print("Total parameters:", sum(p.numel() for p in self.model.parameters()))
        print("Trainable parameters:", sum(p.numel() for p in self.model.parameters() if p.requires_grad))

        # -------------------------------
        # LOSS (Label smoothing added)
        # -------------------------------
        # self.criterion = nn.CrossEntropyLoss(label_smoothing=0.05)


        

        self.focal_loss = FocalLoss()
        self.dice_loss = DiceLoss()
        self.combined_loss = FocalDiceLoss()
        self.phase_loss = PhaseRMSELoss()
        self.kphase_loss = KPhaseLoss()

        # -------------------------------
        # OPTIMIZER (AdamW)
        # -------------------------------
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=args.lr,
            weight_decay=1e-4
        )

        # -------------------------------
        # SCHEDULER (Cosine)
        # -------------------------------
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=args.epochs
        )

        # -------------------------------
        # EARLY STOPPING
        # -------------------------------
        self.patience = args.patience
        self.no_improve = 0

    # -------------------------------
    # TRAIN
    # -------------------------------
    # def train(self):

    #     train_start= time.time()
    #     best_val = float("inf")

    #     for epoch in range(self.args.epochs):

    #         self.model.train()
    #         train_loss = 0

    #         for batch in tqdm(self.train_loader, desc=f"Epoch {epoch+1}"):

    #             x = batch["image"].to(self.device)
    #             # print("Validation batch - x shape:", x.shape)
    #             y = batch["depth"].long().to(self.device)


    #             self.optimizer.zero_grad()
                
    #             out = self.model(x)
    #             loss = self.criterion(out, y)
    #             loss_focal = self.focal_loss(out, y)
    #             loss_dice = self.dice_loss(out, y)
    #             loss_combined = self.combined_loss(out, y)

    #             # Use combined loss for backprop
    #             loss = loss_combined
    #             loss.backward()
                
    #             # 🔥 Gradient clipping
    #             torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)

    #             self.optimizer.step()

    #             train_loss += loss.item()

    #         # Scheduler step AFTER epoch
    #         self.scheduler.step()

    #         train_loss /= len(self.train_loader)

    #         val_loss = self.validate()

    #         print(f"\nEpoch {epoch+1}")
    #         print(f"Train Loss: {train_loss:.4f}")
    #         print(f"Val Loss: {val_loss:.4f}")
    #         print(f"LR: {self.optimizer.param_groups[0]['lr']:.6f}")
           
    #         # -------------------------------
    #         # SAVE BEST + EARLY STOPPING
    #         # -------------------------------
    #         if val_loss < best_val:
    #             best_val = val_loss
    #             self.no_improve = 0
    #             torch.save(self.model.state_dict(), f"best_model_{self.args.network}.pth")
    #             print("✅ Saved best model")
    #         else:
    #             self.no_improve += 1
    #             print(f"No improvement ({self.no_improve}/{self.patience})")

    #             if self.no_improve >= self.patience:
    #                 print("🛑 Early stopping triggered")
    #                 break
    #     torch.cuda.synchronize()   # ✅ ensure GPU finished
    #     train_end = time.time()

    #     total_time = train_end - train_start

    #     print("\n⏱️ Total Training Time:")
    #     print(f"{total_time/60:.2f} minutes")
    #     print(f"{total_time/3600:.2f} hours")

    #     print("\nTraining finished.")
    #     self.test()

    # # -------------------------------
    # # VALIDATE
    # # -------------------------------
    # def validate(self):

    #     self.model.eval()
    #     val_loss = 0

    #     with torch.no_grad():
    #         for batch in self.val_loader:

    #             x = batch["image"].to(self.device)
    #             y = batch["depth"].long().to(self.device)
                
    #             out = self.model(x)
    #             seg_out = out[0]      # segmentation branch
    #             depth_out = out[1]    # regression branch

    #             # loss = self.criterion(out, y)
    #             loss = self.combined_loss(seg_out, y)
    #             val_loss += loss.item()

    #     return val_loss / len(self.val_loader)
    # --------------------------------------------------
# TRAIN
# --------------------------------------------------
    def train(self):

        import time
        from tqdm import tqdm

        train_start = time.time()
        best_val = float("inf")

        # -----------------------------------------
        # NEW JOINT LOSS
        # -----------------------------------------
        self.kphase_loss = KPhaseLoss(
            alpha=1.0,
            gamma=2.0,
            dice_weight=1.0,
            focal_weight=1.0,
            phase_weight=1.0
        )

        for epoch in range(self.args.epochs):

            self.model.train()
            train_loss = 0
            train_k_loss = 0
            train_phase_loss = 0

            for batch in tqdm(self.train_loader, desc=f"Epoch {epoch+1}"):

                x = batch["image"].to(self.device)

                # ground truth k
                y = batch["depth"].long().to(self.device)

                # ground truth phase
                gt_phase = batch["phase"].float().to(self.device)

                self.optimizer.zero_grad()

                # model returns:
                # pred_k_logits, pred_phase
                pred_k_logits, pred_phase = self.model(x)

                # -----------------------------------------
                # JOINT LOSS
                # -----------------------------------------
                loss, loss_k, loss_phase = self.kphase_loss(
                    pred_k_logits,
                    y,
                    pred_phase,
                    gt_phase
                )

                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    1.0
                )

                self.optimizer.step()

                train_loss += loss.item()
                train_k_loss += loss_k.item()
                train_phase_loss += loss_phase.item()

            self.scheduler.step()

            train_loss /= len(self.train_loader)
            train_k_loss /= len(self.train_loader)
            train_phase_loss /= len(self.train_loader)

            val_loss = self.validate()

            print(f"\nEpoch {epoch+1}")
            print(f"Train Total Loss : {train_loss:.4f}")
            print(f"Train K Loss     : {train_k_loss:.4f}")
            print(f"Train Phase RMSE : {train_phase_loss:.4f}")
            print(f"Val Loss         : {val_loss:.4f}")
            print(f"LR               : {self.optimizer.param_groups[0]['lr']:.6f}")

            # -----------------------------------------
            # SAVE BEST
            # -----------------------------------------
            if val_loss < best_val:

                best_val = val_loss
                self.no_improve = 0

                torch.save(
                    self.model.state_dict(),
                    f"best_model_{self.args.network}.pth"
                )

                print("✅ Saved best model")

            else:
                self.no_improve += 1

                print(
                    f"No improvement "
                    f"({self.no_improve}/{self.patience})"
                )

                if self.no_improve >= self.patience:
                    print("🛑 Early stopping triggered")
                    break

        torch.cuda.synchronize()

        train_end = time.time()
        total_time = train_end - train_start

        print("\n⏱️ Total Training Time:")
        print(f"{total_time/60:.2f} minutes")
        print(f"{total_time/3600:.2f} hours")

        print("\nTraining finished.")

        self.test()


    # --------------------------------------------------
    # VALIDATE
    # --------------------------------------------------
    def validate(self):

        self.model.eval()

        val_total = 0
        val_k = 0
        val_phase = 0

        with torch.no_grad():

            for batch in self.val_loader:

                x = batch["image"].to(self.device)

                y = batch["depth"].long().to(self.device)

                gt_phase = batch["phase"].float().to(self.device)

                pred_k_logits, pred_phase = self.model(x)

                loss, loss_k, loss_phase = self.kphase_loss(
                    pred_k_logits,
                    y,
                    pred_phase,
                    gt_phase
                )

                val_total += loss.item()
                val_k += loss_k.item()
                val_phase += loss_phase.item()

        val_total /= len(self.val_loader)
        val_k /= len(self.val_loader)
        val_phase /= len(self.val_loader)

        print(
            f"Val K Loss: {val_k:.4f} | "
            f"Val Phase RMSE: {val_phase:.4f}"
        )

        return val_total

    # -------------------------------
    # TEST
    # -------------------------------
    # def test(self):

    #     print("\nTesting...")

    #     self.model.load_state_dict(torch.load(f"best_model_{self.args.network}.pth", map_location=self.device))
    #     self.model.eval()

    #     correct = 0
    #     total = 0

    #     focal_total, dice_total, combined_total = 0, 0, 0

    #     with torch.no_grad():
    #         for batch_idx, batch in enumerate(self.test_loader):

    #             x = batch["image"].to(self.device)
    #             y = batch["depth"].long().to(self.device)

    #             out = self.model(x)
    #             seg_out = out[0]      # segmentation branch
    #             pred = torch.argmax(out, dim=1)

    #             # ✅ Accuracy
    #             mask = (y > 0)
    #             correct += (pred[mask] == y[mask]).sum().item()
    #             total += mask.sum().item()

    #             # ✅ Losses
    #             # loss_focal = self.focal_loss(out, y)
    #             seg_out = out[0]      # segmentation branch
    #             depth_out = out[1]    # regression branch

    #             loss_focal = self.focal_loss(seg_out, y)
    #             loss_dice = self.dice_loss(seg_out, y)
    #             loss_combined = self.combined_loss(seg_out, y)

    #             focal_total += loss_focal.item()
    #             dice_total += loss_dice.item()
    #             combined_total += loss_combined.item()

    #             # ✅ Print occasionally (avoid spam)
    #             if batch_idx % 50 == 0:
    #                 print(f"[Batch {batch_idx}] Focal: {loss_focal.item():.4f}, Dice: {loss_dice.item():.4f}, Combined: {loss_combined.item():.4f}")

    #     # ✅ Final Accuracy
    #     acc = correct / total if total > 0 else 0
    #     print(f"\n🎯 Test Accuracy: {acc*100:.2f}%")

    #     # ✅ Average Losses
    #     print("\n📊 Test Loss Summary:")
    #     print(f"Avg Focal Loss: {focal_total/len(self.test_loader):.4f}")
    #     print(f"Avg Dice Loss: {dice_total/len(self.test_loader):.4f}")
    #     print(f"Avg Combined Loss: {combined_total/len(self.test_loader):.4f}")

    #     from Utils.visualize import visualize_fringe_reconstruction

    #     visualize_fringe_reconstruction(
    #         model=self.model,
    #         dataloader=self.test_loader,
    #         device=self.device,
    #         k_shift=1,
    #         network_name=self.args.network
    #     )
    def test(self):

        print("\nTesting...")

        self.model.load_state_dict(
            torch.load(
                f"best_model_{self.args.network}.pth",
                map_location=self.device
            )
        )

        self.model.eval()

        correct = 0
        total = 0

        focal_total, dice_total, combined_total = 0, 0, 0

        # NEW
        mse_phase_total = 0
        rms_phase_total = 0
        rms_batches = 0

        with torch.no_grad():

            for batch_idx, batch in enumerate(self.test_loader):

                x = batch["image"].to(self.device)
                y = batch["depth"].long().to(self.device)

                # ground truth phase
                gt_phase = batch["phase"].float().to(self.device)

                # out = self.model(x)

                # seg_out = out[0]       # k logits / segmentation
                # pred_phase = out[1]    # predicted phase

                # pred = torch.argmax(out, dim=1)

                pred_k_logits, pred_phase = self.model(x)
                pred = torch.argmax(pred_k_logits, dim=1)
                # -----------------------------------
                # Accuracy
                # -----------------------------------
                mask = (y > 0)

                correct += (pred[mask] == y[mask]).sum().item()
                total += mask.sum().item()

                # -----------------------------------
                # Segmentation losses
                # -----------------------------------
                loss_focal = self.focal_loss(pred_k_logits, y)
                loss_dice = self.dice_loss(pred_k_logits, y)
                loss_combined = self.combined_loss(pred_k_logits, y)

                focal_total += loss_focal.item()
                dice_total += loss_dice.item()
                combined_total += loss_combined.item()

                # -----------------------------------
                # PHASE RMS
                # -----------------------------------
                diff = pred_phase.squeeze(1) - gt_phase

                mse = torch.mean(diff ** 2)
                rms = torch.sqrt(mse)

                mse_phase_total += mse.item()
                rms_phase_total += rms.item()
                rms_batches += 1

                # -----------------------------------
                # Print occasionally
                # -----------------------------------
                if batch_idx % 50 == 0:
                    print(
                        f"[Batch {batch_idx}] "
                        f"Focal: {loss_focal.item():.4f}, "
                        f"Dice: {loss_dice.item():.4f}, "
                        f"Combined: {loss_combined.item():.4f}, "
                        f"Phase RMS: {rms.item():.4f}"
                    )

        # -----------------------------------
        # Final Accuracy
        # -----------------------------------
        acc = correct / total if total > 0 else 0

        print(f"\n🎯 Test Accuracy: {acc*100:.2f}%")

        # -----------------------------------
        # Average losses
        # -----------------------------------
        print("\n📊 Test Loss Summary:")
        print(f"Avg Focal Loss: {focal_total/len(self.test_loader):.4f}")
        print(f"Avg Dice Loss: {dice_total/len(self.test_loader):.4f}")
        print(f"Avg Combined Loss: {combined_total/len(self.test_loader):.4f}")

        # -----------------------------------
        # Phase Error
        # -----------------------------------
        print("\n🌊 Phase Error:")
        print(f"Avg Phase MSE : {mse_phase_total/rms_batches:.6f}")
        print(f"Avg Phase RMS : {rms_phase_total/rms_batches:.6f}")

        from Utils.visualize import visualize_fringe_reconstruction

        visualize_fringe_reconstruction(
            model=self.model,
            dataloader=self.test_loader,
            device=self.device,
            k_shift=1,
            network_name=self.args.network
        )

# -------------------------------
# MAIN
# -------------------------------
if __name__ == "__main__":

    parser = ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    # args = type("obj", (object,), cfg)
    from types import SimpleNamespace

    def dict_to_obj(d):
        for k, v in d.items():
            if isinstance(v, dict):
                d[k] = dict_to_obj(v)
        return SimpleNamespace(**d)

    args = dict_to_obj(cfg)

    trainer = Trainer(args)
    trainer.train()