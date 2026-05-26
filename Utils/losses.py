import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------
# BASIC CROSS ENTROPY LOSS
# --------------------------------------------------
class KLoss(nn.Module):
    """
    Standard CrossEntropy for k-class prediction
    Background = class 0
    """

    def __init__(self):
        super().__init__()
        self.ce = nn.CrossEntropyLoss()

    def forward(self, logits, target):
        return self.ce(logits, target)


# --------------------------------------------------
# FOCAL LOSS (SAM2 STYLE)
# --------------------------------------------------
class FocalLoss(nn.Module):
    """
    Pixel-wise Focal Loss with foreground weighting
    """

    def __init__(self, gamma=2.0, bg_weight=0.05):
        super().__init__()
        self.gamma = gamma
        self.bg_weight = bg_weight

    def forward(self, logits, target, mask_gt=None):

        ce = F.cross_entropy(logits, target, reduction="none")
        pt = torch.exp(-ce)

        focal = ((1 - pt) ** self.gamma) * ce

        # foreground emphasis
        if mask_gt is not None:
            weight_map = torch.where(
                mask_gt == 1,
                1.0,
                self.bg_weight
            )
            focal = focal * weight_map

        return focal.mean()


# --------------------------------------------------
# DICE LOSS
# --------------------------------------------------
# class DiceLoss(nn.Module):
#     """
#     Multi-class Dice Loss
#     """

#     def forward(self, logits, target):

#         probs = torch.softmax(logits, dim=1)

#         target_onehot = F.one_hot(
#             target,
#             num_classes=logits.shape[1]
#         ).permute(0, 3, 1, 2).float()

#         intersection = (probs * target_onehot).sum(dim=(2, 3))
#         union = probs.sum(dim=(2, 3)) + target_onehot.sum(dim=(2, 3))

#         dice = (2 * intersection + 1e-6) / (union + 1e-6)

#         return 1 - dice.mean()

class DiceLoss(nn.Module):

    def forward(self, logits, target, mask_gt=None):

        probs         = torch.softmax(logits, dim=1)
        target_onehot = F.one_hot(target, num_classes=logits.shape[1])\
                          .permute(0, 3, 1, 2).float()

        if mask_gt is not None:
            # ✅ Guard against empty mask
            if mask_gt.sum() == 0:
                return torch.tensor(0.0, device=logits.device)

            mask_exp      = mask_gt.unsqueeze(1)
            probs         = probs * mask_exp
            target_onehot = target_onehot * mask_exp

        intersection = (probs * target_onehot).sum(dim=(2, 3))
        union        = probs.sum(dim=(2, 3)) + target_onehot.sum(dim=(2, 3))
        dice         = (2 * intersection + 1e-6) / (union + 1e-6)

        return 1 - dice.mean()


# --------------------------------------------------
# PHASE RMSE LOSS
# --------------------------------------------------
# class PhaseRMSELoss(nn.Module):
#     def forward(self, pred_phase, gt_phase):

#         diff = pred_phase - gt_phase

#         # wrap difference to [-pi, pi]
#         diff = torch.atan2(torch.sin(diff), torch.cos(diff))

#         return torch.sqrt(
#             (diff ** 2).mean() + 1e-8
#         )
# class PhaseRMSELoss(nn.Module):

#     def forward(self, pred_phase, gt_phase):

#         diff = pred_phase - gt_phase

#         return torch.sqrt(
#             (diff ** 2).mean() + 1e-8
#         )


class PhaseRMSELoss(nn.Module):

    def forward(self, pred_phase, gt_phase, mask_gt=None):

        diff = pred_phase - gt_phase

        if mask_gt is not None:
            valid = (mask_gt > 0)

            # ✅ Guard against empty mask
            if valid.sum() == 0:
                return torch.tensor(0.0, device=pred_phase.device)

            diff = diff[valid]

        return torch.sqrt((diff ** 2).mean() + 1e-8)
# --------------------------------------------------
# EDGE LOSS
# --------------------------------------------------
class EdgeLoss(nn.Module):
    """
    CrossEntropy only on edge pixels
    """

    def forward(self, logits, target, edge_mask):

        ce_map = F.cross_entropy(
            logits,
            target,
            reduction="none"
        )

        edge_pixels = (edge_mask == 1)

        if edge_pixels.sum() > 0:
            return ce_map[edge_pixels].mean()

        return torch.tensor(
            0.0,
            device=logits.device
        )


# --------------------------------------------------
# FOCAL + DICE
# --------------------------------------------------
class FocalDiceLoss(nn.Module):
    """
    Main segmentation loss
    """

    def __init__(self):
        super().__init__()

        self.focal = FocalLoss()
        self.dice = DiceLoss()

    def forward(self, logits, target, mask_gt=None):

        loss_focal = self.focal(
            logits,
            target,
            mask_gt
        )

        loss_dice = self.dice(
            logits,
            target,
            mask_gt
        )

        return 0.5 * loss_focal + 0.5 * loss_dice


# --------------------------------------------------
# FULL SAM2 STYLE LOSS
# --------------------------------------------------
class TotalLoss(nn.Module):
    """
    Final training loss:
    Segmentation + Phase RMSE + Edge Loss
    """

    def __init__(
        self,
        rmse_weight=0.5,
        edge_weight=0.5
    ):
        super().__init__()

        self.seg = FocalDiceLoss()
        self.rmse = PhaseRMSELoss()
        self.edge = EdgeLoss()

        self.rw = rmse_weight
        self.ew = edge_weight

    def forward(
        self,
        logits,
        target,
        mask_gt,
        pred_phase,
        gt_phase,
        edge_mask
    ):

        loss_seg = self.seg(
            logits,
            target,
            mask_gt
        )

        loss_rmse = self.rmse(
            pred_phase,
            gt_phase,
            mask_gt
        )

        loss_edge = self.edge(
            logits,
            target,
            edge_mask
        )

        total = (
            loss_seg
            + self.rw * loss_rmse
            + self.ew * loss_edge
        )

        return total


# --------------------------------------------------
# LOSS REGISTRY
# --------------------------------------------------
loss_functions = {
    "CrossEntropy": KLoss,
    "Dice": DiceLoss,
    "Focal": FocalLoss,
    "FocalDice": FocalDiceLoss,
    "PhaseRMSE": PhaseRMSELoss,
    "Edge": EdgeLoss,
    "TotalLoss": TotalLoss
}