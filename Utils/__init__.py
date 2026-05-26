# Inside Utils/__init__.py
from .losses import KLoss, FocalLoss, DiceLoss, PhaseRMSELoss, FocalDiceLoss, EdgeLoss, TotalLoss

# Map the string from your config.yaml (DiceFocal) to the actual Class
loss_functions = {
    "CrossEntropy": KLoss,
    "Dice": DiceLoss,
    "Focal": FocalLoss,
    "FocalDice": FocalDiceLoss,
    "PhaseRMSE": PhaseRMSELoss,
    "Edge": EdgeLoss,
    "TotalLoss": TotalLoss
}