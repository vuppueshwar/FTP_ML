from functools import partial

from Networks.small_unet import NestedUNetsmall
from Networks.TransUNet.vit_seg_modeling import VisionTransformer 
from Networks.TransUNet.vit_seg_configs import get_r50_b16_config
from Networks.sfnet import SFNet
from Networks.unetpp import UNetPlusPlus
from Networks.small_unetpp import S_UNetPlusPlus
from Networks.DD_UNetpp import DD_UNetpp
from Networks.vanilla import vUNet
from Networks.mk_unet import MK_UNet
from Networks.UHRNet import UHRNet
from Networks.swin_transformer import SwinFPP
from Networks.Swin_UNet import SwinUnet
from Networks.sam2_fpp import SAM2FPP
from Networks.Trinet import TriNet
from Networks.UHRDNet import DualDecoderUHRNet
from Networks.UHRAT import UHRANet
from Networks.UHRTANet import UHRTANet
from Networks.MK_DA import MKDA_UNet
config = get_r50_b16_config()
VTFPP = partial(VisionTransformer, config=config, img_size=512)


fpp_networks = {
    "L_UNetpp": NestedUNetsmall,
    "TransUNetFPP": VTFPP,
    "SFNet": SFNet,
    "UNetPlusPlus": UNetPlusPlus,
    "small_unetpp": S_UNetPlusPlus,
    "DD_UNetpp": DD_UNetpp,
    "vUNet": vUNet,
    "MK_UNet": MK_UNet,
    "UHRNet": UHRNet,
    "SwinFPP": SwinFPP,
    "SwinUnet": SwinUnet,
    "SAM2FPP": SAM2FPP,
    "TriNet": TriNet,
    "DualDecoderUHRNet": DualDecoderUHRNet,
    "UHRANet": UHRANet,
    "UHRTANet": UHRTANet,
    "MKDA_UNet": MKDA_UNet,
}

