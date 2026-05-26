# import torch
# import torch.nn as nn
# from torch import cat


# # ─────────────────────────────────────────────
# #  Inception branches (same as original UHRNet)
# # ─────────────────────────────────────────────

# class Branch0(nn.Module):
#     def __init__(self, in_ch, out_ch):
#         super().__init__()
#         self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=1)
#         self.bn   = nn.BatchNorm2d(out_ch)
#     def forward(self, x):
#         return self.bn(self.conv(x))

# class Branch1(nn.Module):
#     def __init__(self, in_ch, out_ch):
#         super().__init__()
#         self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
#         self.bn   = nn.BatchNorm2d(out_ch)
#     def forward(self, x):
#         return self.bn(self.conv(x))

# class Branch2(nn.Module):
#     def __init__(self, in_ch, out_ch):
#         super().__init__()
#         self.conv1 = nn.Conv2d(in_ch,  out_ch, kernel_size=3, padding=1)
#         self.bn1   = nn.BatchNorm2d(out_ch)
#         self.rl    = nn.LeakyReLU(inplace=True)
#         self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
#         self.bn2   = nn.BatchNorm2d(out_ch)
#     def forward(self, x):
#         return self.bn2(self.conv2(self.rl(self.bn1(self.conv1(x)))))

# class Branch3(nn.Module):
#     def __init__(self, in_ch, out_ch):
#         super().__init__()
#         self.conv1 = nn.Conv2d(in_ch,  out_ch, kernel_size=3, padding=1)
#         self.bn1   = nn.BatchNorm2d(out_ch)
#         self.rl1   = nn.LeakyReLU(inplace=True)
#         self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
#         self.bn2   = nn.BatchNorm2d(out_ch)
#         self.rl2   = nn.LeakyReLU(inplace=True)
#         self.conv3 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=2, dilation=2)
#         self.bn3   = nn.BatchNorm2d(out_ch)
#     def forward(self, x):
#         x = self.rl1(self.bn1(self.conv1(x)))
#         x = self.rl2(self.bn2(self.conv2(x)))
#         return self.bn3(self.conv3(x))

# class Branch4(nn.Module):
#     def __init__(self, in_ch, out_ch):
#         super().__init__()
#         self.conv1 = nn.Conv2d(in_ch,  out_ch, kernel_size=3, padding=1)
#         self.bn1   = nn.BatchNorm2d(out_ch)
#         self.rl1   = nn.LeakyReLU(inplace=True)
#         self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
#         self.bn2   = nn.BatchNorm2d(out_ch)
#         self.rl2   = nn.LeakyReLU(inplace=True)
#         self.conv3 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=2,  dilation=2)
#         self.bn3   = nn.BatchNorm2d(out_ch)
#         self.rl3   = nn.LeakyReLU(inplace=True)
#         self.conv4 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=5,  dilation=5)
#         self.bn4   = nn.BatchNorm2d(out_ch)
#     def forward(self, x):
#         x = self.rl1(self.bn1(self.conv1(x)))
#         x = self.rl2(self.bn2(self.conv2(x)))
#         x = self.rl3(self.bn3(self.conv3(x)))
#         return self.bn4(self.conv4(x))


# # ─────────────────────────────────────────────
# #  Core building blocks
# # ─────────────────────────────────────────────

# class ResB(nn.Module):
#     """Residual-Inception block (shared across encoder, both decoders)."""
#     def __init__(self, in_ch, out_ch):
#         super().__init__()
#         self.branch0 = Branch0(in_ch, out_ch)
#         self.branch1 = Branch1(in_ch, out_ch // 4)
#         self.branch2 = Branch2(in_ch, out_ch // 4)
#         self.branch3 = Branch3(in_ch, out_ch // 4)
#         self.branch4 = Branch4(in_ch, out_ch // 4)
#         self.rl = nn.LeakyReLU(inplace=True)
#     def forward(self, x):
#         x0 = self.branch0(x)
#         x5 = cat((self.branch1(x), self.branch2(x),
#                    self.branch3(x), self.branch4(x)), dim=1)
#         return self.rl(x0 + x5)

# class DownB(nn.Module):
#     def __init__(self, in_ch, out_ch):
#         super().__init__()
#         self.res  = ResB(in_ch, out_ch)
#         self.pool = nn.MaxPool2d(kernel_size=2)
#     def forward(self, x):
#         x1 = self.res(x)
#         return self.pool(x1), x1   # (pooled, skip)

# class UpB(nn.Module):
#     def __init__(self, in_ch, out_ch):
#         super().__init__()
#         self.up  = nn.ConvTranspose2d(in_ch, out_ch,
#                                       kernel_size=3, stride=2,
#                                       padding=1, output_padding=1)
#         self.res = ResB(out_ch * 2, out_ch)
#     def forward(self, x, skip):
#         return self.res(cat((self.up(x), skip), dim=1))

# class cbl(nn.Module):
#     def __init__(self, in_ch, out_ch):
#         super().__init__()
#         self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
#         self.bn   = nn.BatchNorm2d(out_ch)
#         self.rl   = nn.LeakyReLU(inplace=True)
#     def forward(self, x):
#         return self.rl(self.bn(self.conv(x)))

# class Outconv(nn.Module):
#     def __init__(self, in_ch, out_ch):
#         super().__init__()
#         self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=1)
#     def forward(self, x):
#         return self.conv(x)


# # ─────────────────────────────────────────────
# #  Fusion block
# #  Takes features from both decoders at a given
# #  level, fuses them, and produces updated
# #  features for each decoder going into the
# #  next level.
# # ─────────────────────────────────────────────

# class FusionBlock(nn.Module):
#     """
#     Bidirectional feature exchange between Decoder A and Decoder B.

#     Forward pass:
#         fused  = Conv(cat(xa, xb))       # shared representation
#         xa_out = Conv_A(cat(xa, fused))  # A enriched with B's info
#         xb_out = Conv_B(cat(xb, fused))  # B enriched with A's info
#     """
#     def __init__(self, ch):
#         super().__init__()
#         self.fuse  = cbl(ch * 2, ch)        # cross-decoder fusion
#         self.proj_a = cbl(ch * 2, ch)       # re-calibrate A
#         self.proj_b = cbl(ch * 2, ch)       # re-calibrate B

#     def forward(self, xa, xb):
#         fused  = self.fuse(cat((xa, xb), dim=1))
#         xa_out = self.proj_a(cat((xa, fused), dim=1))
#         xb_out = self.proj_b(cat((xb, fused), dim=1))
#         return xa_out, xb_out


# # ─────────────────────────────────────────────
# #  Dual-Decoder UHRNet
# # ─────────────────────────────────────────────

# class DualDecoderUHRNet(nn.Module):
#     """
#     UHRNet with two task-specific decoders and cross-decoder
#     fusion at every decoder level.

#     Architecture:
#         ┌─────────────────────────────────────┐
#         │         Shared encoder              │
#         │  DownB1→DownB2→DownB3→DownB4→Res   │
#         │  Multi-scale skip connections       │
#         └────────────┬────────────────────────┘
#                      │  (bottleneck features)
#              ┌───────┴───────┐
#         Decoder A        Decoder B
#         UpB A1 ──── Fusion1 ──── UpB B1
#         UpB A2 ──── Fusion2 ──── UpB B2
#         UpB A3 ──── Fusion3 ──── UpB B3
#         UpB A4 ──── Fusion4 ──── UpB B4
#           │                        │
#         Out A                    Out B
#     (segmentation)            (regression)

#     Args:
#         in_channels   : number of input image channels (default 1)
#         out_channels_a: output channels for Decoder A   (default 1)
#         out_channels_b: output channels for Decoder B   (default 1)
#     """

#     def __init__(self, in_channels=1, out_channels_a=1, out_channels_b=1):
#         super().__init__()

#         # ── Shared encoder ──────────────────────────────────────────
#         self.down1 = DownB(in_channels, 64)
#         self.down2 = DownB(64,  128)
#         self.down3 = DownB(128, 256)
#         self.down4 = DownB(256, 512)
#         self.res   = ResB(512, 1024)
#         self.drop  = nn.Dropout(0.3)

#         # ── Multi-scale skip-connection projections (computed once) ──
#         # Level-1 skip: aggregate x2_, x3_, x4_ → 64 ch
#         self.up1_  = nn.ConvTranspose2d(128, 32, kernel_size=3, stride=2,
#                                          padding=1, output_padding=1)
#         self.up2_  = nn.ConvTranspose2d(256, 32, kernel_size=3, stride=4,
#                                          output_padding=1)
#         self.up3_  = nn.ConvTranspose2d(512, 32, kernel_size=3, stride=8,
#                                          output_padding=5)
#         self.cov1  = cbl(96,  64)
#         self.cov1_ = cbl(128, 64)

#         # Level-2 skip: aggregate x1_, x3_, x4_ → 128 ch
#         self.down0_  = nn.Conv2d(64,  64,  kernel_size=2, stride=2)
#         self.up2__   = nn.ConvTranspose2d(256, 64, kernel_size=3, stride=2,
#                                            padding=1, output_padding=1)
#         self.up3__   = nn.ConvTranspose2d(512, 64, kernel_size=3, stride=4,
#                                            output_padding=1)
#         self.cov2    = cbl(192, 128)
#         self.cov2_   = cbl(256, 128)

#         # Level-3 skip: aggregate x1_, x2_, x4_ → 256 ch
#         self.down0__ = nn.Conv2d(64,  128, kernel_size=4, stride=4)
#         self.down1_  = nn.Conv2d(128, 128, kernel_size=2, stride=2)
#         self.up3___  = nn.ConvTranspose2d(512, 128, kernel_size=3, stride=2,
#                                            padding=1, output_padding=1)
#         self.cov3    = cbl(384, 256)
#         self.cov3_   = cbl(512, 256)

#         # ── Decoder A (e.g. segmentation / fringe order) ────────────
#         self.up1a = UpB(1024, 512)
#         self.up2a = UpB(512,  256)
#         self.up3a = UpB(256,  128)
#         self.up4a = UpB(128,   64)
#         self.outc_a = Outconv(64, out_channels_a)

#         # ── Decoder B (e.g. regression / depth profile) ─────────────
#         self.up1b = UpB(1024, 512)
#         self.up2b = UpB(512,  256)
#         self.up3b = UpB(256,  128)
#         self.up4b = UpB(128,   64)
#         self.outc_b = Outconv(64, out_channels_b)

#         # ── Fusion blocks (one per decoder level) ───────────────────
#         self.fusion1 = FusionBlock(512)
#         self.fusion2 = FusionBlock(256)
#         self.fusion3 = FusionBlock(128)
#         self.fusion4 = FusionBlock(64)

#     # ── Multi-scale skip helpers ─────────────────────────────────────

#     def _skip3(self, x1_, x2_, x3_, x4_):
#         """Level-3 enhanced skip → 256 ch."""
#         s = cat((self.down0__(x1_), self.down1_(x2_), self.up3___(x4_)), dim=1)
#         s = self.cov3(s)
#         s = cat((x3_, s), dim=1)
#         return self.cov3_(s)

#     def _skip2(self, x1_, x2_, x3_, x4_):
#         """Level-2 enhanced skip → 128 ch."""
#         s = cat((self.down0_(x1_), self.up2__(x3_), self.up3__(x4_)), dim=1)
#         s = self.cov2(s)
#         s = cat((x2_, s), dim=1)
#         return self.cov2_(s)

#     def _skip1(self, x1_, x2_, x3_, x4_):
#         """Level-1 enhanced skip → 64 ch."""
#         s = cat((self.up3_(x4_), self.up2_(x3_), self.up1_(x2_)), dim=1)
#         s = self.cov1(s)
#         s = cat((x1_, s), dim=1)
#         return self.cov1_(s)

#     # ── Forward ─────────────────────────────────────────────────────

#     def forward(self, x):
#         # ── Encoder ─────────────────────────────────────────────────
#         x1, x1_ = self.down1(x)       # x1_: 64 ch skip
#         x2, x2_ = self.down2(x1)      # x2_: 128 ch skip
#         x3, x3_ = self.down3(x2)      # x3_: 256 ch skip
#         x4, x4_ = self.down4(x3)      # x4_: 512 ch skip
#         x4  = self.drop(x4)
#         x5  = self.res(x4)             # bottleneck: 1024 ch

#         # ── Multi-scale skip connections (shared, computed once) ─────
#         sk3 = self._skip3(x1_, x2_, x3_, x4_)   # 256 ch
#         sk2 = self._skip2(x1_, x2_, x3_, x4_)   # 128 ch
#         sk1 = self._skip1(x1_, x2_, x3_, x4_)   #  64 ch

#         # ── Level 1: upsample from bottleneck ───────────────────────
#         xa = self.up1a(x5, x4_)        # 512 ch
#         xb = self.up1b(x5, x4_)        # 512 ch
#         xa, xb = self.fusion1(xa, xb)

#         # ── Level 2 ─────────────────────────────────────────────────
#         xa = self.up2a(xa, sk3)        # 256 ch
#         xb = self.up2b(xb, sk3)        # 256 ch
#         xa, xb = self.fusion2(xa, xb)

#         # ── Level 3 ─────────────────────────────────────────────────
#         xa = self.up3a(xa, sk2)        # 128 ch
#         xb = self.up3b(xb, sk2)        # 128 ch
#         xa, xb = self.fusion3(xa, xb)

#         # ── Level 4 ─────────────────────────────────────────────────
#         xa = self.up4a(xa, sk1)        #  64 ch
#         xb = self.up4b(xb, sk1)        #  64 ch
#         xa, xb = self.fusion4(xa, xb)

#         # ── Outputs ─────────────────────────────────────────────────
#         out_a = self.outc_a(xa)        # segmentation map
#         out_b = self.outc_b(xb)        # regression map

#         return out_a, out_b


# # ─────────────────────────────────────────────
# #  Quick sanity check
# # ─────────────────────────────────────────────
# if __name__ == "__main__":
#     model = DualDecoderUHRNet(in_channels=1,
#                                out_channels_a=1,
#                                out_channels_b=1)

#     total = sum(p.numel() for p in model.parameters())
#     print(f"Total parameters: {total / 1e6:.2f}M")

#     # Forward pass with a dummy batch
#     dummy = torch.randn(2, 1, 256, 256)
#     out_a, out_b = model(dummy)
#     print(f"Output A shape: {out_a.shape}")   # (2, 1, 256, 256)
#     print(f"Output B shape: {out_b.shape}")   # (2, 1, 256, 256)

import torch
import torch.nn as nn
from torch import cat


class Branch0(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=1)
        self.bn   = nn.BatchNorm2d(out_ch)
    def forward(self, x):
        return self.bn(self.conv(x))

class Branch1(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.bn   = nn.BatchNorm2d(out_ch)
    def forward(self, x):
        return self.bn(self.conv(x))

class Branch2(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch,  out_ch, kernel_size=3, padding=1)
        self.bn1   = nn.BatchNorm2d(out_ch)
        self.rl    = nn.LeakyReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.bn2   = nn.BatchNorm2d(out_ch)
    def forward(self, x):
        return self.bn2(self.conv2(self.rl(self.bn1(self.conv1(x)))))

class Branch3(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch,  out_ch, kernel_size=3, padding=1)
        self.bn1   = nn.BatchNorm2d(out_ch)
        self.rl1   = nn.LeakyReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.bn2   = nn.BatchNorm2d(out_ch)
        self.rl2   = nn.LeakyReLU(inplace=True)
        self.conv3 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=2, dilation=2)
        self.bn3   = nn.BatchNorm2d(out_ch)
    def forward(self, x):
        x = self.rl1(self.bn1(self.conv1(x)))
        x = self.rl2(self.bn2(self.conv2(x)))
        return self.bn3(self.conv3(x))

class Branch4(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch,  out_ch, kernel_size=3, padding=1)
        self.bn1   = nn.BatchNorm2d(out_ch)
        self.rl1   = nn.LeakyReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.bn2   = nn.BatchNorm2d(out_ch)
        self.rl2   = nn.LeakyReLU(inplace=True)
        self.conv3 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=2,  dilation=2)
        self.bn3   = nn.BatchNorm2d(out_ch)
        self.rl3   = nn.LeakyReLU(inplace=True)
        self.conv4 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=5,  dilation=5)
        self.bn4   = nn.BatchNorm2d(out_ch)
    def forward(self, x):
        x = self.rl1(self.bn1(self.conv1(x)))
        x = self.rl2(self.bn2(self.conv2(x)))
        x = self.rl3(self.bn3(self.conv3(x)))
        return self.bn4(self.conv4(x))

class ResB(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.branch0 = Branch0(in_ch, out_ch)
        self.branch1 = Branch1(in_ch, out_ch // 4)
        self.branch2 = Branch2(in_ch, out_ch // 4)
        self.branch3 = Branch3(in_ch, out_ch // 4)
        self.branch4 = Branch4(in_ch, out_ch // 4)
        self.rl = nn.LeakyReLU(inplace=True)
    def forward(self, x):
        x0 = self.branch0(x)
        x5 = cat((self.branch1(x), self.branch2(x),
                   self.branch3(x), self.branch4(x)), dim=1)
        return self.rl(x0 + x5)

class DownB(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.res  = ResB(in_ch, out_ch)
        self.pool = nn.MaxPool2d(kernel_size=2)
    def forward(self, x):
        x1 = self.res(x)
        return self.pool(x1), x1

class UpB(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up  = nn.ConvTranspose2d(in_ch, out_ch,
                                      kernel_size=3, stride=2,
                                      padding=1, output_padding=1)
        self.res = ResB(out_ch * 2, out_ch)
    def forward(self, x, skip):
        return self.res(cat((self.up(x), skip), dim=1))

class cbl(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.bn   = nn.BatchNorm2d(out_ch)
        self.rl   = nn.LeakyReLU(inplace=True)
    def forward(self, x):
        return self.rl(self.bn(self.conv(x)))

class Outconv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=1)
    def forward(self, x):
        return self.conv(x)


class FusionBlock(nn.Module):
    """
    Lightweight bidirectional fusion with dropout.
    Uses depthwise-separable style: fuse → split back.
    """
    def __init__(self, ch, dropout=0.3):
        super().__init__()
        self.fuse   = cbl(ch * 2, ch)
        self.proj_a = cbl(ch * 2, ch)
        self.proj_b = cbl(ch * 2, ch)
        self.drop   = nn.Dropout2d(dropout)

    def forward(self, xa, xb):
        fused  = self.drop(self.fuse(cat((xa, xb), dim=1)))
        xa_out = self.proj_a(cat((xa, fused), dim=1))
        xb_out = self.proj_b(cat((xb, fused), dim=1))
        return xa_out, xb_out


class DualDecoderUHRNet(nn.Module):
    """
    Lightweight Dual-Decoder UHRNet.

    base_ch controls the width of the entire network:
        base_ch=24  →  ~9M  params  (recommended for 7560 samples)
        base_ch=32  →  ~16M params
        base_ch=64  →  ~63M params  (original, too large)

    Filters at each level:
        [base_ch, 2*base_ch, 4*base_ch, 8*base_ch, 16*base_ch]
    """

    def __init__(self, in_channels=1, out_channels_a=1, out_channels_b=1,
                 base_ch=24):
        super().__init__()

        B = base_ch
        f = [B, B*2, B*4, B*8, B*16]   # filter sizes per level
        # skip branch projection width = f[i]//4  (quarter of level channel)
        sp = [max(4, fi // 4) for fi in f]   # skip projection channels

        self.f  = f
        self.sp = sp

        # ── Shared encoder ──────────────────────────────────────────
        self.down1 = DownB(in_channels, f[0])
        self.down2 = DownB(f[0], f[1])
        self.down3 = DownB(f[1], f[2])
        self.down4 = DownB(f[2], f[3])
        self.res   = ResB(f[3], f[4])
        self.drop  = nn.Dropout(0.3)

        # ── Multi-scale skip projections ────────────────────────────
        # Level-1 skip  →  f[0] ch
        self.up1_  = nn.ConvTranspose2d(f[1], sp[1], kernel_size=3, stride=2,
                                         padding=1, output_padding=1)
        self.up2_  = nn.ConvTranspose2d(f[2], sp[2], kernel_size=3, stride=4,
                                         output_padding=1)
        self.up3_  = nn.ConvTranspose2d(f[3], sp[3], kernel_size=3, stride=8,
                                         output_padding=5)
        self.cov1  = cbl(sp[1]+sp[2]+sp[3], f[0])
        self.cov1_ = cbl(f[0]+f[0],         f[0])

        # Level-2 skip  →  f[1] ch
        self.down0_  = nn.Conv2d(f[0], f[0], kernel_size=2, stride=2)
        self.up2__   = nn.ConvTranspose2d(f[2], f[0], kernel_size=3, stride=2,
                                           padding=1, output_padding=1)
        self.up3__   = nn.ConvTranspose2d(f[3], f[0], kernel_size=3, stride=4,
                                           output_padding=1)
        self.cov2    = cbl(f[0]*3, f[1])
        self.cov2_   = cbl(f[1]*2, f[1])

        # Level-3 skip  →  f[2] ch
        self.down0__ = nn.Conv2d(f[0], f[1], kernel_size=4, stride=4)
        self.down1_  = nn.Conv2d(f[1], f[1], kernel_size=2, stride=2)
        self.up3___  = nn.ConvTranspose2d(f[3], f[1], kernel_size=3, stride=2,
                                           padding=1, output_padding=1)
        self.cov3    = cbl(f[1]*3, f[2])
        self.cov3_   = cbl(f[2]*2, f[2])

        # ── Decoder A ───────────────────────────────────────────────
        self.up1a = UpB(f[4], f[3])
        self.up2a = UpB(f[3], f[2])
        self.up3a = UpB(f[2], f[1])
        self.up4a = UpB(f[1], f[0])
        self.outc_a = Outconv(f[0], out_channels_a)

        # ── Decoder B ───────────────────────────────────────────────
        self.up1b = UpB(f[4], f[3])
        self.up2b = UpB(f[3], f[2])
        self.up3b = UpB(f[2], f[1])
        self.up4b = UpB(f[1], f[0])
        self.outc_b = Outconv(f[0], out_channels_b)

        # ── Fusion blocks (with dropout) ────────────────────────────
        self.fusion1 = FusionBlock(f[3], dropout=0.3)
        self.fusion2 = FusionBlock(f[2], dropout=0.3)
        self.fusion3 = FusionBlock(f[1], dropout=0.3)
        self.fusion4 = FusionBlock(f[0], dropout=0.2)

        # ── Decoder dropout ─────────────────────────────────────────
        self.dec_drop = nn.Dropout2d(0.2)

    def _skip3(self, x1_, x2_, x3_, x4_):
        s = cat((self.down0__(x1_), self.down1_(x2_), self.up3___(x4_)), dim=1)
        s = self.cov3(s)
        return self.cov3_(cat((x3_, s), dim=1))

    def _skip2(self, x1_, x2_, x3_, x4_):
        s = cat((self.down0_(x1_), self.up2__(x3_), self.up3__(x4_)), dim=1)
        s = self.cov2(s)
        return self.cov2_(cat((x2_, s), dim=1))

    def _skip1(self, x1_, x2_, x3_, x4_):
        s = cat((self.up3_(x4_), self.up2_(x3_), self.up1_(x2_)), dim=1)
        s = self.cov1(s)
        return self.cov1_(cat((x1_, s), dim=1))

    def forward(self, x):
        # Encoder
        x1, x1_ = self.down1(x)
        x2, x2_ = self.down2(x1)
        x3, x3_ = self.down3(x2)
        x4, x4_ = self.down4(x3)
        x4  = self.drop(x4)
        x5  = self.res(x4)

        # Multi-scale skips (shared)
        sk3 = self._skip3(x1_, x2_, x3_, x4_)
        sk2 = self._skip2(x1_, x2_, x3_, x4_)
        sk1 = self._skip1(x1_, x2_, x3_, x4_)

        # Level 1
        xa = self.dec_drop(self.up1a(x5, x4_))
        xb = self.dec_drop(self.up1b(x5, x4_))
        xa, xb = self.fusion1(xa, xb)

        # Level 2
        xa = self.dec_drop(self.up2a(xa, sk3))
        xb = self.dec_drop(self.up2b(xb, sk3))
        xa, xb = self.fusion2(xa, xb)

        # Level 3
        xa = self.dec_drop(self.up3a(xa, sk2))
        xb = self.dec_drop(self.up3b(xb, sk2))
        xa, xb = self.fusion3(xa, xb)

        # Level 4
        xa = self.up4a(xa, sk1)
        xb = self.up4b(xb, sk1)
        xa, xb = self.fusion4(xa, xb)

        return self.outc_a(xa), self.outc_b(xb)


if __name__ == "__main__":
    print("="*45)
    for base_ch, label in [(16,"tiny"), (24,"recommended"), (32,"medium"), (64,"original")]:
        m = DualDecoderUHRNet(base_ch=base_ch)
        total     = sum(p.numel() for p in m.parameters())
        trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
        print(f"base_ch={base_ch:3d}  ({label:13s})  →  {total/1e6:.2f}M params")
    print("="*45)

    print("\nForward pass check (base_ch=24):")
    model = DualDecoderUHRNet(in_channels=1, out_channels_a=6, out_channels_b=1, base_ch=24)
    dummy = torch.randn(2, 1, 256, 256)
    out_a, out_b = model(dummy)
    print(f"  Out A (seg) : {out_a.shape}")
    print(f"  Out B (reg) : {out_b.shape}")