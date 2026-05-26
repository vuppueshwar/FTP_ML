"""
SFNet architecture-only PyTorch module
-------------------------------------
Dual-encoder, multi-scale feature fusion, and symmetric decoder
for Fringe Projection Profilometry (FPP) depth analysis.

Usage example:
    from Networks.sfnet import SFNet
    model = SFNet(in_channels=1, base_ch=32, out_ch=1)
    x1 = torch.randn(1,1,256,256)
    x2 = torch.randn(1,1,256,256)
    y = model(x1, x2)
    print(y.shape)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------
# Basic building blocks
# ---------------------------------
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, padding=1, use_bn=True):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=padding, bias=not use_bn)
        ]
        if use_bn:
            layers.append(nn.BatchNorm2d(out_ch))
        layers.append(nn.ReLU(inplace=True))

        layers.append(nn.Conv2d(out_ch, out_ch, kernel_size=kernel_size, padding=padding, bias=not use_bn))
        if use_bn:
            layers.append(nn.BatchNorm2d(out_ch))
        layers.append(nn.ReLU(inplace=True))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class EncoderBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = ConvBlock(in_ch, out_ch)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        s = self.conv(x)
        p = self.pool(s)
        return s, p


# ---------------------------------
# Decoder Block (Fixed)
# ---------------------------------
class DecoderBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        """
        in_ch: channels from lower (deeper) layer
        out_ch: target output channels after upsampling
        """
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = ConvBlock(out_ch * 2, out_ch)  # concat doubles channels

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, skip], dim=1)
        x = self.conv(x)
        return x


# ---------------------------------
# Feature Mixing Block
# ---------------------------------
class FeatureMixing(nn.Module):
    """
    Concatenate two feature maps (same shape) and fuse via convs.
    Replace with transformer block if global fusion is needed.
    """
    def __init__(self, ch):
        super().__init__()
        self.mix = nn.Sequential(
            nn.Conv2d(ch * 2, ch, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, kernel_size=1)
        )

    def forward(self, a, b):
        x = torch.cat([a, b], dim=1)
        return self.mix(x)


# ---------------------------------
# SFNet Architecture
# ---------------------------------
class SFNet(nn.Module):
    def __init__(self, in_channels=1, base_ch=32, out_ch=1):
        """
        Dual-encoder + multi-scale feature fusion + symmetric decoder
        """
        super().__init__()

        # Encoder 1
        self.enc1_1 = EncoderBlock(in_channels, base_ch)
        self.enc1_2 = EncoderBlock(base_ch, base_ch * 2)
        self.enc1_3 = EncoderBlock(base_ch * 2, base_ch * 4)
        self.enc1_4 = EncoderBlock(base_ch * 4, base_ch * 8)
        self.bott1 = ConvBlock(base_ch * 8, base_ch * 16)

        # Encoder 2
        self.enc2_1 = EncoderBlock(in_channels, base_ch)
        self.enc2_2 = EncoderBlock(base_ch, base_ch * 2)
        self.enc2_3 = EncoderBlock(base_ch * 2, base_ch * 4)
        self.enc2_4 = EncoderBlock(base_ch * 4, base_ch * 8)
        self.bott2 = ConvBlock(base_ch * 8, base_ch * 16)

        # Multi-scale feature mixing
        self.mix_bott = FeatureMixing(base_ch * 16)
        self.mix4 = FeatureMixing(base_ch * 8)
        self.mix3 = FeatureMixing(base_ch * 4)
        self.mix2 = FeatureMixing(base_ch * 2)
        self.mix1 = FeatureMixing(base_ch)

        # Decoder path
        self.dec4 = DecoderBlock(base_ch * 16, base_ch * 8)  # 512 -> 256
        self.dec3 = DecoderBlock(base_ch * 8, base_ch * 4)   # 256 -> 128
        self.dec2 = DecoderBlock(base_ch * 4, base_ch * 2)   # 128 -> 64
        self.dec1 = DecoderBlock(base_ch * 2, base_ch)       # 64 -> 32

        # Final output layer
        self.final = nn.Conv2d(base_ch, out_ch, kernel_size=1)

    def forward(self, x1, x2):
        # Encoder 1
        s11, p11 = self.enc1_1(x1)
        s12, p12 = self.enc1_2(p11)
        s13, p13 = self.enc1_3(p12)
        s14, p14 = self.enc1_4(p13)
        b1 = self.bott1(p14)

        # Encoder 2
        s21, p21 = self.enc2_1(x2)
        s22, p22 = self.enc2_2(p21)
        s23, p23 = self.enc2_3(p22)
        s24, p24 = self.enc2_4(p23)
        b2 = self.bott2(p24)

        # Multi-scale feature fusion
        mb = self.mix_bott(b1, b2)
        m4 = self.mix4(s14, s24)
        m3 = self.mix3(s13, s23)
        m2 = self.mix2(s12, s22)
        m1 = self.mix1(s11, s21)

        # Decoder path
        d4 = self.dec4(mb, m4)
        d3 = self.dec3(d4, m3)
        d2 = self.dec2(d3, m2)
        d1 = self.dec1(d2, m1)

        out = self.final(d1)
        return out


# ---------------------------------
# Smoke test
# ---------------------------------
if __name__ == '__main__':
    model = SFNet(in_channels=1, base_ch=32, out_ch=1)
    print(f"SFNet created. Params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    x1 = torch.randn(1, 1, 256, 256)
    x2 = torch.randn(1, 1, 256, 256)
    y = model(x1, x2)

    print("Input1:", x1.shape)
    print("Input2:", x2.shape)
    print("Output:", y.shape)
    print("Output min/max:", y.min().item(), y.max().item())
