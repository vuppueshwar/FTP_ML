import torch
import torch.nn as nn
import torch.nn.functional as F

# --- Basic Conv Block ---
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(ConvBlock, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)

# --- Simple UNet++ Encoder-Decoder Block ---
class UNetPPBlock(nn.Module):
    def __init__(self, in_ch=3, out_ch=3):
        super(UNetPPBlock, self).__init__()

        # Encoder
        self.conv1 = ConvBlock(in_ch, 64)
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = ConvBlock(64, 128)
        self.pool2 = nn.MaxPool2d(2)
        self.conv3 = ConvBlock(128, 256)
        self.pool3 = nn.MaxPool2d(2)
        self.conv4 = ConvBlock(256, 512)

        # Decoder
        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = ConvBlock(512, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = ConvBlock(256, 128)
        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = ConvBlock(128, 64)

        self.out_conv = nn.Conv2d(64, out_ch, 1)

    def forward(self, x):
        # Encoder
        c1 = self.conv1(x)
        p1 = self.pool1(c1)
        c2 = self.conv2(p1)
        p2 = self.pool2(c2)
        c3 = self.conv3(p2)
        p3 = self.pool3(c3)
        c4 = self.conv4(p3)

        # Decoder
        u3 = self.up3(c4)
        d3 = self.dec3(torch.cat([u3, c3], dim=1))
        u2 = self.up2(d3)
        d2 = self.dec2(torch.cat([u2, c2], dim=1))
        u1 = self.up1(d2)
        d1 = self.dec1(torch.cat([u1, c1], dim=1))

        out = self.out_conv(d1)
        return out


# --- Dual-Stage Network (Desaturation + Depth) ---
class DD_UNetpp(nn.Module):
    def __init__(self, in_ch=1, mid_ch=1, out_ch=1):
        super(DD_UNetpp, self).__init__()

        # Stage 1: Desaturation network
        self.desaturate_net = UNetPPBlock(in_ch=in_ch, out_ch=mid_ch)

        # Stage 2: Depth estimation network
        self.depth_net = UNetPPBlock(in_ch=mid_ch, out_ch=out_ch)

    def forward(self, x):
        # 1️⃣ Remove saturation
        desat = self.desaturate_net(x)
        # 2️⃣ Predict depth using the cleaned image
        depth = self.depth_net(desat)
        return desat, depth



