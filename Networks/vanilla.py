import torch
from torch import nn

# ------------------------- VGG Block -------------------------
class VGGBlock(nn.Module):
    def __init__(self, in_chs, mid_chs, out_chs):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(in_chs, mid_chs, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(mid_chs)
        self.conv2 = nn.Conv2d(mid_chs, out_chs, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_chs)

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        return out

# ------------------------- vUNet -------------------------
class vUNet(nn.Module):
    def __init__(self, out_channels=1, in_channels=1, base_filters=32,deep_supervision=False):
        super().__init__()
        filters = [
            base_filters,
            base_filters * 2,
            base_filters * 4,
            base_filters * 8,
            base_filters * 16
        ]

        self.pool = nn.MaxPool2d(2, 2)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)

        self.conv0_0 = VGGBlock(in_channels, filters[0], filters[0])
        self.conv1_0 = VGGBlock(filters[0], filters[1], filters[1])
        self.conv2_0 = VGGBlock(filters[1], filters[2], filters[2])
        self.conv3_0 = VGGBlock(filters[2], filters[3], filters[3])
        self.conv4_0 = VGGBlock(filters[3], filters[4], filters[4])

        self.conv3_1 = VGGBlock(filters[3] + filters[4], filters[3], filters[3])
        self.conv2_2 = VGGBlock(filters[2] + filters[3], filters[2], filters[2])
        self.conv1_3 = VGGBlock(filters[1] + filters[2], filters[1], filters[1])
        self.conv0_4 = VGGBlock(filters[0] + filters[1], filters[0], filters[0])

        self.final = nn.Conv2d(filters[0], out_channels, kernel_size=1)

    def forward(self, x):
        x0_0 = self.conv0_0(x)
        x1_0 = self.conv1_0(self.pool(x0_0))
        x2_0 = self.conv2_0(self.pool(x1_0))
        x3_0 = self.conv3_0(self.pool(x2_0))
        x4_0 = self.conv4_0(self.pool(x3_0))

        x3_1 = self.conv3_1(torch.cat([x3_0, self.up(x4_0)], dim=1))
        x2_2 = self.conv2_2(torch.cat([x2_0, self.up(x3_1)], dim=1))
        x1_3 = self.conv1_3(torch.cat([x1_0, self.up(x2_2)], dim=1))
        x0_4 = self.conv0_4(torch.cat([x0_0, self.up(x1_3)], dim=1))

        return self.final(x0_4)

# ------------------------- vUNetpp -------------------------
class vUNetpp(nn.Module):
    def __init__(self, out_chs=1, in_chs=1):
        super().__init__()
        filters = [32, 64, 128, 256, 512]

        self.pool = nn.MaxPool2d(2, 2)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        
        self.conv0_0 = VGGBlock(in_chs, filters[0], filters[0])
        self.conv1_0 = VGGBlock(filters[0], filters[1], filters[1])
        self.conv2_0 = VGGBlock(filters[1], filters[2], filters[2])
        self.conv3_0 = VGGBlock(filters[2], filters[3], filters[3])
        self.conv4_0 = VGGBlock(filters[3], filters[4], filters[4])

        self.conv0_1 = VGGBlock(filters[0] + filters[1], filters[0], filters[0])
        self.conv1_1 = VGGBlock(filters[1] + filters[2], filters[1], filters[1])
        self.conv2_1 = VGGBlock(filters[2] + filters[3], filters[2], filters[2])
        self.conv3_1 = VGGBlock(filters[3] + filters[4], filters[3], filters[3])

        self.conv0_2 = VGGBlock(filters[0] * 2 + filters[1], filters[0], filters[0])
        self.conv1_2 = VGGBlock(filters[1] * 2 + filters[2], filters[1], filters[1])
        self.conv2_2 = VGGBlock(filters[2] * 2 + filters[3], filters[2], filters[2])

        self.conv0_3 = VGGBlock(filters[0] * 3 + filters[1], filters[0], filters[0])
        self.conv1_3 = VGGBlock(filters[1] * 3 + filters[2], filters[1], filters[1])

        self.conv0_4 = VGGBlock(filters[0] * 4 + filters[1], filters[0], filters[0])

        self.final = nn.Conv2d(filters[0], out_chs, kernel_size=1)

    def forward(self, x):
        x0_0 = self.conv0_0(x)
        x1_0 = self.conv1_0(self.pool(x0_0))
        x0_1 = self.conv0_1(torch.cat([x0_0, self.up(x1_0)], dim=1))

        x2_0 = self.conv2_0(self.pool(x1_0))
        x1_1 = self.conv1_1(torch.cat([x1_0, self.up(x2_0)], dim=1))
        x0_2 = self.conv0_2(torch.cat([x0_0, x0_1, self.up(x1_1)], dim=1))
        x3_0 = self.conv3_0(self.pool(x2_0))
        x2_1 = self.conv2_1(torch.cat([x2_0, self.up(x3_0)], dim=1))
        x1_2 = self.conv1_2(torch.cat([x1_0, x1_1, self.up(x2_1)], dim=1))
        x0_3 = self.conv0_3(torch.cat([x0_0, x0_1, x0_2, self.up(x1_2)], dim=1))

        x4_0 = self.conv4_0(self.pool(x3_0))
        x3_1 = self.conv3_1(torch.cat([x3_0, self.up(x4_0)], dim=1))
        x2_2 = self.conv2_2(torch.cat([x2_0, x2_1, self.up(x3_1)], dim=1))
        x1_3 = self.conv1_3(torch.cat([x1_0, x1_1, x1_2, self.up(x2_2)], dim=1))
        x0_4 = self.conv0_4(torch.cat([x0_0, x0_1, x0_2, x0_3, self.up(x1_3)], dim=1))

        return self.final(x0_4)
    
if __name__ == "__main__":
    model1 = vUNet()
    model2 = vUNetpp()
    x = torch.randn((2, 3, 512, 512))
    out1 = model1(x)
    out2 = model2(x)
    print("vUNet output shape:", out1.shape)
    print("vUNetpp output shape:", out2.shape)