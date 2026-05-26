import torch
import torch.nn as nn
import torch.nn.functional as F

# assume conv2_depth, VGGB, NestedUNetsmall are defined with bias=False + masking
def conv2_depth(in_ch, out_ch, kernel_size, pad):
    depth_conv = nn.Conv2d(in_ch, in_ch, kernel_size, padding=pad, groups=in_ch, bias=False)
    point_conv = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
    return nn.Sequential(depth_conv, point_conv)

class VGGB(nn.Module):
    def __init__(self, in_channels, middle_channels, out_channels):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.conv1 = conv2_depth(in_channels, middle_channels, 3, pad=1)
        self.bn1 = nn.Identity()   # no shift/scale
        self.conv2 = conv2_depth(middle_channels, out_channels, 3, pad=1)
        self.bn2 = nn.Identity()

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        return out

class NestedUNetsmall(nn.Module):
    def __init__(self, num_classes=1, input_channels=1, deep_supervision=False, **kwargs):
        super().__init__()
        nb_filter = [8, 16, 32, 64, 128]
        self.deep_supervision = deep_supervision
        self.pool = nn.MaxPool2d(2, 2)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)

        self.conv0_0 = VGGB(input_channels, nb_filter[0], nb_filter[0])
        self.conv1_0 = VGGB(nb_filter[0], nb_filter[1], nb_filter[1])
        self.conv2_0 = VGGB(nb_filter[1], nb_filter[2], nb_filter[2])
        self.conv3_0 = VGGB(nb_filter[2], nb_filter[3], nb_filter[3])
        self.conv4_0 = VGGB(nb_filter[3], nb_filter[4], nb_filter[4])

        self.conv0_1 = VGGB(nb_filter[0] + nb_filter[1], nb_filter[0], nb_filter[0])
        self.conv1_1 = VGGB(nb_filter[1] + nb_filter[2], nb_filter[1], nb_filter[1])
        self.conv2_1 = VGGB(nb_filter[2] + nb_filter[3], nb_filter[2], nb_filter[2])
        self.conv3_1 = VGGB(nb_filter[3] + nb_filter[4], nb_filter[3], nb_filter[3])

        self.conv0_2 = VGGB(nb_filter[0]*2 + nb_filter[1], nb_filter[0], nb_filter[0])
        self.conv1_2 = VGGB(nb_filter[1]*2 + nb_filter[2], nb_filter[1], nb_filter[1])
        self.conv2_2 = VGGB(nb_filter[2]*2 + nb_filter[3], nb_filter[2], nb_filter[2])

        self.conv0_3 = VGGB(nb_filter[0]*3 + nb_filter[1], nb_filter[0], nb_filter[0])
        self.conv1_3 = VGGB(nb_filter[1]*3 + nb_filter[2], nb_filter[1], nb_filter[1])

        self.conv0_4 = VGGB(nb_filter[0]*4 + nb_filter[1], nb_filter[0], nb_filter[0])

        if self.deep_supervision:
            self.final1 = conv2_depth(nb_filter[0], num_classes, kernel_size=1, pad=0)
            self.final2 = conv2_depth(nb_filter[0], num_classes, kernel_size=1, pad=0)
            self.final3 = conv2_depth(nb_filter[0], num_classes, kernel_size=1, pad=0)
            self.final4 = conv2_depth(nb_filter[0], num_classes, kernel_size=1, pad=0)
        else:
            self.finaly = conv2_depth(nb_filter[0], 1, kernel_size=3, pad=1)

    def forward(self, input):
        # mask: 1 where any channel of input is nonzero, else 0
        mask = (input.abs().sum(dim=1, keepdim=True) != 0).float()

        x0_0 = self.conv0_0(input)
        x1_0 = self.conv1_0(self.pool(x0_0))
        x0_1 = self.conv0_1(torch.cat([x0_0, self.up(x1_0)], 1))

        x2_0 = self.conv2_0(self.pool(x1_0))
        x1_1 = self.conv1_1(torch.cat([x1_0, self.up(x2_0)], 1))
        x0_2 = self.conv0_2(torch.cat([x0_0, x0_1, self.up(x1_1)], 1))

        x3_0 = self.conv3_0(self.pool(x2_0))
        x2_1 = self.conv2_1(torch.cat([x2_0, self.up(x3_0)], 1))
        x1_2 = self.conv1_2(torch.cat([x1_0, x1_1, self.up(x2_1)], 1))
        x0_3 = self.conv0_3(torch.cat([x0_0, x0_1, x0_2, self.up(x1_2)], 1))

        x4_0 = self.conv4_0(self.pool(x3_0))
        x3_1 = self.conv3_1(torch.cat([x3_0, self.up(x4_0)], 1))
        x2_2 = self.conv2_2(torch.cat([x2_0, x2_1, self.up(x3_1)], 1))
        x1_3 = self.conv1_3(torch.cat([x1_0, x1_1, x1_2, self.up(x2_2)], 1))
        x0_4 = self.conv0_4(torch.cat([x0_0, x0_1, x0_2, x0_3, self.up(x1_3)], 1))

        if self.deep_supervision:
            outs = [self.final1(x0_1), self.final2(x0_2), self.final3(x0_3), self.final4(x0_4)]
            return [o * mask for o in outs]
        else:
            out = self.finaly(x0_4)
            return out * mask



if __name__ == "__main__":
    # Build model
    model = NestedUNetsmall(num_classes=1, input_channels=1, deep_supervision=False)
    model.eval()

    # Example input: 1 image, 1 channel, 256x256
    x = torch.rand(1, 1, 256, 256)
    x = torch.where(x>0.5, 1.0, 0.0)

    with torch.inference_mode():
        y = model(x)



    # Condition check
    mask_zero = (x == 0)
    bad = (y != 0) & mask_zero   # places where input==0 but output!=0
    good = (y != 0) & (~mask_zero)  # places where input!=0 and output!=0

    print("Input:\n", x[0,0])
    print("Output:\n", y[0,0])
    print("Any violation (output nonzero where input was zero)?", bad.any().item())
    print("Any correctly nonzero outputs where input nonzero?", good.any().item())
