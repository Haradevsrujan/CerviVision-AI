
import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels,
                kernel_size=3, padding=1, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels, out_channels,
                kernel_size=3, padding=1, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class DownBlock(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.block(x)


class UpBlock(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.up = nn.ConvTranspose2d(
            in_channels, out_channels,
            kernel_size=2, stride=2
        )

        self.conv = DoubleConv(
            out_channels * 2,
            out_channels
        )

    def forward(self, x, skip):

        x = self.up(x)

        if x.shape[-2:] != skip.shape[-2:]:

            x = F.interpolate(
                x,
                size=skip.shape[-2:],
                mode="bilinear",
                align_corners=False
            )

        x = torch.cat([skip, x], dim=1)

        return self.conv(x)


class CervicalUNet(nn.Module):

    def __init__(
        self,
        in_channels=3,
        num_classes=7,
        base_channels=64
    ):

        super().__init__()

        b = base_channels

        self.encoder1 = DoubleConv(in_channels, b)

        self.encoder2 = DownBlock(b, b * 2)

        self.encoder3 = DownBlock(b * 2, b * 4)

        self.encoder4 = DownBlock(b * 4, b * 8)

        self.bottleneck = DownBlock(b * 8, b * 16)

        self.decoder4 = UpBlock(b * 16, b * 8)

        self.decoder3 = UpBlock(b * 8, b * 4)

        self.decoder2 = UpBlock(b * 4, b * 2)

        self.decoder1 = UpBlock(b * 2, b)

        self.output = nn.Conv2d(
            b, num_classes, kernel_size=1
        )

    def forward(self, x):

        e1 = self.encoder1(x)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        e4 = self.encoder4(e3)

        bottleneck = self.bottleneck(e4)

        d4 = self.decoder4(bottleneck, e4)
        d3 = self.decoder3(d4, e3)
        d2 = self.decoder2(d3, e2)
        d1 = self.decoder1(d2, e1)

        return self.output(d1)
