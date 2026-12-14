
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.models import resnet34, ResNet34_Weights


class DecoderBlock(nn.Module):

    def __init__(self, in_channels, skip_channels, out_channels):

        super().__init__()

        self.conv = nn.Sequential(

            nn.Conv2d(
                in_channels + skip_channels,
                out_channels,
                3, padding=1, bias=False
            ),

            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                3, padding=1, bias=False
            ),

            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x, skip):

        x = F.interpolate(
            x,
            size=skip.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        return self.conv(
            torch.cat([x, skip], dim=1)
        )


class ImprovedCervicalUNet(nn.Module):

    def __init__(self, num_classes=7, pretrained=True):

        super().__init__()

        weights = (
            ResNet34_Weights.DEFAULT
            if pretrained else None
        )

        encoder = resnet34(weights=weights)

        self.stem = nn.Sequential(
            encoder.conv1,
            encoder.bn1,
            encoder.relu
        )

        self.pool = encoder.maxpool

        self.encoder1 = encoder.layer1
        self.encoder2 = encoder.layer2
        self.encoder3 = encoder.layer3
        self.encoder4 = encoder.layer4

        self.decoder4 = DecoderBlock(512, 256, 256)
        self.decoder3 = DecoderBlock(256, 128, 128)
        self.decoder2 = DecoderBlock(128, 64, 64)
        self.decoder1 = DecoderBlock(64, 64, 32)

        self.output = nn.Conv2d(
            32, num_classes, kernel_size=1
        )

    def forward(self, x):

        original_size = x.shape[-2:]

        s0 = self.stem(x)
        s1 = self.encoder1(self.pool(s0))
        s2 = self.encoder2(s1)
        s3 = self.encoder3(s2)
        s4 = self.encoder4(s3)

        x = self.decoder4(s4, s3)
        x = self.decoder3(x, s2)
        x = self.decoder2(x, s1)
        x = self.decoder1(x, s0)

        x = self.output(x)

        return F.interpolate(
            x,
            size=original_size,
            mode="bilinear",
            align_corners=False
        )
