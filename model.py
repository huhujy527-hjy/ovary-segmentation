import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    def __init__(self, decoder_channels, skip_channels, out_channels, bilinear):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            upsampled_channels = decoder_channels
        else:
            self.up = nn.ConvTranspose2d(decoder_channels, skip_channels, kernel_size=2, stride=2)
            upsampled_channels = skip_channels
        self.conv = DoubleConv(upsampled_channels + skip_channels, out_channels)

    def forward(self, decoder, skip):
        decoder = self.up(decoder)
        height_difference = skip.size(2) - decoder.size(2)
        width_difference = skip.size(3) - decoder.size(3)
        decoder = F.pad(
            decoder,
            [
                width_difference // 2,
                width_difference - width_difference // 2,
                height_difference // 2,
                height_difference - height_difference // 2,
            ],
        )
        return self.conv(torch.cat([skip, decoder], dim=1))


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class UNet2D(nn.Module):
    """Four-level U-Net that returns unnormalized pixel logits."""

    def __init__(self, n_channels=1, n_classes=1, bilinear=True, base_channels=64):
        super().__init__()
        if not isinstance(base_channels, int) or base_channels < 1:
            raise ValueError("base_channels must be a positive integer")

        channels1 = base_channels
        channels2 = 2 * channels1
        channels3 = 2 * channels2
        channels4 = 2 * channels3
        decoder_factor = 2 if bilinear else 1
        bottleneck = 2 * channels4 // decoder_factor
        decoder4 = channels4 // decoder_factor
        decoder3 = channels3 // decoder_factor
        decoder2 = channels2 // decoder_factor

        self.inc = DoubleConv(n_channels, channels1)
        self.down1 = Down(channels1, channels2)
        self.down2 = Down(channels2, channels3)
        self.down3 = Down(channels3, channels4)
        self.down4 = Down(channels4, bottleneck)
        self.up1 = Up(bottleneck, channels4, decoder4, bilinear)
        self.up2 = Up(decoder4, channels3, decoder3, bilinear)
        self.up3 = Up(decoder3, channels2, decoder2, bilinear)
        self.up4 = Up(decoder2, channels1, channels1, bilinear)
        self.outc = OutConv(channels1, n_classes)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)
