# models/backbone.py
import torch
import torch.nn as nn
from models.common import Conv, C2f, SPPF


def make_divisible(x, divisor=8):
    """Bulatkan channel ke kelipatan `divisor` terdekat (sesuai Ultralytics)."""
    return max(divisor, int(x + divisor / 2) // divisor * divisor)


class YOLOv8Backbone(nn.Module):
    """
    Backbone YOLOv8 (skala 'n' style).
    Menghasilkan 3 feature map: P3, P4, P5.
    """
    def __init__(self, ch_in=3, base_ch=64, depth=(1, 2, 2, 1),
                 depth_multiple=None, width_multiple=None, max_channels=1024):
        super().__init__()

        if depth_multiple is not None:
            depth = tuple(max(1, round(n * depth_multiple)) for n in depth)

        w = width_multiple if width_multiple is not None else 1.0

        c1 = make_divisible(min(base_ch * 1 * w, max_channels))
        c2 = make_divisible(min(base_ch * 2 * w, max_channels))
        c3 = make_divisible(min(base_ch * 4 * w, max_channels))
        c4 = make_divisible(min(base_ch * 8 * w, max_channels))
        c5 = make_divisible(min(base_ch * 16 * w, max_channels))

        # Stem
        self.stem1 = Conv(ch_in, c1, k=3, s=2)   # /2
        self.stem2 = Conv(c1, c2, k=3, s=2)      # /4

        # Stage 1 -> P3
        self.c2f_1 = C2f(c2, c2, n=depth[0], shortcut=True)
        self.down1 = Conv(c2, c3, k=3, s=2)      # /8

        # Stage 2 -> P3 output
        self.c2f_2 = C2f(c3, c3, n=depth[1], shortcut=True)
        self.down2 = Conv(c3, c4, k=3, s=2)      # /16

        # Stage 3 -> P4 output
        self.c2f_3 = C2f(c4, c4, n=depth[2], shortcut=True)
        self.down3 = Conv(c4, c5, k=3, s=2)      # /32

        # Stage 4 -> P5 output
        self.c2f_4 = C2f(c5, c5, n=depth[3], shortcut=True)
        self.sppf = SPPF(c5, c5)

        self.out_channels = (c3, c4, c5)  # (P3, P4, P5)

    def forward(self, x):
        x = self.stem1(x)
        x = self.stem2(x)

        x = self.c2f_1(x)
        x = self.down1(x)

        x = self.c2f_2(x)
        p3 = x
        x = self.down2(x)

        x = self.c2f_3(x)
        p4 = x
        x = self.down3(x)

        x = self.c2f_4(x)
        x = self.sppf(x)
        p5 = x

        return p3, p4, p5
