#models/neck.py
import torch
import torch.nn as nn
from models.common import Conv, C2f, Concat, Upsample


class YOLOv8Neck(nn.Module):
    """
    PANet-style Neck YOLOv8 (default, tanpa EMA).
    Input: P3, P4, P5 dari backbone.
    Output: N3, N4, N5.
    """
    def __init__(self, ch=(256, 512, 1024), depth=2):
        super().__init__()
        c3, c4, c5 = ch  # channel P3, P4, P5

        self.up = Upsample(scale_factor=2)
        self.concat = Concat(dim=1)

        # Top-down (FPN)
        self.c2f_td1 = C2f(c5 + c4, c4, n=depth, shortcut=False)   # setelah concat P5_up + P4
        self.c2f_td2 = C2f(c4 + c3, c3, n=depth, shortcut=False)   # setelah concat P4_up + P3 -> N3

        # Bottom-up (PAN)
        self.down1 = Conv(c3, c3, k=3, s=2)
        self.c2f_bu1 = C2f(c3 + c4, c4, n=depth, shortcut=False)   # -> N4

        self.down2 = Conv(c4, c4, k=3, s=2)
        self.c2f_bu2 = C2f(c4 + c5, c5, n=depth, shortcut=False)   # -> N5

    def forward(self, p3, p4, p5):
        # Top-down
        x = self.up(p5)
        x = self.concat([x, p4])
        td1 = self.c2f_td1(x)            # channel = c4

        x = self.up(td1)
        x = self.concat([x, p3])
        n3 = self.c2f_td2(x)             # channel = c3, ini N3

        # Bottom-up
        x = self.down1(n3)
        x = self.concat([x, td1])
        n4 = self.c2f_bu1(x)             # channel = c4, ini N4

        x = self.down2(n4)
        x = self.concat([x, p5])
        n5 = self.c2f_bu2(x)             # channel = c5, ini N5

        return n3, n4, n5
