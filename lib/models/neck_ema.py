# models/neck_ema.py
import torch
import torch.nn as nn
from models.common import Conv, C2f, Concat, Upsample
from models.ema import EMA

EMA_POSITIONS = ("td1", "td2", "bu1", "bu2")  # td2 = N3, bu1 = N4, bu2 = N5


class YOLOv8NeckEMA(nn.Module):
    """
    PANet-style Neck YOLOv8 + EMA, dengan posisi EMA configurable.
    use_ema: list posisi yang diberi EMA, subset dari EMA_POSITIONS.
             Default None -> semua posisi pakai EMA (perilaku lama, tidak berubah).
             Posisi yang tidak disebut -> pakai nn.Identity() (tanpa attention).
    """
    def __init__(self, ch=(256, 512, 1024), depth=2, ema_factor=8, use_ema=None):
        super().__init__()
        c3, c4, c5 = ch

        if use_ema is None:
            use_ema = list(EMA_POSITIONS)
        invalid = set(use_ema) - set(EMA_POSITIONS)
        if invalid:
            raise ValueError(f"Posisi EMA tidak dikenal: {invalid}. Pilihan: {EMA_POSITIONS}")
        self.use_ema = use_ema

        self.up = Upsample(scale_factor=2)
        self.concat = Concat(dim=1)

        def _ema_or_identity(pos, channels):
            return EMA(channels, factor=ema_factor) if pos in use_ema else nn.Identity()

        # Top-down (FPN)
        self.c2f_td1 = C2f(c5 + c4, c4, n=depth, shortcut=False)
        self.ema_td1 = _ema_or_identity("td1", c4)

        self.c2f_td2 = C2f(c4 + c3, c3, n=depth, shortcut=False)
        self.ema_td2 = _ema_or_identity("td2", c3)   # -> N3

        # Bottom-up (PAN)
        self.down1 = Conv(c3, c3, k=3, s=2)
        self.c2f_bu1 = C2f(c3 + c4, c4, n=depth, shortcut=False)
        self.ema_bu1 = _ema_or_identity("bu1", c4)   # -> N4

        self.down2 = Conv(c4, c4, k=3, s=2)
        self.c2f_bu2 = C2f(c4 + c5, c5, n=depth, shortcut=False)
        self.ema_bu2 = _ema_or_identity("bu2", c5)   # -> N5

    def forward(self, p3, p4, p5):
        x = self.up(p5)
        x = self.concat([x, p4])
        x = self.c2f_td1(x)
        td1 = self.ema_td1(x)

        x = self.up(td1)
        x = self.concat([x, p3])
        x = self.c2f_td2(x)
        n3 = self.ema_td2(x)

        x = self.down1(n3)
        x = self.concat([x, td1])
        x = self.c2f_bu1(x)
        n4 = self.ema_bu1(x)

        x = self.down2(n4)
        x = self.concat([x, p5])
        x = self.c2f_bu2(x)
        n5 = self.ema_bu2(x)

        return n3, n4, n5
