# models/head.py
import torch
import torch.nn as nn
from models.common import Conv


class DFL(nn.Module):
    """
    Distribution Focal Loss module.
    Mengubah distribusi (reg_max channel) per sisi bbox menjadi
    nilai skalar melalui softmax + conv weight [0, 1, ..., reg_max-1].
    Dipakai di loss.py (training) dan decode.py (inference), BUKAN di sini.
    """
    def __init__(self, reg_max=16):
        super().__init__()
        self.reg_max = reg_max
        self.conv = nn.Conv2d(reg_max, 1, kernel_size=1, bias=False)
        self.conv.weight.data[:] = torch.arange(reg_max, dtype=torch.float32).view(1, reg_max, 1, 1)
        self.conv.weight.requires_grad_(False)

    def forward(self, x):
        b, c, a = x.shape
        x = x.view(b, 4, self.reg_max, a).transpose(1, 2)
        x = x.softmax(1)
        x = self.conv(x)
        return x.view(b, 4, a)


class DecoupledHead(nn.Module):
    """
    Decoupled Detection Head (gaya YOLOv8), TANPA decode anchor-free.
    Output digabung per skala: [B, 4*reg_max + num_classes, H, W],
    sama persis format mentah Ultralytics sebelum decode.
    DFL decode dilakukan terpisah di loss.py (training) / decode.py (inference),
    bukan di dalam head ini.
    """
    def __init__(self, ch=(256, 512, 1024), num_classes=80, reg_max=16):
        super().__init__()
        self.nc = num_classes
        self.reg_max = reg_max
        self.no = 4 * reg_max + num_classes

        c_reg = max(16, ch[0] // 4, reg_max * 4)
        c_cls = max(num_classes, ch[0] // 4)

        self.reg_branches = nn.ModuleList()
        self.cls_branches = nn.ModuleList()

        for c in ch:
            self.reg_branches.append(nn.Sequential(
                Conv(c, c_reg, k=3, s=1),
                Conv(c_reg, c_reg, k=3, s=1),
                nn.Conv2d(c_reg, 4 * reg_max, kernel_size=1)
            ))
            self.cls_branches.append(nn.Sequential(
                Conv(c, c_cls, k=3, s=1),
                Conv(c_cls, c_cls, k=3, s=1),
                nn.Conv2d(c_cls, num_classes, kernel_size=1)
            ))

    def forward(self, feats):
        outputs = []
        for i, f in enumerate(feats):
            reg_out = self.reg_branches[i](f)
            cls_out = self.cls_branches[i](f)
            out = torch.cat([reg_out, cls_out], dim=1)
            outputs.append(out)
        return outputs
