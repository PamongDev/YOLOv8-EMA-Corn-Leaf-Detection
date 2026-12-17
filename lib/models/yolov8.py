#models/yolov8.py
import torch
import torch.nn as nn
from models.backbone import YOLOv8Backbone
from models.neck import YOLOv8Neck
from models.head import DecoupledHead
from models.scales import get_scale


class YOLOv8(nn.Module):
    """YOLOv8 default: Backbone -> Neck -> Head (tanpa EMA)."""
    def __init__(self, ch_in=3, base_ch=64, neck_depth=2, num_classes=80, reg_max=16, scale=None):
        super().__init__()
        depth_multiple = width_multiple = max_channels = None
        if scale is not None:
            depth_multiple, width_multiple, max_channels = get_scale(scale)
            neck_depth = max(1, round(neck_depth * depth_multiple))

        self.backbone = YOLOv8Backbone(
            ch_in=ch_in, base_ch=base_ch,
            depth_multiple=depth_multiple, width_multiple=width_multiple,
            max_channels=max_channels or 1024,
        )
        self.neck = YOLOv8Neck(ch=self.backbone.out_channels, depth=neck_depth)
        self.head = DecoupledHead(ch=self.backbone.out_channels, num_classes=num_classes, reg_max=reg_max)

    def forward(self, x):
        p3, p4, p5 = self.backbone(x)
        n3, n4, n5 = self.neck(p3, p4, p5)
        outs = self.head((n3, n4, n5))
        return outs


if __name__ == "__main__":
    x = torch.randn(1, 3, 640, 640)
    model = YOLOv8(base_ch=64)
    outs = model(x)
    for i, o in enumerate(outs):
        print(f"Output scale {i}:", o.shape)

    n_params = sum(p.numel() for p in model.parameters())
    print("Total params:", n_params)
