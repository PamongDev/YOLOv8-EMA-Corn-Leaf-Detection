# models/predictor.py
import torch.nn as nn
from models.decode import Detect


class YOLOv8Predictor(nn.Module):
    """
    Bungkus model YOLOv8/YOLOv8EMA + Detect.
    - model.training True  -> forward return raw_outputs (dipakai loss.py saat training)
    - model.training False -> forward return hasil decode [B, A, 4+nc] (dipakai saat inference)
    """
    def __init__(self, model, num_classes=80, reg_max=16, strides=(8, 16, 32)):
        super().__init__()
        self.model = model
        self.detect = Detect(num_classes, reg_max, strides)

    def forward(self, x):
        raw = self.model(x)
        return raw if self.training else self.detect(raw)
