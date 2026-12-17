# models/decode.py
import torch
import torch.nn as nn
import torchvision

from models.tal_utils import make_anchors, dist2bbox


class Detect(nn.Module):
    """
    Decode output mentah DecoupledHead -> bbox (xyxy, skala gambar asli) + class scores.
    Dipakai HANYA saat inference/predict (model.eval()).
    """
    def __init__(self, num_classes=80, reg_max=16, strides=(8, 16, 32)):
        super().__init__()
        self.nc = num_classes
        self.reg_max = reg_max
        self.strides = strides
        self.proj = torch.arange(reg_max, dtype=torch.float32)

    @torch.no_grad()
    def forward(self, raw_outputs):
        device = raw_outputs[0].device
        proj = self.proj.to(device)

        pred_distri, pred_scores = [], []
        for out in raw_outputs:
            b, c, h, w = out.shape
            out = out.view(b, c, h * w)
            pd, ps = out.split([self.reg_max * 4, self.nc], dim=1)
            pred_distri.append(pd.permute(0, 2, 1))
            pred_scores.append(ps.permute(0, 2, 1))
        pred_distri = torch.cat(pred_distri, dim=1)
        pred_scores = torch.cat(pred_scores, dim=1).sigmoid()

        anchor_points, stride_tensor = make_anchors(raw_outputs, self.strides)

        b, a, _ = pred_distri.shape
        dist = pred_distri.view(b, a, 4, self.reg_max).softmax(-1)
        dist = dist.matmul(proj.type(dist.dtype))

        bboxes = dist2bbox(dist, anchor_points, xywh=False)
        bboxes = bboxes * stride_tensor

        return torch.cat([bboxes, pred_scores], dim=-1)        # [B, A, 4+nc]


@torch.no_grad()
def non_max_suppression(preds, conf_thres=0.25, iou_thres=0.45, max_det=300, max_candidates=30000):
    """
    preds      : [B, A, 4+nc] hasil Detect.forward() (xyxy + class scores per anchor)
    return: list of tensor per gambar, masing-masing [n, 6] -> (x1, y1, x2, y2, conf, cls)
    """
    bs, num_anchors, no = preds.shape
    outputs = [torch.zeros((0, 6), device=preds.device) for _ in range(bs)]

    for i in range(bs):
        x = preds[i]                                  # [A, 4+nc]
        boxes = x[:, :4]
        scores_all = x[:, 4:]

        conf, cls = scores_all.max(1)
        mask = conf > conf_thres
        boxes, conf, cls = boxes[mask], conf[mask], cls[mask]

        if boxes.shape[0] == 0:
            continue

        if boxes.shape[0] > max_candidates:
            top_idx = conf.topk(max_candidates).indices
            boxes, conf, cls = boxes[top_idx], conf[top_idx], cls[top_idx]

        class_offset = cls.unsqueeze(-1) * (boxes.max() + 1)
        boxes_for_nms = boxes + class_offset
        keep = torchvision.ops.nms(boxes_for_nms, conf, iou_thres)
        keep = keep[:max_det]

        det = torch.cat([boxes[keep], conf[keep].unsqueeze(-1), cls[keep].unsqueeze(-1).float()], dim=1)
        outputs[i] = det

    return outputs
