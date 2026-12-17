# models/tal_utils.py
import torch


def make_anchors(feats, strides, grid_cell_offset=0.5):
    """
    Generate anchor points (grid cell centers) dan stride tensor
    untuk semua skala feature map, sesuai cara Ultralytics.

    feats   : list tensor [B, C, H, W] per skala
    strides : list/tuple stride per skala, misal (8, 16, 32)

    return:
        anchor_points : [total_anchors, 2]  (x, y) di skala feature map
        stride_tensor : [total_anchors, 1]
    """
    anchor_points, stride_tensor = [], []
    dtype, device = feats[0].dtype, feats[0].device
    for feat, stride in zip(feats, strides):
        _, _, h, w = feat.shape
        sx = torch.arange(end=w, device=device, dtype=dtype) + grid_cell_offset
        sy = torch.arange(end=h, device=device, dtype=dtype) + grid_cell_offset
        sy, sx = torch.meshgrid(sy, sx, indexing="ij")
        anchor_points.append(torch.stack((sx, sy), -1).view(-1, 2))
        stride_tensor.append(torch.full((h * w, 1), stride, dtype=dtype, device=device))
    return torch.cat(anchor_points), torch.cat(stride_tensor)


def dist2bbox(distance, anchor_points, xywh=False):
    """
    Ubah distribusi ltrb (left, top, right, bottom) hasil DFL
    menjadi bbox (xyxy atau xywh), relatif terhadap anchor point.

    distance      : [..., 4] (l, t, r, b)
    anchor_points : [..., 2] (x, y)
    """
    lt, rb = distance.chunk(2, -1)
    x1y1 = anchor_points - lt
    x2y2 = anchor_points + rb
    if xywh:
        c_xy = (x1y1 + x2y2) / 2
        wh = x2y2 - x1y1
        return torch.cat((c_xy, wh), -1)
    return torch.cat((x1y1, x2y2), -1)


def bbox_iou(box1, box2, xywh=True, eps=1e-7):
    """
    Hitung IoU antara dua set bbox.
    box1: [N, 4], box2: [M, 4] -> jika dipanggil elementwise, broadcast otomatis.
    Format default xywh; jika xyxy set xywh=False.
    """
    if xywh:
        (x1, y1, w1, h1), (x2, y2, w2, h2) = box1.chunk(4, -1), box2.chunk(4, -1)
        w1_, h1_, w2_, h2_ = w1 / 2, h1 / 2, w2 / 2, h2 / 2
        b1_x1, b1_x2, b1_y1, b1_y2 = x1 - w1_, x1 + w1_, y1 - h1_, y1 + h1_
        b2_x1, b2_x2, b2_y1, b2_y2 = x2 - w2_, x2 + w2_, y2 - h2_, y2 + h2_
    else:
        b1_x1, b1_y1, b1_x2, b1_y2 = box1.chunk(4, -1)
        b2_x1, b2_y1, b2_x2, b2_y2 = box2.chunk(4, -1)

    inter_w = (torch.min(b1_x2, b2_x2) - torch.max(b1_x1, b2_x1)).clamp(0)
    inter_h = (torch.min(b1_y2, b2_y2) - torch.max(b1_y1, b2_y1)).clamp(0)
    inter = inter_w * inter_h

    area1 = (b1_x2 - b1_x1) * (b1_y2 - b1_y1)
    area2 = (b2_x2 - b2_x1) * (b2_y2 - b2_y1)
    union = area1 + area2 - inter + eps

    return inter / union


def bbox2dist(anchor_points, bbox, reg_max):
    """
    Kebalikan dist2bbox: ubah bbox (xyxy) jadi target distribusi (l, t, r, b)
    relatif terhadap anchor point, untuk dipakai sebagai target DFL.
    """
    x1y1, x2y2 = bbox.chunk(2, -1)
    lt = anchor_points - x1y1
    rb = x2y2 - anchor_points
    return torch.cat((lt, rb), -1).clamp_(0, reg_max - 1 - 0.01)


def ciou_loss(box1, box2, eps=1e-7):
    """
    CIoU Loss. box1, box2: [..., 4] format xyxy.
    return: [...,] nilai loss (1 - CIoU) per pasangan box, bukan IoU-nya.
    """
    b1_x1, b1_y1, b1_x2, b1_y2 = box1.unbind(-1)
    b2_x1, b2_y1, b2_x2, b2_y2 = box2.unbind(-1)

    inter_w = (torch.min(b1_x2, b2_x2) - torch.max(b1_x1, b2_x1)).clamp(0)
    inter_h = (torch.min(b1_y2, b2_y2) - torch.max(b1_y1, b2_y1)).clamp(0)
    inter = inter_w * inter_h

    w1, h1 = (b1_x2 - b1_x1).clamp(0), (b1_y2 - b1_y1).clamp(0)
    w2, h2 = (b2_x2 - b2_x1).clamp(0), (b2_y2 - b2_y1).clamp(0)
    union = w1 * h1 + w2 * h2 - inter + eps
    iou = inter / union

    cw = torch.max(b1_x2, b2_x2) - torch.min(b1_x1, b2_x1)
    ch = torch.max(b1_y2, b2_y2) - torch.min(b1_y1, b2_y1)
    c2 = cw ** 2 + ch ** 2 + eps

    b1_cx, b1_cy = (b1_x1 + b1_x2) / 2, (b1_y1 + b1_y2) / 2
    b2_cx, b2_cy = (b2_x1 + b2_x2) / 2, (b2_y1 + b2_y2) / 2
    rho2 = (b1_cx - b2_cx) ** 2 + (b1_cy - b2_cy) ** 2

    v = (4 / (torch.pi ** 2)) * (torch.atan(w2 / (h2 + eps)) - torch.atan(w1 / (h1 + eps))) ** 2
    with torch.no_grad():
        alpha = v / (v - iou + (1 + eps))

    ciou = iou - (rho2 / c2 + v * alpha)
    return 1 - ciou
