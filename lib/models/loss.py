#models/loss.py
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.tal_utils import make_anchors, dist2bbox, bbox2dist, ciou_loss
from models.assigner import TaskAlignedAssigner


class BboxLoss(nn.Module):
    """CIoU Loss + DFL Loss untuk anchor positive."""
    def __init__(self, reg_max=16):
        super().__init__()
        self.reg_max = reg_max

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores, target_scores_sum, fg_mask):
        weight = target_scores.sum(-1)[fg_mask].unsqueeze(-1)

        # --- CIoU Loss ---
        iou_loss_val = ciou_loss(pred_bboxes[fg_mask], target_bboxes[fg_mask])
        loss_ciou = (iou_loss_val.unsqueeze(-1) * weight).sum() / target_scores_sum

        # --- DFL Loss ---
        if self.reg_max > 1:
            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.reg_max)
            loss_dfl = self._df_loss(
                pred_dist[fg_mask].view(-1, self.reg_max), target_ltrb[fg_mask]
            ) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            loss_dfl = torch.tensor(0.0, device=pred_dist.device)

        return loss_ciou, loss_dfl

    @staticmethod
    def _df_loss(pred_dist, target):
        tl = target.long()
        tr = tl + 1
        wl = tr - target
        wr = 1 - wl

        loss_l = F.cross_entropy(pred_dist, tl.view(-1), reduction="none").view(tl.shape)
        loss_r = F.cross_entropy(pred_dist, tr.view(-1), reduction="none").view(tl.shape)
        return (loss_l * wl + loss_r * wr).mean(-1, keepdim=True)


class YOLOv8Loss(nn.Module):
    """
    Loss gabungan: Classification (BCE/Focal) + BBox (CIoU) + DFL.
    """
    def __init__(self, num_classes=80, reg_max=16, strides=(8, 16, 32),
                 box_gain=5.0, cls_gain=1, dfl_gain=1.5,
                 tal_topk=10, tal_alpha=1.0, tal_beta=3.0,
                 use_focal_loss=True, focal_gamma=2.0): # <-- TAMBAHKAN PARAMETER INI
        super().__init__()
        self.nc = num_classes
        self.reg_max = reg_max
        self.no = num_classes + reg_max * 4
        self.strides = strides

        self.box_gain = box_gain
        self.cls_gain = cls_gain
        self.dfl_gain = dfl_gain
        
        # Simpan konfigurasi Focal Loss
        self.use_focal_loss = use_focal_loss
        self.focal_gamma = focal_gamma

        self.bce = nn.BCEWithLogitsLoss(reduction="none")
        self.bbox_loss = BboxLoss(reg_max)
        self.assigner = TaskAlignedAssigner(
            topk=tal_topk, num_classes=num_classes, alpha=tal_alpha, beta=tal_beta
        )
        self.proj = torch.arange(reg_max, dtype=torch.float32)

    def _decode_bboxes(self, pred_dist, anchor_points):
        b, a, _ = pred_dist.shape
        pred_dist = pred_dist.view(b, a, 4, self.reg_max).softmax(-1)
        pred_dist = pred_dist.matmul(self.proj.to(pred_dist.device).type(pred_dist.dtype))
        return dist2bbox(pred_dist, anchor_points, xywh=False)

    def forward(self, raw_outputs, targets):
        """
        raw_outputs : list tensor [B, no, H, W] per skala, langsung dari DecoupledHead
        targets     : dict berisi:
            "labels" : [B, N, 1]
            "bboxes" : [B, N, 4]  (xyxy, skala gambar asli/input, misal 640x640)
            "mask"   : [B, N, 1]  (1 = GT valid, 0 = padding)
        """
        device = raw_outputs[0].device
        batch_size = raw_outputs[0].shape[0]

        pred_distri, pred_scores = [], []
        for out in raw_outputs:
            b, c, h, w = out.shape
            out = out.view(b, c, h * w)
            pd, ps = out.split([self.reg_max * 4, self.nc], dim=1)
            pred_distri.append(pd.permute(0, 2, 1))
            pred_scores.append(ps.permute(0, 2, 1))
        pred_distri = torch.cat(pred_distri, dim=1)
        pred_scores = torch.cat(pred_scores, dim=1)

        anchor_points, stride_tensor = make_anchors(raw_outputs, self.strides)
        pred_bboxes = self._decode_bboxes(pred_distri, anchor_points)          # skala feature map
        pred_bboxes_scaled = pred_bboxes * stride_tensor                       # skala gambar asli

        gt_labels = targets["labels"].to(device)
        gt_bboxes = targets["bboxes"].to(device)
        mask_gt = targets["mask"].to(device)

        target_labels, target_bboxes, target_scores, fg_mask = self.assigner(
            pred_scores.detach().sigmoid(),
            pred_bboxes_scaled.detach(),
            anchor_points * stride_tensor,
            gt_labels, gt_bboxes, mask_gt
        )

        target_scores_sum = target_scores.sum().clamp(min=1.0)
        bce_loss = self.bce(pred_scores, target_scores)
        if self.use_focal_loss:
            # Hitung probabilitas sigmoid dari prediksi mentah
            pred_sigmoid = pred_scores.sigmoid()
            
            # Hitung dynamic focal weight: |pred - target|^gamma
            focal_weight = torch.abs(pred_sigmoid - target_scores).pow(self.focal_gamma)
            
            # Kalikan BCE standar dengan bobot focal
            loss_cls = (bce_loss * focal_weight).sum() / target_scores_sum
        else:
            # Fallback ke BCE biasa jika use_focal_loss = False
            loss_cls = bce_loss.sum() / target_scores_sum

        if fg_mask.sum() > 0:
            target_bboxes_fm = target_bboxes / stride_tensor
            loss_ciou, loss_dfl = self.bbox_loss(
                pred_distri, pred_bboxes, anchor_points,
                target_bboxes_fm, target_scores, target_scores_sum, fg_mask
            )
        else:
            loss_ciou = torch.tensor(0.0, device=device)
            loss_dfl = torch.tensor(0.0, device=device)

        loss_box = loss_ciou * self.box_gain
        loss_cls = loss_cls * self.cls_gain
        loss_dfl = loss_dfl * self.dfl_gain

        total_loss = loss_box + loss_cls + loss_dfl

        loss_items = {
            "box": loss_box.detach(),
            "cls": loss_cls.detach(),
            "dfl": loss_dfl.detach(),
            "total": total_loss.detach(),
        }
        return total_loss, loss_items
