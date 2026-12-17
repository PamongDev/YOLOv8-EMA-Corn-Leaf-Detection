# models/assigner.py
import torch
import torch.nn as nn
from models.tal_utils import bbox_iou


class TaskAlignedAssigner(nn.Module):
    """
    Task-Aligned Assigner (TAL), sesuai konsep Ultralytics YOLOv8.

    Untuk tiap ground truth, anchor/grid cell positive dipilih berdasarkan
    skor keselarasan (alignment metric):

        t = score_cls^alpha * IoU^beta

    Top-k anchor dengan t tertinggi (yang berada di dalam bbox GT)
    dipilih sebagai positive sample untuk GT tersebut.
    """
    def __init__(self, topk=10, num_classes=80, alpha=1.0, beta=6.0, eps=1e-9):
        super().__init__()
        self.topk = topk
        self.nc = num_classes
        self.alpha = alpha
        self.beta = beta
        self.eps = eps

    @torch.no_grad()
    def forward(self, pred_scores, pred_bboxes, anchor_points, gt_labels, gt_bboxes, mask_gt):
        """
        pred_scores   : [B, A, num_classes]  (setelah sigmoid)
        pred_bboxes   : [B, A, 4]            (xyxy, skala gambar asli)
        anchor_points : [A, 2]               (x, y) skala gambar asli
        gt_labels     : [B, N, 1]
        gt_bboxes     : [B, N, 4]            (xyxy)
        mask_gt       : [B, N, 1]            (1 jika GT valid, 0 jika padding)

        return:
            target_labels : [B, A]      kelas tiap anchor (0 jika negative)
            target_bboxes : [B, A, 4]   bbox target tiap anchor
            target_scores : [B, A, num_classes]  soft label untuk loss cls
            fg_mask       : [B, A]      boolean, True jika anchor positive
        """
        bs = pred_scores.size(0)
        n_max_boxes = gt_bboxes.size(1)
        device = pred_scores.device

        if n_max_boxes == 0:
            return (
                torch.zeros_like(pred_scores[..., 0]).long(),
                torch.zeros_like(pred_bboxes),
                torch.zeros_like(pred_scores),
                torch.zeros_like(pred_scores[..., 0]).bool(),
            )

        mask_in_gts = self._select_candidates_in_gts(anchor_points, gt_bboxes)  # [B, N, A]

        align_metric, overlaps = self._get_box_metrics(
            pred_scores, pred_bboxes, gt_labels, gt_bboxes, mask_in_gts * mask_gt
        )

        mask_topk = self._select_topk_candidates(align_metric, mask_gt)

        mask_pos = mask_topk * mask_in_gts * mask_gt  # [B, N, A]

        target_gt_idx, fg_mask, mask_pos = self._select_highest_overlaps(mask_pos, overlaps, n_max_boxes)

        target_labels, target_bboxes, target_scores = self._get_targets(
            gt_labels, gt_bboxes, target_gt_idx, fg_mask, self.nc
        )

        align_metric = align_metric * mask_pos
        pos_align_metrics = align_metric.amax(dim=-1, keepdim=True)          # [B, N, 1]
        pos_overlaps = (overlaps * mask_pos).amax(dim=-1, keepdim=True)      # [B, N, 1]
        norm_align_metric = (align_metric * pos_overlaps / (pos_align_metrics + self.eps)).amax(1).unsqueeze(-1)
        target_scores = target_scores * norm_align_metric

        return target_labels, target_bboxes, target_scores, fg_mask.bool()

    def _select_candidates_in_gts(self, anchor_points, gt_bboxes, eps=1e-9):
        n_anchors = anchor_points.size(0)
        bs, n_boxes, _ = gt_bboxes.shape
        lt, rb = gt_bboxes.view(-1, 1, 4).chunk(2, 2)
        bbox_deltas = torch.cat(
            (anchor_points.unsqueeze(0) - lt, rb - anchor_points.unsqueeze(0)), dim=2
        ).view(bs, n_boxes, n_anchors, -1)
        return bbox_deltas.amin(3).gt_(eps).float()  # [B, N, A]

    def _get_box_metrics(self, pred_scores, pred_bboxes, gt_labels, gt_bboxes, mask_in_gts):
        bs, n_boxes = gt_bboxes.shape[:2]
        na = pred_bboxes.shape[1]

        ind = torch.zeros([2, bs, n_boxes], dtype=torch.long, device=pred_scores.device)
        ind[0] = torch.arange(end=bs).view(-1, 1).expand(-1, n_boxes)
        ind[1] = gt_labels.squeeze(-1).long()

        bbox_scores = pred_scores[ind[0], :, ind[1]]  # [B, N, A]

        overlaps = torch.zeros([bs, n_boxes, na], device=pred_scores.device)
        for b in range(bs):
            valid = mask_in_gts[b].sum(-1) > 0
            if valid.sum() == 0:
                continue
            gt_idx = valid.nonzero(as_tuple=True)[0]
            ov = bbox_iou(
                gt_bboxes[b, gt_idx].unsqueeze(1),
                pred_bboxes[b].unsqueeze(0),
                xywh=False,
            ).squeeze(-1).clamp(0)
            overlaps[b, gt_idx] = ov

        align_metric = bbox_scores.pow(self.alpha) * overlaps.pow(self.beta)
        return align_metric, overlaps

    def _select_topk_candidates(self, metrics, mask_gt, largest=True):
        topk = min(self.topk, metrics.size(-1))
        topk_metrics, topk_idxs = torch.topk(metrics, topk, dim=-1, largest=largest)
        mask = (topk_metrics.max(-1, keepdim=True)[0] > self.eps).expand_as(topk_idxs)
        topk_idxs = torch.where(mask, topk_idxs, torch.zeros_like(topk_idxs))
        count_tensor = torch.zeros(metrics.shape, dtype=torch.int8, device=metrics.device)
        ones = torch.ones_like(topk_idxs[..., :1], dtype=torch.int8)
        for k in range(topk):
            count_tensor.scatter_add_(-1, topk_idxs[..., k:k + 1], ones)
        count_tensor.masked_fill_(count_tensor > 1, 0)
        return count_tensor.to(metrics.dtype) * mask_gt

    def _select_highest_overlaps(self, mask_pos, overlaps, n_max_boxes):
        fg_mask = mask_pos.sum(-2)  # [B, A]
        if fg_mask.max() > 1:
            mask_multi_gts = (fg_mask.unsqueeze(1) > 1).expand(-1, n_max_boxes, -1)  # [B, N, A]
            max_overlaps_idx = overlaps.argmax(1)  # [B, A]
            is_max_overlaps = torch.zeros(mask_pos.shape, dtype=mask_pos.dtype, device=mask_pos.device)
            is_max_overlaps.scatter_(1, max_overlaps_idx.unsqueeze(1), 1)
            mask_pos = torch.where(mask_multi_gts, is_max_overlaps, mask_pos).float()
            fg_mask = mask_pos.sum(-2)
        target_gt_idx = mask_pos.argmax(-2)  # [B, A]
        return target_gt_idx, fg_mask, mask_pos

    def _get_targets(self, gt_labels, gt_bboxes, target_gt_idx, fg_mask, num_classes):
        bs = gt_labels.size(0)
        batch_ind = torch.arange(end=bs, dtype=torch.int64, device=gt_labels.device).unsqueeze(-1)
        target_gt_idx = target_gt_idx + batch_ind * gt_labels.size(1)

        target_labels = gt_labels.long().flatten()[target_gt_idx]            # [B, A]
        target_bboxes = gt_bboxes.view(-1, 4)[target_gt_idx]                  # [B, A, 4]

        target_labels.clamp_(0)
        target_scores = torch.zeros(
            (target_labels.shape[0], target_labels.shape[1], num_classes),
            dtype=torch.float32, device=target_labels.device
        )
        target_scores.scatter_(2, target_labels.unsqueeze(-1), 1)
        fg_scores_mask = fg_mask.unsqueeze(-1).repeat(1, 1, num_classes)
        target_scores = torch.where(fg_scores_mask > 0, target_scores, torch.zeros_like(target_scores))

        return target_labels, target_bboxes, target_scores
