"""Custom IoU loss
"""

import torch
import torch.nn as nn


class IoULoss(nn.Module):
    """IoU loss for bounding box regression.

    Loss = 1 - IoU, which always stays in the range [0, 1].
    When the boxes perfectly overlap, IoU=1 so loss=0 (perfect).
    When the boxes have zero overlap, IoU=0 so loss=1 (worst case).

    Boxes are expected in (x_center, y_center, width, height) format,
    all in pixel coordinates (not normalized).
    """

    def __init__(self, eps: float = 1e-6, reduction: str = "mean"):
        """
        Initialize the IoULoss module.
        Args:
            eps: Small value to avoid division by zero.
            reduction: Specifies the reduction to apply to the output: 'mean' | 'sum' | 'none'.
        """
        super(IoULoss, self).__init__()

        self.eps = eps

        # check that reduction is one of the allowed values
        allowed_reductions = {"none", "mean", "sum"}
        if reduction not in allowed_reductions:
            raise ValueError(
                "reduction must be one of " + str(allowed_reductions) + ", got: " + str(reduction)
            )

        self.reduction = reduction

    def forward(self, pred_boxes: torch.Tensor, target_boxes: torch.Tensor) -> torch.Tensor:
        """Compute IoU loss between predicted and target bounding boxes.
        Args:
            pred_boxes: [B, 4] predicted boxes in (x_center, y_center, width, height) format.
            target_boxes: [B, 4] target boxes in (x_center, y_center, width, height) format.
        Returns:
            IoU loss scalar (or per-sample tensor if reduction='none').
        """
        # ---- Step 1: convert (cx, cy, w, h) -> corner format (x1, y1, x2, y2) ----

        # predicted box corners
        pred_x1 = pred_boxes[:, 0] - pred_boxes[:, 2] / 2.0
        pred_y1 = pred_boxes[:, 1] - pred_boxes[:, 3] / 2.0
        pred_x2 = pred_boxes[:, 0] + pred_boxes[:, 2] / 2.0
        pred_y2 = pred_boxes[:, 1] + pred_boxes[:, 3] / 2.0

        # target box corners
        tgt_x1 = target_boxes[:, 0] - target_boxes[:, 2] / 2.0
        tgt_y1 = target_boxes[:, 1] - target_boxes[:, 3] / 2.0
        tgt_x2 = target_boxes[:, 0] + target_boxes[:, 2] / 2.0
        tgt_y2 = target_boxes[:, 1] + target_boxes[:, 3] / 2.0

        # ---- Step 2: find the intersection rectangle ----

        # intersection top-left is the max of both boxes' top-lefts
        inter_x1 = torch.max(pred_x1, tgt_x1)
        inter_y1 = torch.max(pred_y1, tgt_y1)

        # intersection bottom-right is the min of both boxes' bottom-rights
        inter_x2 = torch.min(pred_x2, tgt_x2)
        inter_y2 = torch.min(pred_y2, tgt_y2)

        # intersection width and height (clamp to 0 if boxes don't overlap)
        inter_width  = torch.clamp(inter_x2 - inter_x1, min=0.0)
        inter_height = torch.clamp(inter_y2 - inter_y1, min=0.0)
        inter_area = inter_width * inter_height

        # ---- Step 3: compute union area ----

        # use abs() on w and h to handle the case where the model outputs
        # negative values during early training (prevents NaN in loss)
        pred_area = torch.abs(pred_boxes[:, 2]) * torch.abs(pred_boxes[:, 3])
        tgt_area  = torch.abs(target_boxes[:, 2]) * torch.abs(target_boxes[:, 3])

        union_area = pred_area + tgt_area - inter_area

        # ---- Step 4: compute IoU and then the loss ----

        # add eps to avoid division by zero (numerical stability)
        iou = inter_area / (union_area + self.eps)

        # loss = 1 - IoU, so range is [0, 1]
        loss = 1.0 - iou

        # ---- Step 5: apply reduction ----

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:  # "none" - return per-sample losses
            return loss
