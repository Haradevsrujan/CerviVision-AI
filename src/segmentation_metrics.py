
import torch
import numpy as np


class SegmentationMetrics:

    def __init__(
        self,
        num_classes=7,
        ignore_index=255
    ):

        self.num_classes = num_classes
        self.ignore_index = ignore_index

        self.reset()

    def reset(self):

        self.confusion = torch.zeros(
            (self.num_classes, self.num_classes),
            dtype=torch.int64
        )

    @torch.no_grad()
    def update(self, logits, targets):

        predictions = logits.argmax(dim=1)

        valid = (
            (targets != self.ignore_index)
            & (targets >= 0)
            & (targets < self.num_classes)
        )

        actual = targets[valid].long()
        predicted = predictions[valid].long()

        encoded = (
            actual * self.num_classes + predicted
        )

        matrix = torch.bincount(
            encoded,
            minlength=self.num_classes ** 2
        ).reshape(
            self.num_classes,
            self.num_classes
        )

        self.confusion += matrix.cpu()

    def compute(self):

        cm = self.confusion.numpy().astype(np.float64)

        tp = np.diag(cm)
        fp = cm.sum(axis=0) - tp
        fn = cm.sum(axis=1) - tp

        def safe_divide(a, b):

            return np.divide(
                a,
                b,
                out=np.full_like(a, np.nan),
                where=b > 0
            )

        dice = safe_divide(
            2 * tp,
            2 * tp + fp + fn
        )

        iou = safe_divide(
            tp,
            tp + fp + fn
        )

        precision = safe_divide(
            tp,
            tp + fp
        )

        recall = safe_divide(
            tp,
            tp + fn
        )

        def safe_mean(values):

            values = values[np.isfinite(values)]

            if len(values) == 0:
                return float("nan")

            return float(values.mean())

        pixel_accuracy = (
            float(tp.sum() / cm.sum())
            if cm.sum() > 0
            else float("nan")
        )

        return {
            "pixel_accuracy": pixel_accuracy,
            "mean_dice": safe_mean(dice[1:]),
            "mean_iou": safe_mean(iou[1:]),
            "mean_precision": safe_mean(precision[1:]),
            "mean_recall": safe_mean(recall[1:]),
            "per_class_dice": dice.tolist(),
            "per_class_iou": iou.tolist(),
            "per_class_precision": precision.tolist(),
            "per_class_recall": recall.tolist(),
            "class_support": cm.sum(axis=1).tolist(),
            "confusion_matrix": cm.tolist()
        }
