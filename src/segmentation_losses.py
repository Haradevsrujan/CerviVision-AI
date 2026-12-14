
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):

    def __init__(
        self,
        num_classes=7,
        ignore_index=255,
        include_background=False,
        smooth=1e-6
    ):

        super().__init__()

        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.include_background = include_background
        self.smooth = smooth

    def forward(self, logits, targets):

        probabilities = torch.softmax(
            logits.float(), dim=1
        )

        valid = targets != self.ignore_index

        safe_targets = targets.masked_fill(
            ~valid, 0
        )

        one_hot = F.one_hot(
            safe_targets.long(),
            num_classes=self.num_classes
        ).permute(0, 3, 1, 2).float()

        valid = valid.unsqueeze(1).float()

        probabilities = probabilities * valid
        one_hot = one_hot * valid

        dims = (0, 2, 3)

        intersection = (
            probabilities * one_hot
        ).sum(dim=dims)

        denominator = (
            probabilities.sum(dim=dims)
            + one_hot.sum(dim=dims)
        )

        dice = (
            2 * intersection + self.smooth
        ) / (
            denominator + self.smooth
        )

        present = one_hot.sum(dim=dims) > 0

        if not self.include_background:
            present[0] = False

        if not present.any():
            return logits.float().sum() * 0.0

        return 1.0 - dice[present].mean()


class CombinedSegmentationLoss(nn.Module):

    def __init__(
        self,
        num_classes=7,
        class_weights=None,
        ce_weight=0.5,
        dice_weight=0.5,
        ignore_index=255
    ):

        super().__init__()

        self.ignore_index = ignore_index

        self.ce_weight = ce_weight
        self.dice_weight = dice_weight

        self.cross_entropy = nn.CrossEntropyLoss(
            weight=class_weights,
            ignore_index=ignore_index
        )

        self.dice_loss = DiceLoss(
            num_classes=num_classes,
            ignore_index=ignore_index,
            include_background=False
        )

    def forward(self, logits, targets):

        valid = targets != self.ignore_index

        if not valid.any():
            return logits.float().sum() * 0.0

        weights = self.cross_entropy.weight

        if weights is not None:

            if weights[targets[valid].long()].sum() <= 0:
                return logits.float().sum() * 0.0

        ce = self.cross_entropy(
            logits.float(),
            targets.long()
        )

        dice = self.dice_loss(logits, targets)

        return (
            self.ce_weight * ce
            + self.dice_weight * dice
        )
