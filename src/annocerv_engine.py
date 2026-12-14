
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from tqdm.auto import tqdm
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from torchvision.models import (
    efficientnet_b0,
    EfficientNet_B0_Weights
)


# ============================================================
# Regression architecture
# ============================================================

class EfficientNetRegression(nn.Module):

    def __init__(self, pretrained=True, dropout=0.3):

        super().__init__()

        weights = (
            EfficientNet_B0_Weights.DEFAULT
            if pretrained else None
        )

        self.backbone = efficientnet_b0(weights=weights)

        in_features = (
            self.backbone.classifier[1].in_features
        )

        self.backbone.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, 1),
            nn.Sigmoid()
        )

    def forward(self, x):

        return self.backbone(x).squeeze(1) * 10.0


# ============================================================
# STEP 150: Training function
# ============================================================

def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
    scaler=None
):

    model.train()

    total_loss = 0.0
    total_absolute_error = 0.0
    total_samples = 0

    use_amp = (
        device.type == "cuda"
        and scaler is not None
    )

    progress = tqdm(
        loader,
        desc="Training",
        leave=False
    )

    for images, scores, group_ids in progress:

        images = images.to(device, non_blocking=True)
        scores = scores.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type,
            enabled=use_amp
        ):

            predictions = model(images)

            loss = criterion(
                predictions,
                scores
            )

        if use_amp:

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            scaler.step(optimizer)
            scaler.update()

        else:

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

        batch_size = images.size(0)

        total_loss += loss.item() * batch_size

        total_absolute_error += (
            predictions.detach().float() - scores
        ).abs().sum().item()

        total_samples += batch_size

        progress.set_postfix(
            loss=f"{total_loss / total_samples:.4f}",
            mae=f"{total_absolute_error / total_samples:.4f}"
        )

    return {
        "loss": total_loss / total_samples,
        "mae": total_absolute_error / total_samples
    }


# ============================================================
# STEP 151: Regression evaluation metrics
# ============================================================

def calculate_metrics(targets, predictions):

    targets = np.asarray(targets)
    predictions = np.asarray(predictions)

    mae = mean_absolute_error(
        targets,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            targets,
            predictions
        )
    )

    r2 = (
        r2_score(targets, predictions)
        if len(targets) > 1 and np.var(targets) > 0
        else float("nan")
    )

    within_one = np.mean(
        np.abs(targets - predictions) <= 1
    ) * 100

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
        "within_one_accuracy": float(within_one)
    }


# ============================================================
# STEP 152: Group-level validation function
# ============================================================

@torch.no_grad()
def evaluate(model, loader, device):

    model.eval()

    records = []

    for images, scores, group_ids in tqdm(
        loader,
        desc="Evaluation",
        leave=False
    ):

        images = images.to(
            device,
            non_blocking=True
        )

        predictions = model(images).float().cpu()

        scores = scores.cpu()

        losses = nn.functional.smooth_l1_loss(
            predictions,
            scores,
            reduction="none",
            beta=1.0
        )

        for prediction, score, group_id, loss in zip(
            predictions.tolist(),
            scores.tolist(),
            group_ids.tolist(),
            losses.tolist()
        ):

            records.append({
                "group_id": group_id,
                "actual_score": score,
                "predicted_score": prediction,
                "loss": loss
            })

    image_df = pd.DataFrame(records)

    # Verify target consistency within each group

    assert (
        image_df.groupby("group_id")
        ["actual_score"].nunique() == 1
    ).all()

    # Aggregate image predictions by group

    group_df = image_df.groupby(
        "group_id",
        as_index=False
    ).agg(
        actual_score=("actual_score", "first"),
        predicted_score=("predicted_score", "mean"),
        image_count=("predicted_score", "size"),
        mean_image_loss=("loss", "mean")
    )

    image_metrics = calculate_metrics(
        image_df["actual_score"],
        image_df["predicted_score"]
    )

    group_metrics = calculate_metrics(
        group_df["actual_score"],
        group_df["predicted_score"]
    )

    group_metrics["loss"] = float(
        group_df["mean_image_loss"].mean()
    )

    return {
        "image_metrics": image_metrics,
        "group_metrics": group_metrics,
        "image_predictions": image_df,
        "group_predictions": group_df
    }
