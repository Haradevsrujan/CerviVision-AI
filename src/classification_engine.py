
import torch
import torch.nn as nn
import numpy as np
import pandas as pd

from tqdm.auto import tqdm

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    balanced_accuracy_score
)


# ============================================================
# Classification training function
# ============================================================

def train_classifier(
    model,
    loader,
    optimizer,
    criterion,
    device,
    scaler=None
):

    model.train()

    total_loss = 0.0
    total_correct = 0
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

    for images, labels in progress:

        images = images.to(
            device,
            non_blocking=True
        )

        labels = labels.to(
            device,
            non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type,
            enabled=use_amp
        ):

            logits = model(images)

            loss = criterion(logits, labels)

        if use_amp:

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        else:

            loss.backward()
            optimizer.step()

        predictions = logits.argmax(dim=1)

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size

        total_correct += (
            predictions == labels
        ).sum().item()

        total_samples += batch_size

        progress.set_postfix(
            loss=f"{total_loss / total_samples:.4f}",
            accuracy=f"{100 * total_correct / total_samples:.2f}%"
        )

    return {
        "loss": total_loss / total_samples,
        "accuracy": 100 * total_correct / total_samples
    }


# ============================================================
# Classification metrics
# ============================================================

def classification_metrics(
    targets,
    predictions,
    num_classes=3
):

    labels = list(range(num_classes))

    return {
        "accuracy": float(
            accuracy_score(targets, predictions) * 100
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                targets, predictions
            ) * 100
        ),

        "precision_macro": float(
            precision_score(
                targets,
                predictions,
                labels=labels,
                average="macro",
                zero_division=0
            )
        ),

        "recall_macro": float(
            recall_score(
                targets,
                predictions,
                labels=labels,
                average="macro",
                zero_division=0
            )
        ),

        "f1_macro": float(
            f1_score(
                targets,
                predictions,
                labels=labels,
                average="macro",
                zero_division=0
            )
        ),

        "confusion_matrix": confusion_matrix(
            targets,
            predictions,
            labels=labels
        ).tolist()
    }


# ============================================================
# Patient-level evaluation
# ============================================================

@torch.no_grad()
def evaluate_classifier(
    model,
    loader,
    dataframe,
    device,
    num_classes=3
):

    model.eval()

    all_probs = []
    all_labels = []
    all_losses = []

    for images, labels in tqdm(
        loader,
        desc="Evaluation",
        leave=False
    ):

        images = images.to(device)

        labels = labels.to(device)

        logits = model(images).float()

        probabilities = torch.softmax(
            logits,
            dim=1
        )

        losses = nn.functional.cross_entropy(
            logits,
            labels,
            reduction="none"
        )

        all_probs.append(probabilities.cpu())
        all_labels.append(labels.cpu())
        all_losses.append(losses.cpu())

    probs = torch.cat(all_probs).numpy()
    labels = torch.cat(all_labels).numpy()
    losses = torch.cat(all_losses).numpy()

    predictions = probs.argmax(axis=1)

    image_metrics = classification_metrics(
        labels,
        predictions,
        num_classes
    )

    image_df = dataframe[
        ["patient_id", "label"]
    ].reset_index(drop=True).copy()

    assert len(image_df) == len(labels)

    assert np.array_equal(
        image_df["label"].to_numpy(),
        labels
    )

    assert (
        image_df.groupby("patient_id")
        ["label"].nunique() == 1
    ).all()

    probability_columns = []

    for i in range(num_classes):

        column = f"prob_{i}"

        image_df[column] = probs[:, i]

        probability_columns.append(column)

    image_df["prediction"] = predictions
    image_df["loss"] = losses

    grouped = image_df.groupby("patient_id")

    patient_probs = grouped[
        probability_columns
    ].mean()

    patient_labels = grouped["label"].first()

    patient_predictions = (
        patient_probs.to_numpy().argmax(axis=1)
    )

    patient_metrics = classification_metrics(
        patient_labels.to_numpy(),
        patient_predictions,
        num_classes
    )

    patient_metrics["loss"] = float(
        grouped["loss"].mean().mean()
    )

    patient_df = patient_probs.copy()

    patient_df["actual_label"] = patient_labels

    patient_df["predicted_label"] = (
        patient_predictions
    )

    patient_df["image_count"] = grouped.size()

    return {
        "image_metrics": image_metrics,
        "patient_metrics": patient_metrics,
        "image_predictions": image_df,
        "patient_predictions": patient_df.reset_index()
    }
