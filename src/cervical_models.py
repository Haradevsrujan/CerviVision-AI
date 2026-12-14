
import torch
import torch.nn as nn

from torchvision.models import (
    resnet50,
    ResNet50_Weights,
    efficientnet_b0,
    EfficientNet_B0_Weights,
    mobilenet_v3_large,
    MobileNet_V3_Large_Weights
)


SUPPORTED_MODELS = [
    "resnet50",
    "efficientnet_b0",
    "mobilenet_v3_large"
]


class CervicalCNN(nn.Module):

    def __init__(
        self,
        architecture,
        task="regression",
        num_classes=3,
        pretrained=True,
        dropout=0.3
    ):

        super().__init__()

        self.architecture = architecture
        self.task = task

        if task not in ["classification", "regression"]:
            raise ValueError("Unsupported task")

        output_features = (
            1 if task == "regression"
            else num_classes
        )

        # ----------------------------------------------------
        # ResNet-50
        # ----------------------------------------------------

        if architecture == "resnet50":

            weights = (
                ResNet50_Weights.DEFAULT
                if pretrained else None
            )

            self.backbone = resnet50(weights=weights)

            in_features = self.backbone.fc.in_features

            self.backbone.fc = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(in_features, output_features)
            )

        # ----------------------------------------------------
        # EfficientNet-B0
        # ----------------------------------------------------

        elif architecture == "efficientnet_b0":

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
                nn.Linear(in_features, output_features)
            )

        # ----------------------------------------------------
        # MobileNetV3-Large
        # ----------------------------------------------------

        elif architecture == "mobilenet_v3_large":

            weights = (
                MobileNet_V3_Large_Weights.DEFAULT
                if pretrained else None
            )

            self.backbone = mobilenet_v3_large(
                weights=weights
            )

            in_features = (
                self.backbone.classifier[-1].in_features
            )

            # Preserve pretrained intermediate classifier
            # layers and replace the final output layer.

            self.backbone.classifier[-2] = nn.Dropout(
                dropout
            )

            self.backbone.classifier[-1] = nn.Linear(
                in_features,
                output_features
            )

        else:

            raise ValueError(
                f"Unsupported architecture: {architecture}"
            )

    # --------------------------------------------------------
    # Forward propagation
    # --------------------------------------------------------

    def forward(self, x):

        output = self.backbone(x)

        if self.task == "regression":

            return torch.sigmoid(
                output.squeeze(1)
            ) * 10.0

        # Classification returns raw logits.

        return output

    # --------------------------------------------------------
    # Grad-CAM target layer
    # --------------------------------------------------------

    def get_gradcam_layer(self):

        if self.architecture == "resnet50":

            return self.backbone.layer4[-1]

        return self.backbone.features[-1]

    # --------------------------------------------------------
    # Extract convolutional backbone
    # --------------------------------------------------------

    def get_feature_extractor(self):

        if self.architecture == "resnet50":

            return nn.Sequential(
                self.backbone.conv1,
                self.backbone.bn1,
                self.backbone.relu,
                self.backbone.maxpool,
                self.backbone.layer1,
                self.backbone.layer2,
                self.backbone.layer3,
                self.backbone.layer4
            )

        return self.backbone.features
