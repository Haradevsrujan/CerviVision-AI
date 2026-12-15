
from pathlib import Path
from PIL import Image, ImageOps

from torchvision.models import mobilenet_v3_large
import torchvision.transforms as T

import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import hashlib
import base64
import json
import sys
import io
import threading
import time

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))


class CerviVisionTransfer(nn.Module):

    def __init__(self, multitask=False):

        super().__init__()

        backbone = mobilenet_v3_large(weights=None)

        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d(1)

        self.shared = nn.Sequential(
            nn.Linear(960, 1280),
            nn.Hardswish(),
            nn.Dropout(.4)
        )

        self.disease_head = nn.Linear(1280, 2)
        self.multitask = multitask

        if multitask:

            self.tz_head = nn.Linear(1280, 3)
            self.swede_head = nn.Linear(1280, 1)

    def forward(self, x):

        x = self.features(x)
        x = self.pool(x).flatten(1)
        x = self.shared(x)

        disease = self.disease_head(x)

        if not self.multitask:
            return disease, None, None

        return (
            disease,
            self.tz_head(x),
            torch.sigmoid(self.swede_head(x)).squeeze(1)
        )


class CerviVisionEngine:

    def __init__(self):

        config_path = (
            ROOT / "models/cervivision_prototype_config.json"
        )

        with open(config_path) as f:
            self.config = json.load(f)

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.size = int(self.config["image_size"])

        self.classes = self.config["class_names"]

        self.lock = threading.Lock()

        checkpoint = Path(self.config["checkpoint"])

        if not checkpoint.exists():
            checkpoint = ROOT / "models" / checkpoint.name

        assert checkpoint.exists()

        assert hashlib.sha256(
            checkpoint.read_bytes()
        ).hexdigest() == self.config["checkpoint_sha256"]

        if self.config["architecture"] == "transfer":

            self.model = CerviVisionTransfer(
                multitask=self.config["multitask"]
            )

            self.target_layer = self.model.features[-1]

        elif self.config["architecture"] == "cervical_cnn":

            from src.cervical_models import CervicalCNN

            self.model = CervicalCNN(
                architecture="mobilenet_v3_large",
                task="classification",
                num_classes=2,
                pretrained=False,
                dropout=.4
            )

            self.target_layer = (
                self.model.backbone.features[-1]
            )

        else:
            raise ValueError("Unsupported architecture")

        state = torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=True
        )

        self.model.load_state_dict(state, strict=True)

        self.model = self.model.to(self.device).eval()

        self.transform = T.Compose([
            T.Resize((self.size, self.size)),
            T.ToTensor(),
            T.Normalize(
                self.config["normalization_mean"],
                self.config["normalization_std"]
            )
        ])

        self.activations = None

        self.hook = self.target_layer.register_forward_hook(
            self.capture
        )

    def capture(self, module, inputs, output):
        self.activations = output

    @staticmethod
    def encode_image(array):

        array = np.clip(array * 255, 0, 255).astype(
            np.uint8
        )

        image = Image.fromarray(array)

        buffer = io.BytesIO()
        image.save(buffer, format="PNG")

        return (
            "data:image/png;base64,"
            + base64.b64encode(
                buffer.getvalue()
            ).decode("ascii")
        )

    def predict(self, image):

        with self.lock:

            start = time.perf_counter()

            image = ImageOps.exif_transpose(image).convert("RGB")

            original = np.asarray(
                image.resize((self.size, self.size))
            ).astype(np.float32) / 255

            x = self.transform(image).unsqueeze(0)

            x = x.to(self.device)

            try:

                with torch.enable_grad():

                    x = x.detach().requires_grad_(True)

                    outputs = self.model(x)

                    logits = (
                        outputs[0]
                        if isinstance(outputs, tuple)
                        else outputs
                    )

                    probs = logits.float().softmax(1)

                    probabilities = (
                        probs.detach().cpu().numpy()[0]
                    )

                    threshold = float(
                        self.config["threshold"]
                    )

                    prediction = int(
                        probabilities[1] > threshold
                    )

                    # Explain CIN2+ output consistently
                    target = logits[0, 1]

                    gradients = torch.autograd.grad(
                        target,
                        self.activations
                    )[0]

                    weights = gradients.mean(
                        dim=(2, 3),
                        keepdim=True
                    )

                    cam = F.relu(
                        (weights * self.activations).sum(
                            dim=1,
                            keepdim=True
                        )
                    )

                    cam = F.interpolate(
                        cam,
                        size=(self.size, self.size),
                        mode="bilinear",
                        align_corners=False
                    )

                    cam = cam[0, 0].detach().cpu().numpy()

                    cam = (
                        (cam - cam.min())
                        / (cam.max() - cam.min() + 1e-8)
                    )

                heatmap = plt.get_cmap("jet")(cam)[..., :3]

                # Avoid coloring areas with zero activation
                alpha = .45 * cam[..., None]

                overlay = (
                    original * (1 - alpha)
                    + heatmap * alpha
                )

                report = {
                    "model": self.config["selected_experiment"],
                    "prediction": self.classes[prediction],
                    "prediction_index": prediction,
                    "below_cin2_score": float(probabilities[0]),
                    "cin2_plus_score": float(probabilities[1]),
                    "threshold": threshold,
                    "calibrated": False,
                    "research_only": True,
                    "clinical_validation_completed": False,
                    "segmentation_enabled": False,
                    "gradcam_target": "CIN2+",
                    "gradcam_nonzero": bool(np.any(cam > 0)),
                    "input_type": "Acetic acid colposcopy image",
                    "device": str(self.device),
                    "inference_ms": round(
                        (time.perf_counter() - start) * 1000,
                        2
                    ),
                    "warning": (
                        "Experimental model output. "
                        "Not a diagnosis or calibrated disease risk. "
                        "Independent clinical validation is pending."
                    )
                }

                return {
                    "success": True,
                    "report": report,
                    "visualizations": {
                        "original": self.encode_image(original),
                        "gradcam": self.encode_image(heatmap),
                        "overlay": self.encode_image(overlay)
                    }
                }

            finally:

                self.activations = None

    def information(self):

        return {
            "model": self.config["selected_experiment"],
            "backbone": self.config["backbone"],
            "image_size": self.size,
            "device": str(self.device),
            "parameters": sum(
                p.numel() for p in self.model.parameters()
            ),
            "validation_accuracy":
                self.config["validation_accuracy"],
            "validation_macro_f1":
                self.config["validation_macro_f1"],
            "validation_auroc":
                self.config["validation_auroc"],
            "evaluation_type": "Development validation",
            "independent_validation_completed": False,
            "research_only": True
        }
