
from pathlib import Path
from PIL import ImageOps
from torchvision.models import mobilenet_v3_large

import torchvision.transforms as T
import torch
import torch.nn as nn
import hashlib
import json
import threading

ROOT = Path(__file__).resolve().parents[1]


class ModalityValidator:

    def __init__(self):

        with open(
            ROOT / "models/colposcopy_modality_config.json"
        ) as f:

            self.config = json.load(f)

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.lock = threading.Lock()

        self.classes = self.config["class_names"]

        self.threshold = float(
            self.config["acetic_acceptance_threshold"]
        )

        encoder_path = (
            ROOT / "models" / self.config["encoder"]
        )

        head_path = (
            ROOT / "models" / self.config["head_checkpoint"]
        )

        assert hashlib.sha256(
            encoder_path.read_bytes()
        ).hexdigest() == self.config["encoder_sha256"]

        assert hashlib.sha256(
            head_path.read_bytes()
        ).hexdigest() == self.config["head_sha256"]

        backbone = mobilenet_v3_large(weights=None)

        state = torch.load(
            encoder_path,
            map_location="cpu",
            weights_only=True
        )

        backbone.features.load_state_dict({
            k.removeprefix("features."): v
            for k, v in state.items()
        }, strict=True)

        self.encoder = nn.Sequential(
            backbone.features,
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten()
        ).to(self.device).eval()

        self.head = nn.Sequential(
            nn.Linear(960, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(.25),
            nn.Linear(256, 4)
        )

        self.head.load_state_dict(
            torch.load(
                head_path,
                map_location="cpu",
                weights_only=True
            ),
            strict=True
        )

        self.head = self.head.to(
            self.device
        ).eval()

        size = self.config["image_size"]

        self.transform = T.Compose([
            T.Resize((size, size)),
            T.ToTensor(),
            T.Normalize(
                self.config["normalization_mean"],
                self.config["normalization_std"]
            )
        ])

    def validate(self, image):

        image = ImageOps.exif_transpose(
            image
        ).convert("RGB")

        x = self.transform(
            image
        ).unsqueeze(0).to(self.device)

        with self.lock:

            with torch.inference_mode():

                probs = self.head(
                    self.encoder(x)
                ).softmax(1)[0].cpu().tolist()

        index = max(
            range(len(probs)),
            key=lambda i: probs[i]
        )

        modality = self.classes[index]

        accepted = (
            modality == "acetic"
            and probs[2] >= self.threshold
        )

        return {
            "accepted": accepted,
            "predicted_modality": modality,
            "acetic_score": float(probs[2]),
            "threshold": self.threshold,
            "scores": dict(zip(self.classes, probs)),
            "calibrated": False,
            "external_validation_completed": False
        }
