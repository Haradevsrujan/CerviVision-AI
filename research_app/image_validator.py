
from pathlib import Path
from PIL import ImageOps
from torchvision.models import mobilenet_v3_small

import torchvision.transforms as T
import torch
import torch.nn as nn
import hashlib
import json
import threading

ROOT = Path(__file__).resolve().parents[1]


class ColposcopyValidator:

    def __init__(self):

        with open(
            ROOT / "models/colposcopy_validator_config.json"
        ) as f:

            self.config = json.load(f)

        if not self.config["prototype_gate_enabled"]:

            raise RuntimeError(
                "Image validator is not approved for prototype use."
            )

        self.device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )

        self.lock = threading.Lock()

        self.threshold = float(
            self.config["acceptance_threshold"]
        )

        self.model = mobilenet_v3_small(
            weights=None
        )

        self.model.classifier[-1] = nn.Linear(
            self.model.classifier[-1].in_features,
            2
        )

        checkpoint = (
            ROOT / "models"
            / self.config["checkpoint"]
        )

        assert hashlib.sha256(
            checkpoint.read_bytes()
        ).hexdigest() == self.config["checkpoint_sha256"]

        state = torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=True
        )

        self.model.load_state_dict(
            state,
            strict=True
        )

        self.model = self.model.to(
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

                probabilities = self.model(
                    x
                ).softmax(1)

                score = float(
                    probabilities[0, 1].item()
                )

        accepted = (
            score >= self.threshold
        )

        return {
            "accepted": accepted,
            "colposcopy_score": score,
            "threshold": self.threshold,
            "calibrated": False,
            "modality_verified": False,
            "research_only": True
        }
