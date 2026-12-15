
from pathlib import Path
import json

from .image_validator import ColposcopyValidator
from .modality_validator import ModalityValidator
from .quality_validator import assess_quality

ROOT = Path(__file__).resolve().parents[1]


class CombinedValidator:

    def __init__(self):

        with open(
            ROOT / "models/combined_validation_config.json"
        ) as f:

            self.config = json.load(f)

        self.colposcopy = ColposcopyValidator()
        self.modality = ModalityValidator()

    def validate(self, image):

        quality = assess_quality(image)

        if (
            self.config["quality_gate_enabled"]
            and not quality["accepted"]
        ):

            return {
                "accepted": False,
                "stage": "image_quality",
                "message": "; ".join(quality["reasons"]),
                "quality": quality
            }

        colposcopy = self.colposcopy.validate(image)

        if not colposcopy["accepted"]:

            return {
                "accepted": False,
                "stage": "colposcopy_validation",
                "message": (
                    "Image rejected. Upload an appropriate "
                    "acetic acid colposcopy image."
                ),
                "quality": quality,
                "colposcopy": colposcopy
            }

        modality = self.modality.validate(image)

        if (
            self.config["modality_gate_enabled"]
            and not modality["accepted"]
        ):

            return {
                "accepted": False,
                "stage": "modality_validation",
                "message": (
                    "The image does not meet the acetic acid "
                    "modality acceptance threshold."
                ),
                "quality": quality,
                "colposcopy": colposcopy,
                "modality": modality
            }

        warnings = []

        if not quality["accepted"]:

            warnings.extend(quality["reasons"])

        if not modality["accepted"]:

            warnings.append(
                "Acetic acid modality could not be confirmed."
            )

        if not self.config["modality_gate_enabled"]:

            warnings.append(
                "Modality gate is diagnostic only."
            )

        return {
            "accepted": True,
            "stage": "prototype_validation_passed",
            "quality": quality,
            "colposcopy": colposcopy,
            "modality": modality,
            "warnings": warnings,
            "research_only": True
        }
