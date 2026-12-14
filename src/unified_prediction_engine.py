
from pathlib import Path
import json
import time

import torch
import numpy as np

from PIL import Image
from torchvision import transforms

from cervical_models import CervicalCNN
from cervical_unet import CervicalUNet
from gradcam_engine import GradCAM


class CervicalPredictionEngine:

    # ========================================================
    # STEP 242: CONFIGURATION
    # ========================================================

    def __init__(self, root, device=None):

        self.root = Path(root)
        self.model_dir = self.root / "models"

        self.prep_dir = (
            self.root
            / "datasets/annocerv_segmentation_prepared"
        )

        self.device = torch.device(
            device or (
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        )

        print("Prediction device:", self.device, flush=True)

        with open(
            self.model_dir / "intelkamat_ensemble_config.json"
        ) as f:

            self.ensemble_config = json.load(f)

        with open(
            self.prep_dir / "segmentation_config.json"
        ) as f:

            self.seg_config = json.load(f)

        self.architectures = self.ensemble_config["architectures"]

        self.weights = np.asarray(
            self.ensemble_config["weights"],
            dtype=np.float64
        )

        assert len(self.weights) == len(self.architectures)
        assert np.all(self.weights >= 0)
        assert np.isclose(self.weights.sum(), 1.0)

        self.class_names = self.ensemble_config["class_names"]

        self.feature_names = self.seg_config["class_names"]

        self.num_features = self.seg_config["num_classes"]

        self.cnn_size = self.ensemble_config.get(
            "image_size", 224
        )

        self.seg_size = self.seg_config["image_size"]

        self.models = {}

        # ====================================================
        # STEP 243: CNN PREPROCESSING
        # ====================================================

        self.cnn_transform = transforms.Compose([

            transforms.Resize(
                (self.cnn_size, self.cnn_size)
            ),

            transforms.ToTensor(),

            transforms.Normalize(
                mean=self.ensemble_config.get(
                    "normalization_mean",
                    [0.485, 0.456, 0.406]
                ),

                std=self.ensemble_config.get(
                    "normalization_std",
                    [0.229, 0.224, 0.225]
                )
            )
        ])

        self.seg_transform = transforms.Compose([

            transforms.ToTensor(),

            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        # ====================================================
        # STEP 244: LOAD ALL CNN MODELS
        # ====================================================

        for architecture, filename in zip(
            self.architectures,
            self.ensemble_config["checkpoints"]
        ):

            print("Loading:", architecture, flush=True)

            model = CervicalCNN(
                architecture=architecture,
                task="classification",
                num_classes=len(self.class_names),
                pretrained=False,
                dropout=0.3
            )

            state = torch.load(
                self.model_dir / filename,
                map_location="cpu",
                weights_only=True
            )

            if "model_state_dict" in state:
                state = state["model_state_dict"]

            # Handle the original EfficientNet checkpoint

            if architecture == "efficientnet_b0" and not any(
                key.startswith("backbone.")
                for key in state
            ):

                model.backbone.load_state_dict(
                    state,
                    strict=True
                )

            else:

                model.load_state_dict(
                    state,
                    strict=True
                )

            model.to(self.device)
            model.eval()

            self.models[architecture] = model

            del state

            print(architecture, "READY", flush=True)

        # ====================================================
        # STEP 245: LOAD TRAINED U-NET
        # ====================================================

        print("Loading U-Net...", flush=True)

        self.unet = CervicalUNet(
            in_channels=3,
            num_classes=self.num_features,
            base_channels=64
        )

        state = torch.load(
            self.model_dir / "annocerv_unet_best.pth",
            map_location="cpu",
            weights_only=True
        )

        if "model_state_dict" in state:
            state = state["model_state_dict"]

        self.unet.load_state_dict(state, strict=True)

        self.unet.to(self.device)
        self.unet.eval()

        del state

        print("U-Net READY", flush=True)
        print("ALL FOUR MODELS LOADED", flush=True)

    # ========================================================
    # STEP 246: IMAGE PREPARATION
    # ========================================================

    def prepare_image(self, image):

        if isinstance(image, (str, Path)):

            with Image.open(image) as f:
                image = f.convert("RGB")

        elif isinstance(image, Image.Image):

            image = image.convert("RGB")

        else:

            raise TypeError("Provide an image path or PIL image")

        return image

    def prepare_segmentation_image(self, image):

        width, height = image.size

        scale = min(
            self.seg_size / width,
            self.seg_size / height
        )

        new_width = max(
            1, round(width * scale)
        )

        new_height = max(
            1, round(height * scale)
        )

        resized = image.resize(
            (new_width, new_height),
            Image.Resampling.BILINEAR
        )

        canvas = Image.new(
            "RGB",
            (self.seg_size, self.seg_size),
            (0, 0, 0)
        )

        left = (self.seg_size - new_width) // 2
        top = (self.seg_size - new_height) // 2

        canvas.paste(resized, (left, top))

        valid = np.zeros(
            (self.seg_size, self.seg_size),
            dtype=bool
        )

        valid[
            top:top + new_height,
            left:left + new_width
        ] = True

        return canvas, valid

    # ========================================================
    # STEP 247: INDIVIDUAL CNN AND ENSEMBLE PREDICTION
    # ========================================================

    def classify(self, image):

        tensor = self.cnn_transform(image)

        tensor = tensor.unsqueeze(0).to(self.device)

        probabilities = []
        individual_results = {}

        with torch.inference_mode():

            for architecture in self.architectures:

                model = self.models[architecture]

                logits = model(tensor)

                assert torch.isfinite(logits).all()

                probs = torch.softmax(
                    logits.float(), dim=1
                )[0].cpu().numpy()

                probabilities.append(probs)

                index = int(np.argmax(probs))

                individual_results[architecture] = {

                    "predicted_class": self.class_names[index],

                    "model_probability": float(probs[index]),

                    "probabilities": {
                        name: float(value)
                        for name, value in zip(
                            self.class_names, probs
                        )
                    }
                }

        probabilities = np.stack(probabilities)

        ensemble_probs = np.average(
            probabilities,
            axis=0,
            weights=self.weights
        )

        index = int(np.argmax(ensemble_probs))

        result = {

            "task": "Transformation zone classification",

            "predicted_class": self.class_names[index],

            "model_probability": float(
                ensemble_probs[index]
            ),

            "probabilities": {
                name: float(value)
                for name, value in zip(
                    self.class_names, ensemble_probs
                )
            },

            "individual_models": individual_results,

            "ensemble_weights": {
                name: float(weight)
                for name, weight in zip(
                    self.architectures, self.weights
                )
            },

            "model_agreement": sum(
                result["predicted_class"]
                == self.class_names[index]
                for result in individual_results.values()
            ),

            "probability_calibrated": False
        }

        return result

    # ========================================================
    # STEP 248: U-NET SEGMENTATION
    # ========================================================

    def segment(self, image):

        prepared, valid = (
            self.prepare_segmentation_image(image)
        )

        tensor = self.seg_transform(prepared)

        tensor = tensor.unsqueeze(0).to(self.device)

        with torch.inference_mode():

            logits = self.unet(tensor)

            assert torch.isfinite(logits).all()

            mask = logits.argmax(dim=1)[0]

            mask = mask.cpu().numpy().astype(np.uint8)

        mask[~valid] = 255

        return prepared, mask, valid

    # ========================================================
    # STEP 249: EXPERIMENTAL FEATURE EXTRACTION
    # ========================================================

    def extract_features(self, mask, valid):

        valid_pixels = int(valid.sum())

        assert valid_pixels > 0

        features = []

        for class_id in range(1, self.num_features):

            region = (mask == class_id) & valid

            pixel_count = int(region.sum())

            percentage = (
                pixel_count / valid_pixels * 100
            )

            features.append({

                "class_id": class_id,

                "feature": self.feature_names[class_id],

                "predicted_mark_pixels": pixel_count,

                "predicted_mark_percentage": float(
                    percentage
                ),

                "status": (
                    "Experimental model output"
                )
            })

        foreground_pixels = int(
            ((mask > 0) & valid).sum()
        )

        return {

            "features": features,

            "total_predicted_foreground_pixels":
                foreground_pixels,

            "total_predicted_foreground_percentage":
                foreground_pixels / valid_pixels * 100,

            "annotation_mapping_verified": False,

            "clinical_feature_detection_validated": False
        }

    # ========================================================
    # STEP 250: GRAD-CAM GENERATION
    # ========================================================

    def generate_gradcam(self, image, target_class):

        architecture = "resnet50"

        model = self.models[architecture]

        tensor = self.cnn_transform(image)

        tensor = tensor.unsqueeze(0).to(self.device)

        cam_engine = GradCAM(
            model,
            model.get_gradcam_layer()
        )

        try:

            with torch.enable_grad():

                cam, _ = cam_engine.generate(
                    tensor,
                    class_index=target_class
                )

        finally:

            cam_engine.close()

        cam = np.asarray(cam, dtype=np.float32)

        assert np.isfinite(cam).all()

        return cam

    # ========================================================
    # STEP 251: UNIFIED PREDICTION
    # ========================================================

    def predict(self, image, include_gradcam=True):

        start = time.time()

        image = self.prepare_image(image)

        classification = self.classify(image)

        prepared, mask, valid = self.segment(image)

        features = self.extract_features(mask, valid)

        target_class = self.class_names.index(
            classification["predicted_class"]
        )

        cam = None

        if include_gradcam:

            cam = self.generate_gradcam(
                image,
                target_class
            )

        report = {

            "system": "Experimental Cervical Image Analysis",

            "classification": classification,

            "segmentation": features,

            "gradcam": {
                "architecture": "resnet50",
                "generated": cam is not None,
                "target_class": (
                    classification["predicted_class"]
                ),
                "localization_validated": False
            },

            "limitations": [

                "Transformation zone type is not cancer severity.",

                "Segmentation is an experimental baseline.",

                "Predicted annotation pixels are not lesion area.",

                "No validated Swede score is generated.",

                "Not a clinical diagnostic system."
            ],

            "clinical_diagnosis_validated": False,

            "inference_time_seconds": round(
                time.time() - start, 4
            )
        }

        return {

            "report": report,

            "original_image": np.array(image),

            "segmentation_image": np.array(prepared),

            "segmentation_mask": mask,

            "gradcam": cam
        }
