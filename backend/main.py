
from pathlib import Path
from contextlib import asynccontextmanager

import sys
import io
import gc
import base64
import threading
import warnings

import numpy as np
import torch

from PIL import Image, UnidentifiedImageError

from fastapi import FastAPI, File, UploadFile, HTTPException

from fastapi.middleware.cors import CORSMiddleware

from starlette.concurrency import run_in_threadpool

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT / "src"))

from unified_prediction_engine import CervicalPredictionEngine


# ============================================================
# APPLICATION CONFIGURATION
# ============================================================

MAX_FILE_SIZE = 10 * 1024 * 1024

MAX_IMAGE_PIXELS = 25_000_000

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}

Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

INFERENCE_LOCK = threading.Lock()

PALETTE = np.array([
    [0, 0, 0],
    [0, 0, 255],
    [255, 0, 255],
    [255, 0, 0],
    [97, 7, 35],
    [255, 240, 0],
    [255, 255, 255]
], dtype=np.uint8)


# ============================================================
# MODEL INITIALIZATION AND CLEANUP
# ============================================================

@asynccontextmanager
async def lifespan(app):

    print("Initializing cervical prediction engine...", flush=True)

    app.state.engine = CervicalPredictionEngine(ROOT)

    print("All AI models ready", flush=True)

    yield

    app.state.engine = None

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(

    title="Cervical Image Analysis API",

    description=(
        "Experimental AI research prototype. "
        "Not a clinical diagnostic system."
    ),

    version="1.0.0",

    lifespan=lifespan
)


# ============================================================
# CORS CONFIGURATION
# ============================================================

app.add_middleware(

    CORSMiddleware,

    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000"
    ],

    allow_credentials=False,

    allow_methods=["GET", "POST"],

    allow_headers=["*"]
)


# ============================================================
# IMAGE VALIDATION
# ============================================================

def validate_image(data):

    if not data:

        raise HTTPException(
            status_code=400,
            detail="Empty image file"
        )

    if len(data) > MAX_FILE_SIZE:

        raise HTTPException(
            status_code=413,
            detail="Image exceeds 10 MB limit"
        )

    try:

        with warnings.catch_warnings():

            warnings.simplefilter(
                "error",
                Image.DecompressionBombWarning
            )

            with Image.open(io.BytesIO(data)) as image:

                if image.format not in ALLOWED_FORMATS:

                    raise HTTPException(
                        status_code=415,
                        detail="Use JPEG, PNG or WEBP"
                    )

                width, height = image.size

                if width * height > MAX_IMAGE_PIXELS:

                    raise HTTPException(
                        status_code=413,
                        detail="Image dimensions are too large"
                    )

                if width < 32 or height < 32:

                    raise HTTPException(
                        status_code=400,
                        detail="Image dimensions are too small"
                    )

                image.load()

                return image.convert("RGB")

    except HTTPException:

        raise

    except (
        Image.DecompressionBombError,
        Image.DecompressionBombWarning
    ):

        raise HTTPException(
            status_code=413,
            detail="Image dimensions are too large"
        )

    except (UnidentifiedImageError, OSError, ValueError):

        raise HTTPException(
            status_code=400,
            detail="Invalid or corrupted image"
        )


# ============================================================
# BASE64 IMAGE ENCODING
# ============================================================

def encode_image(array):

    image = Image.fromarray(
        np.asarray(array, dtype=np.uint8)
    )

    buffer = io.BytesIO()

    image.save(buffer, format="PNG")

    encoded = base64.b64encode(
        buffer.getvalue()
    ).decode("utf-8")

    return "data:image/png;base64," + encoded


# ============================================================
# SEGMENTATION VISUALIZATION
# ============================================================

def create_segmentation_visuals(image, mask):

    color_mask = np.zeros(
        (*mask.shape, 3),
        dtype=np.uint8
    )

    for class_id in range(len(PALETTE)):

        color_mask[mask == class_id] = PALETTE[class_id]

    color_mask[mask == 255] = [128, 128, 128]

    foreground = (mask > 0) & (mask < len(PALETTE))

    overlay = image.copy()

    overlay[foreground] = (

        0.45 * image[foreground]
        + 0.55 * color_mask[foreground]

    ).astype(np.uint8)

    return color_mask, overlay


# ============================================================
# GRAD-CAM VISUALIZATION
# ============================================================

def create_gradcam_overlay(original, cam):

    height, width = cam.shape

    image = np.asarray(
        Image.fromarray(original).resize(
            (width, height),
            Image.Resampling.BILINEAR
        )
    ).astype(np.float32)

    cam = np.clip(cam, 0, 1)

    red = np.clip(
        1.5 - np.abs(4 * cam - 3),
        0, 1
    )

    green = np.clip(
        1.5 - np.abs(4 * cam - 2),
        0, 1
    )

    blue = np.clip(
        1.5 - np.abs(4 * cam - 1),
        0, 1
    )

    heatmap = np.stack(
        [red, green, blue],
        axis=-1
    ) * 255

    alpha = 0.5 * cam[..., None]

    overlay = (
        (1 - alpha) * image
        + alpha * heatmap
    )

    return np.clip(
        overlay, 0, 255
    ).astype(np.uint8)


# ============================================================
# THREAD-SAFE INFERENCE
# ============================================================

def run_prediction(image, include_gradcam):

    with INFERENCE_LOCK:

        engine = app.state.engine

        if engine is None:

            raise HTTPException(
                status_code=503,
                detail="Models are not ready"
            )

        result = engine.predict(
            image,
            include_gradcam=include_gradcam
        )

        report = result["report"]

        mask, overlay = create_segmentation_visuals(
            result["segmentation_image"],
            result["segmentation_mask"]
        )

        visuals = {

            "segmentation_mask": encode_image(mask),

            "segmentation_overlay": encode_image(overlay),

            "gradcam_overlay": None
        }

        if result["gradcam"] is not None:

            cam_overlay = create_gradcam_overlay(

                result["original_image"],

                result["gradcam"]
            )

            visuals["gradcam_overlay"] = encode_image(
                cam_overlay
            )

        return {

            "success": True,

            "report": report,

            "visualizations": visuals,

            "research_only": True
        }


# ============================================================
# API ENDPOINT 1: ROOT
# ============================================================

@app.get("/")
def root():

    return {

        "application": "Cervical Image Analysis",

        "version": "1.0.0",

        "status": "running",

        "documentation": "/docs",

        "research_only": True
    }


# ============================================================
# API ENDPOINT 2: HEALTH CHECK
# ============================================================

@app.get("/health")
def health():

    engine = getattr(
        app.state, "engine", None
    )

    return {

        "status": (
            "ready" if engine is not None
            else "initializing"
        ),

        "gpu_available": torch.cuda.is_available(),

        "device": (
            str(engine.device)
            if engine is not None else None
        ),

        "models_loaded": (
            len(engine.models) + 1
            if engine is not None else 0
        )
    }


# ============================================================
# API ENDPOINT 3: MODEL INFORMATION
# ============================================================

@app.get("/api/models")
def models():

    engine = app.state.engine

    return {

        "classification_models": engine.architectures,

        "segmentation_model": "U-Net",

        "ensemble_weights": {

            name: float(weight)

            for name, weight in zip(
                engine.architectures,
                engine.weights
            )
        },

        "classification_labels": engine.class_names,

        "segmentation_labels": engine.feature_names,

        "classification_task":
            "Transformation zone classification",

        "segmentation_status":
            "Experimental baseline requiring improvement",

        "clinical_diagnosis_validated": False
    }


# ============================================================
# API ENDPOINT 4: IMAGE PREDICTION
# ============================================================

@app.post("/api/predict")
async def predict(

    file: UploadFile = File(...),

    include_gradcam: bool = True
):

    try:

        data = await file.read(
            MAX_FILE_SIZE + 1
        )

        image = validate_image(data)

        result = await run_in_threadpool(

            run_prediction,

            image,

            include_gradcam
        )

        return result

    except HTTPException:

        raise

    except torch.cuda.OutOfMemoryError:

        torch.cuda.empty_cache()

        raise HTTPException(
            status_code=503,
            detail="Insufficient GPU memory"
        )

    except Exception as exc:

        print(
            "Prediction error:",
            type(exc).__name__,
            flush=True
        )

        raise HTTPException(
            status_code=500,
            detail="Prediction failed"
        )

    finally:

        await file.close()
