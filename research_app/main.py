from fastapi import Form

from pathlib import Path
from contextlib import asynccontextmanager
from PIL import Image, UnidentifiedImageError

from fastapi import (
    FastAPI,
    File,
    UploadFile,
    HTTPException
)

from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from .engine import CerviVisionEngine
from .combined_validator import CombinedValidator

import io
import warnings

BASE = Path(__file__).resolve().parent

MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 25_000_000

Image.MAX_IMAGE_PIXELS = MAX_PIXELS


@asynccontextmanager
async def lifespan(app):

    app.state.engine = CerviVisionEngine()
    app.state.validator = CombinedValidator()

    yield

    app.state.engine.hook.remove()
    del app.state.engine


app = FastAPI(
    title="CerviVision AI Research API",
    version="1.0",
    lifespan=lifespan
)

app.mount(
    "/static",
    StaticFiles(directory=BASE / "static"),
    name="static"
)


@app.get("/")
def homepage():

    return FileResponse(BASE / "static/index.html")


@app.get("/health")
def health():

    return {
        "status": "ready",
        "model": app.state.engine.config[
            "selected_experiment"
        ],
        "research_only": True
    }


@app.get("/api/models")
def model_information():

    return app.state.engine.information()


@app.post("/api/predict")
async def predict(
    file: UploadFile = File(...),
    acetic_confirmed: bool = Form(False)
):

    if not acetic_confirmed:

        await file.close()

        raise HTTPException(
            status_code=422,
            detail="Confirm acetic acid image modality first."
        )

    try:

        data = await file.read(MAX_BYTES + 1)

    finally:

        await file.close()

    if len(data) > MAX_BYTES:

        raise HTTPException(
            status_code=413,
            detail="Image exceeds 10 MB"
        )

    try:

        with warnings.catch_warnings():

            warnings.simplefilter(
                "error",
                Image.DecompressionBombWarning
            )

            with Image.open(io.BytesIO(data)) as im:

                if im.format not in [
                    "JPEG", "PNG", "WEBP"
                ]:

                    raise HTTPException(
                        status_code=415,
                        detail="Unsupported image format"
                    )

                if im.width * im.height > MAX_PIXELS:

                    raise HTTPException(
                        status_code=413,
                        detail="Image resolution too large"
                    )

                if min(im.size) < 32:

                    raise HTTPException(
                        status_code=400,
                        detail="Image is too small"
                    )

                im.load()
                image = im.copy()

    except HTTPException:
        raise

    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        Image.DecompressionBombError,
        Image.DecompressionBombWarning
    ):

        raise HTTPException(
            status_code=400,
            detail="Invalid or unsafe image"
        )

    validation = await run_in_threadpool(
        app.state.validator.validate,
        image
    )

    if not validation["accepted"]:

        raise HTTPException(
            status_code=422,
            detail=validation.get("message", "Image rejected")
        )

    result = await run_in_threadpool(
        app.state.engine.predict,
        image
    )

    result["report"]["image_validation"] = validation

    return result
