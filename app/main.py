"""FastAPI application for CPU ImageNet image classification."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from app.images import MAX_BYTES, ImageValidationError, decode_image
from app.model import ImageClassifier

logger = logging.getLogger(__name__)


def _configure_app_logging() -> None:
    app_logger = logging.getLogger("app")
    if not app_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s:     %(name)s - %(message)s"))
        app_logger.addHandler(handler)
    app_logger.setLevel(logging.INFO)
    app_logger.propagate = False


_configure_app_logging()


class HealthResponse(BaseModel):
    """Health check response schema."""

    status: str


class PredictionResponse(BaseModel):
    """Top-1 image classification response schema."""

    label: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)


def get_classifier(request: Request) -> ImageClassifier | None:
    """Retrieve the loaded classifier instance from application state."""
    return getattr(request.app.state, "classifier", None)


ClassifierDep = Annotated[ImageClassifier | None, Depends(get_classifier)]


def create_app(
    loader: Callable[[], ImageClassifier] = ImageClassifier.load,
) -> FastAPI:
    """Create and configure the FastAPI application with an injectable model loader."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.classifier = None
        application.state.classifier = loader()
        try:
            yield
        finally:
            application.state.classifier = None

    application = FastAPI(
        title="Image Classification API",
        version="1.0.0",
        description="Pretrained ImageNet CPU image classification API.",
        lifespan=lifespan,
    )

    @application.get("/health", response_model=HealthResponse)
    def health(classifier: ClassifierDep) -> HealthResponse:
        if classifier is None:
            raise HTTPException(status_code=503, detail="Model not ready")
        return HealthResponse(status="ok")

    @application.post("/predict", response_model=PredictionResponse)
    def predict(
        file: Annotated[UploadFile, File()],
        classifier: ClassifierDep,
    ) -> PredictionResponse:
        try:
            if classifier is None:
                raise HTTPException(status_code=503, detail="Model not ready")

            data = file.file.read(MAX_BYTES + 1)
            content_type = file.content_type
        finally:
            file.file.close()

        try:
            image = decode_image(data, content_type)
        except ImageValidationError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

        try:
            result = classifier.predict(image)
        except Exception as exc:
            logger.exception("Image inference failed for model=%s", getattr(classifier, "model_name", "unknown"))
            raise HTTPException(status_code=500, detail="Inference failed") from exc
        finally:
            image.close()

        return PredictionResponse(
            label=result["label"],
            confidence=result["confidence"],
        )

    return application


app = create_app()
