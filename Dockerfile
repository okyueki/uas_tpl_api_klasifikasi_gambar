# syntax=docker/dockerfile:1

FROM python:3.11-slim AS build

WORKDIR /src

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TORCH_HOME=/opt/torch-cache

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --no-compile --index-url https://download.pytorch.org/whl/cpu \
        torch==2.14.1 torchvision==0.29.1

RUN --mount=type=bind,source=requirements.txt,target=requirements.txt \
    --mount=type=cache,target=/root/.cache/pip \
    pip install --no-compile -r requirements.txt

# Pre-cache both official ImageNet weights at build time without setting MODEL_NAME in ENV.
RUN python -c "\
from torchvision import models; \
models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.IMAGENET1K_V2); \
models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1); \
print('Cached MobileNetV3-Large V2 and EfficientNet-B0 V1')" \
    && chmod -R a+rX /opt/torch-cache

FROM python:3.11-slim AS runtime

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    TORCH_HOME=/opt/torch-cache

RUN addgroup --system --gid 1001 appgroup && \
    adduser --system --uid 1001 --ingroup appgroup appuser

COPY --from=build --chown=appuser:appgroup /opt/venv /opt/venv
COPY --from=build --chown=appuser:appgroup /opt/torch-cache /opt/torch-cache
COPY --chown=appuser:appgroup app ./app

USER appuser

EXPOSE 5100

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "5100"]
