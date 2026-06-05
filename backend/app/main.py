from __future__ import annotations

import logging
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import desc
from sqlalchemy.orm import Session

from app.database import DetectionHistory, get_db, init_db
from app.schemas import BatchPredictionResponse, HealthResponse, HistoryItem, PredictionResponse
from app.services.predictor import DiseasePredictor

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s - %(message)s")
LOGGER = logging.getLogger(__name__)

ALLOWED_TYPES = {"image/jpeg", "image/png"}
predictor = DiseasePredictor()

app = FastAPI(
    title="Crop Disease Detection API",
    description="FastAPI backend for crop disease detection using YOLOv8 with fallback inference.",
    version="1.0.0",
)
init_db()
LOGGER.info("Database initialized")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


def _validate_image(upload: UploadFile) -> None:
    if upload.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=400, detail="Only JPG and PNG files are supported")


@app.post("/predict", response_model=PredictionResponse)
async def predict_image(
    image: Annotated[UploadFile, File(...)],
    db: Session = Depends(get_db),
) -> PredictionResponse:
    _validate_image(image)
    payload = await image.read()
    detection = predictor.predict(payload)

    db_record = DetectionHistory(
        filename=image.filename or "unknown",
        crop_type=str(detection["crop_type"]),
        disease=str(detection["disease"]),
        confidence=float(detection["confidence"]),
        severity=str(detection["severity"]),
        recommendation=str(detection["recommendation"]),
    )
    db.add(db_record)
    db.commit()

    return PredictionResponse(filename=image.filename or "unknown", detection=detection)  # type: ignore[arg-type]


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(
    images: Annotated[list[UploadFile], File(...)],
    db: Session = Depends(get_db),
) -> BatchPredictionResponse:
    if not images:
        raise HTTPException(status_code=400, detail="At least one image is required")
    if len(images) > 10:
        raise HTTPException(status_code=400, detail="Batch size cannot exceed 10 images")

    predictions: list[PredictionResponse] = []

    for image in images:
        _validate_image(image)
        payload = await image.read()
        detection = predictor.predict(payload)

        db_record = DetectionHistory(
            filename=image.filename or "unknown",
            crop_type=str(detection["crop_type"]),
            disease=str(detection["disease"]),
            confidence=float(detection["confidence"]),
            severity=str(detection["severity"]),
            recommendation=str(detection["recommendation"]),
        )
        db.add(db_record)

        predictions.append(PredictionResponse(filename=image.filename or "unknown", detection=detection))  # type: ignore[arg-type]

    db.commit()
    return BatchPredictionResponse(predictions=predictions)


@app.get("/history", response_model=list[HistoryItem])
def get_history(limit: int = 50, db: Session = Depends(get_db)) -> list[HistoryItem]:
    limit = min(max(limit, 1), 200)
    records = db.query(DetectionHistory).order_by(desc(DetectionHistory.timestamp)).limit(limit).all()
    return [
        HistoryItem(
            id=row.id,
            filename=row.filename,
            crop_type=row.crop_type,
            disease=row.disease,
            confidence=row.confidence,
            severity=row.severity,
            recommendation=row.recommendation,
            timestamp=row.timestamp,
        )
        for row in records
    ]
