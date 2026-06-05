from datetime import datetime

from pydantic import BaseModel, Field


class DiseaseDetection(BaseModel):
    crop_type: str
    disease: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    severity: str
    recommendation: str
    model_source: str


class PredictionResponse(BaseModel):
    filename: str
    detection: DiseaseDetection


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]


class HistoryItem(BaseModel):
    id: int
    filename: str
    crop_type: str
    disease: str
    confidence: float
    severity: str
    recommendation: str
    timestamp: datetime


class HealthResponse(BaseModel):
    status: str
