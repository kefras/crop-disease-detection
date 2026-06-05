from __future__ import annotations

import logging
import os
from io import BytesIO

import numpy as np
from PIL import Image

LOGGER = logging.getLogger(__name__)

DISEASE_METADATA = {
    "healthy": ("Low", "No treatment needed. Continue routine monitoring."),
    "early_blight": ("Medium", "Apply approved fungicide within 24 hours and remove infected leaves."),
    "late_blight": ("High", "Isolate affected plants and start targeted fungicide spray immediately."),
    "powdery_mildew": ("Medium", "Improve ventilation and apply sulfur-based treatment."),
    "leaf_spot": ("Medium", "Remove affected foliage and apply copper-based fungicide."),
    "rust": ("High", "Use rust-resistant fungicide and avoid overhead irrigation."),
}


class DiseasePredictor:
    def __init__(self) -> None:
        self._model = None
        self._model_source = "fallback"
        model_path = os.getenv("YOLO_MODEL_PATH", "models/crop_disease_yolov8.pt")

        try:
            from ultralytics import YOLO  # pylint: disable=import-outside-toplevel

            if os.path.exists(model_path):
                self._model = YOLO(model_path)
                self._model_source = "yolov8"
                LOGGER.info("Loaded YOLOv8 model from %s", model_path)
            else:
                LOGGER.warning("YOLO model not found at %s; using fallback mode", model_path)
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("YOLOv8 unavailable (%s); using fallback mode", exc)

    @property
    def model_source(self) -> str:
        return self._model_source

    def predict(self, image_bytes: bytes) -> dict[str, str | float]:
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        if self._model is not None:
            return self._predict_with_yolo(image)
        return self._predict_fallback(image)

    def _predict_with_yolo(self, image: Image.Image) -> dict[str, str | float]:
        result = self._model.predict(image, verbose=False, conf=0.25)[0]
        if not result.boxes:
            disease = "healthy"
            confidence = 0.9
        else:
            best_idx = int(np.argmax(result.boxes.conf.cpu().numpy()))
            class_id = int(result.boxes.cls[best_idx])
            confidence = float(result.boxes.conf[best_idx])
            disease = result.names.get(class_id, "leaf_spot").lower().replace(" ", "_")

        severity, recommendation = DISEASE_METADATA.get(
            disease,
            ("Medium", "Inspect field and apply crop-specific fungicide after expert confirmation."),
        )
        return {
            "crop_type": self._infer_crop_type(disease),
            "disease": disease,
            "confidence": round(confidence, 4),
            "severity": severity,
            "recommendation": recommendation,
            "model_source": self.model_source,
        }

    def _predict_fallback(self, image: Image.Image) -> dict[str, str | float]:
        arr = np.array(image)
        avg_pixel = float(arr.mean())

        if avg_pixel > 180:
            disease = "healthy"
            confidence = 0.88
        elif avg_pixel > 125:
            disease = "powdery_mildew"
            confidence = 0.83
        elif avg_pixel > 85:
            disease = "leaf_spot"
            confidence = 0.81
        else:
            disease = "late_blight"
            confidence = 0.86

        severity, recommendation = DISEASE_METADATA[disease]
        return {
            "crop_type": self._infer_crop_type(disease),
            "disease": disease,
            "confidence": confidence,
            "severity": severity,
            "recommendation": recommendation,
            "model_source": self.model_source,
        }

    @staticmethod
    def _infer_crop_type(disease: str) -> str:
        disease_to_crop = {
            "healthy": "tomatoes",
            "powdery_mildew": "grapes",
            "leaf_spot": "corn",
            "late_blight": "potatoes",
            "early_blight": "tomatoes",
            "rust": "wheat",
        }
        return disease_to_crop.get(disease, "rice")
