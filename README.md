# Crop Disease Detection (Precision Agriculture AI)

Production-ready starter system for image-based crop disease detection.

## Features

- FastAPI backend with `/predict`, `/predict/batch`, `/history`, `/health`
- YOLOv8 integration with fallback inference mode when no model file is provided
- Disease severity and treatment recommendations
- SQLite detection history for development (`data/detections.db`)
- React frontend with drag-and-drop upload, results, and trend analytics chart
- Docker and Docker Compose for local full-stack runs
- Swagger UI: `http://localhost:8000/docs`

## Architecture

- **Backend:** Python 3.11, FastAPI, SQLAlchemy, Uvicorn, Ultralytics YOLOv8
- **Frontend:** React (Vite), Fetch API, Chart.js
- **Database:** SQLite (dev), configurable for PostgreSQL in production

## Quick Start (Local)

### 1) Backend

```bash
cd /tmp/workspace/kefras/crop-disease-detection/backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

### 2) Frontend

```bash
cd /tmp/workspace/kefras/crop-disease-detection/frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

## Quick Start (Docker Compose)

```bash
cd /tmp/workspace/kefras/crop-disease-detection
docker compose up --build
```

- Frontend: `http://localhost:3000`
- Backend API: `http://localhost:8000`
- API docs: `http://localhost:8000/docs`

## API Usage

### Single prediction

```bash
curl -X POST 'http://localhost:8000/predict' \
  -F 'image=@sample-images/leaf-healthy.png;type=image/png'
```

### Batch prediction

```bash
curl -X POST 'http://localhost:8000/predict/batch' \
  -F 'images=@sample-images/leaf-healthy.png;type=image/png' \
  -F 'images=@sample-images/leaf-infected.png;type=image/png'
```

### History

```bash
curl 'http://localhost:8000/history?limit=10'
```

## YOLOv8 Model Integration

Install YOLO runtime when running model inference in production:

```bash
pip install ultralytics
```

Place your trained model at:

- `/tmp/workspace/kefras/crop-disease-detection/models/crop_disease_yolov8.pt`

Or set `YOLO_MODEL_PATH` environment variable.

If model file is unavailable, the API runs in deterministic fallback mode for quick validation and integration testing.

## Testing

```bash
cd /tmp/workspace/kefras/crop-disease-detection/backend
pytest
```

## Supported Crop/Disease Mapping

The current recommendation map supports crop/disease examples for:

- wheat, potatoes, tomatoes, grapes, corn, rice
- healthy, early blight, late blight, powdery mildew, leaf spot, rust

## Notes for Production

- Switch database to PostgreSQL via SQLAlchemy database URL
- Use HTTPS and stricter CORS origins
- Add authentication for user/farm profiles
- Deploy model artifacts with versioning
