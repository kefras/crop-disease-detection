from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from app.main import app

client = TestClient(app)


def _build_png(color: tuple[int, int, int] = (120, 120, 120)) -> bytes:
    image = Image.new("RGB", (128, 128), color=color)
    payload = BytesIO()
    image.save(payload, format="PNG")
    payload.seek(0)
    return payload.getvalue()


def test_health_endpoint() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_single_image() -> None:
    response = client.post(
        "/predict",
        files={"image": ("leaf.png", _build_png(), "image/png")},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["filename"] == "leaf.png"
    assert 0.0 <= payload["detection"]["confidence"] <= 1.0
    assert payload["detection"]["severity"] in {"Low", "Medium", "High"}


def test_predict_batch_images() -> None:
    response = client.post(
        "/predict/batch",
        files=[
            ("images", ("leaf1.png", _build_png((200, 200, 200)), "image/png")),
            ("images", ("leaf2.png", _build_png((80, 80, 80)), "image/png")),
        ],
    )
    assert response.status_code == 200
    payload = response.json()
    assert len(payload["predictions"]) == 2


def test_predict_rejects_non_images() -> None:
    response = client.post("/predict", files={"image": ("notes.txt", b"plain text", "text/plain")})
    assert response.status_code == 400
    assert "JPG and PNG" in response.json()["detail"]
