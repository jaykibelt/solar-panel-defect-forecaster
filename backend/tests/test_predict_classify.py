from io import BytesIO

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.api.routes import predict as predict_route
from app.main import app

client = TestClient(app)


def _create_synthetic_image_bytes(image_format: str) -> bytes:
    """Create a synthetic RGB image encoded in the requested format for API smoke testing."""
    pixels = np.full((40, 24, 3), 128, dtype=np.uint8)
    image = Image.fromarray(pixels, mode="RGB")
    buffer = BytesIO()
    image.save(buffer, format=image_format)
    return buffer.getvalue()


@pytest.mark.parametrize(
    ("filename", "image_format", "content_type"),
    [
        ("panel.jpg", "JPEG", "image/jpeg"),
        ("panel.jpeg", "JPEG", "image/jpeg"),
        ("panel.png", "PNG", "image/png"),
    ],
)
def test_classify_image_success(filename: str, image_format: str, content_type: str):
    """Verify synthetic JPEG/JPG/PNG uploads return valid CNN classification outputs."""
    payload = _create_synthetic_image_bytes(image_format)
    response = client.post(
        "/predict/classify",
        files={"file": (filename, payload, content_type)},
    )

    assert response.status_code == 200
    body = response.json()
    assert set(body.keys()) == {
        "predicted_class",
        "defect_probability",
        "no_anomaly_probability",
        "threshold",
    }
    assert body["predicted_class"] in {"Defect", "No-Anomaly"}
    assert 0.0 <= body["defect_probability"] <= 1.0
    assert 0.0 <= body["no_anomaly_probability"] <= 1.0
    assert body["defect_probability"] + body["no_anomaly_probability"] == pytest.approx(1.0, abs=1e-5)
    assert body["threshold"] == pytest.approx(0.4)


def test_classify_missing_upload():
    response = client.post("/predict/classify")
    assert response.status_code == 422


def test_classify_invalid_corrupted_image():
    response = client.post(
        "/predict/classify",
        files={"file": ("corrupted.jpg", b"not-a-valid-jpeg-stream", "image/jpeg")},
    )
    assert response.status_code == 400
    assert "invalid or corrupted" in response.json()["detail"].lower()


def test_classify_empty_image():
    response = client.post(
        "/predict/classify",
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_classify_unsupported_file_format():
    response = client.post(
        "/predict/classify",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
    )
    assert response.status_code == 415
    assert "unsupported" in response.json()["detail"].lower()


def test_classify_unsupported_image_format_bmp():
    bmp_bytes = _create_synthetic_image_bytes("BMP")
    response = client.post(
        "/predict/classify",
        files={"file": ("panel.png", bmp_bytes, "image/png")},
    )
    assert response.status_code == 415
    assert "unsupported" in response.json()["detail"].lower()


def test_classify_oversized_upload():
    oversized_payload = b"0" * (predict_route.MAX_UPLOAD_SIZE_BYTES + 1)
    response = client.post(
        "/predict/classify",
        files={"file": ("large.jpg", oversized_payload, "image/jpeg")},
    )
    assert response.status_code == 413
    assert "maximum allowed size" in response.json()["detail"].lower()


def test_classify_inference_error(monkeypatch: pytest.MonkeyPatch):
    def _raise_inference_error(_image):
        raise RuntimeError("Simulated inference failure")

    monkeypatch.setattr(predict_route, "predict_image", _raise_inference_error)
    payload = _create_synthetic_image_bytes("PNG")
    response = client.post(
        "/predict/classify",
        files={"file": ("panel.png", payload, "image/png")},
    )
    assert response.status_code == 500
    assert response.json()["detail"] == "Model inference failed."


def test_health_endpoint_still_works():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "message": "Solar Panel API is running successfully",
    }
