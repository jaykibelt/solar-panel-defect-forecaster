import numpy as np
import pytest
from PIL import Image

from app.ml.cnn.inference import (
    class_to_idx,
    decision_threshold,
    model,
    predict_image,
    preprocess_image,
)


def test_cnn_inference_smoke_synthetic_image():
    """Smoke test verifying preprocessing, eval mode, and output structure on a synthetic image."""
    assert not model.training
    assert class_to_idx == {"Defect": 0, "No-Anomaly": 1}
    assert decision_threshold == pytest.approx(0.40)

    # Synthetic RGB image at non-target resolution to exercise grayscale conversion and resize
    synthetic_pixels = np.full((60, 48, 3), 128, dtype=np.uint8)
    synthetic_image = Image.fromarray(synthetic_pixels, mode="RGB")

    tensor = preprocess_image(synthetic_image)
    assert tuple(tensor.shape) == (1, 1, 40, 24)
    assert 0.0 <= float(tensor.min()) <= float(tensor.max()) <= 1.0

    result = predict_image(synthetic_image)
    assert set(result.keys()) == {
        "predicted_class",
        "defect_probability",
        "no_anomaly_probability",
        "threshold",
    }
    assert result["predicted_class"] in {"Defect", "No-Anomaly"}
    assert 0.0 <= result["defect_probability"] <= 1.0
    assert 0.0 <= result["no_anomaly_probability"] <= 1.0
    assert result["defect_probability"] + result["no_anomaly_probability"] == pytest.approx(1.0, abs=1e-5)
    assert result["threshold"] == pytest.approx(0.40)
