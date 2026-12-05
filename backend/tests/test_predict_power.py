from io import BytesIO
import math

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
import xgboost as xgb

from app.main import app
from app.ml.degradation.inference import FEATURE_COLUMNS, MODEL_PATH, DegradationForecaster

client = TestClient(app)


def _base_payload(**overrides) -> dict:
    payload = {
        "plant_id": 1,
        "irradiation": 0.8,
        "ambient_temp": 28.0,
        "module_temp": 45.0,
        "hour": 12,
        "defect_area_ratio": 0.15,
        "severity_index": 0.6,
    }
    payload.update(overrides)
    return payload


def test_xgboost_checkpoint_loading():
    """Verify the XGBoost checkpoint loads with the expected 8 features and regression objective."""
    assert MODEL_PATH.is_file()
    model = xgb.XGBRegressor()
    model.load_model(str(MODEL_PATH))

    booster = model.get_booster()
    assert booster.feature_names == FEATURE_COLUMNS
    assert booster.num_features() == 8
    assert model.get_params().get("objective") == "reg:squarederror"

    forecaster = DegradationForecaster(MODEL_PATH)
    result = forecaster.predict_power_kw(
        plant_id=1,
        irradiation=0.8,
        ambient_temp=28.0,
        module_temp=45.0,
        hour=12,
        defect_area_ratio=0.15,
        severity_index=0.6,
    )
    assert set(result.keys()) == {
        "healthy_dc_power_kw",
        "degraded_dc_power_kw",
        "power_loss_kw",
    }
    assert all(math.isfinite(val) for val in result.values())


@pytest.mark.parametrize("plant_id", [1, 2])
def test_predict_power_success(plant_id: int):
    """Verify successful power estimation for valid synthetic inputs on plants 1 and 2."""
    response = client.post("/predict/power", json=_base_payload(plant_id=plant_id))
    assert response.status_code == 200
    body = response.json()
    assert set(body.keys()) == {
        "healthy_dc_power_kw",
        "degraded_dc_power_kw",
        "power_loss_kw",
    }
    assert all(math.isfinite(val) for val in body.values())


def test_predict_power_healthy_baseline():
    """Verify healthy baseline inputs (zero defect area and severity) yield zero power loss."""
    response = client.post(
        "/predict/power",
        json=_base_payload(defect_area_ratio=0.0, severity_index=0.0),
    )
    assert response.status_code == 200
    body = response.json()
    assert body["healthy_dc_power_kw"] == body["degraded_dc_power_kw"]
    assert body["power_loss_kw"] == 0.0


def test_predict_power_defect_related():
    """Verify defective synthetic inputs produce degraded power <= healthy baseline."""
    response = client.post(
        "/predict/power",
        json=_base_payload(defect_area_ratio=0.25, severity_index=0.85),
    )
    assert response.status_code == 200
    body = response.json()
    assert body["degraded_dc_power_kw"] < body["healthy_dc_power_kw"]
    assert body["power_loss_kw"] > 0.0


@pytest.mark.parametrize("invalid_plant_id", [0, 3, -1])
def test_predict_power_invalid_plant_id(invalid_plant_id: int):
    response = client.post("/predict/power", json=_base_payload(plant_id=invalid_plant_id))
    assert response.status_code == 422


@pytest.mark.parametrize("invalid_hour", [-1, 24, 99])
def test_predict_power_invalid_hour(invalid_hour: int):
    response = client.post("/predict/power", json=_base_payload(hour=invalid_hour))
    assert response.status_code == 422


@pytest.mark.parametrize("invalid_ratio", [-0.01, 0.36, 1.0])
def test_predict_power_invalid_defect_area_ratio(invalid_ratio: float):
    response = client.post("/predict/power", json=_base_payload(defect_area_ratio=invalid_ratio))
    assert response.status_code == 422


@pytest.mark.parametrize("invalid_severity", [-0.1, 1.01, 2.0])
def test_predict_power_invalid_severity_index(invalid_severity: float):
    response = client.post("/predict/power", json=_base_payload(severity_index=invalid_severity))
    assert response.status_code == 422


def test_predict_power_inconsistent_healthy_vs_defective_states():
    # Zero defect area with positive severity must be rejected
    resp_zero_area = client.post(
        "/predict/power",
        json=_base_payload(defect_area_ratio=0.0, severity_index=0.5),
    )
    assert resp_zero_area.status_code == 422

    # Positive defect area with zero severity must be rejected
    resp_zero_severity = client.post(
        "/predict/power",
        json=_base_payload(defect_area_ratio=0.1, severity_index=0.0),
    )
    assert resp_zero_severity.status_code == 422


def test_existing_cnn_endpoint_still_works():
    pixels = np.full((40, 24, 3), 128, dtype=np.uint8)
    buffer = BytesIO()
    Image.fromarray(pixels, mode="RGB").save(buffer, format="PNG")

    response = client.post(
        "/predict/classify",
        files={"file": ("panel.png", buffer.getvalue(), "image/png")},
    )
    assert response.status_code == 200
    body = response.json()
    assert set(body.keys()) == {
        "predicted_class",
        "defect_probability",
        "no_anomaly_probability",
        "threshold",
    }


def test_existing_health_endpoint_still_works():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "message": "Solar Panel API is running successfully",
    }
