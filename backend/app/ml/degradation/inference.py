from pathlib import Path
import pandas as pd
import xgboost as xgb

MODEL_PATH = Path(__file__).resolve().parent / "models" / "xgb_degradation.json"

FEATURE_COLUMNS = [
    "PLANT_ID",
    "IRRADIATION",
    "AMBIENT_TEMPERATURE",
    "MODULE_TEMPERATURE",
    "TEMP_DELTA",
    "HOUR",
    "DEFECT_AREA_RATIO",
    "SEVERITY_INDEX",
]

class DegradationForecaster:
    def __init__(self, model_path: Path = MODEL_PATH):
        self.model = xgb.XGBRegressor()
        self.model.load_model(str(model_path))

    def predict_power_kw(
        self,
        plant_id: int,
        irradiation: float,
        ambient_temp: float,
        module_temp: float,
        hour: int,
        defect_area_ratio: float,
        severity_index: float,
    ) -> dict:
        temp_delta = module_temp - ambient_temp
        base_row = {
            "PLANT_ID": plant_id,
            "IRRADIATION": irradiation,
            "AMBIENT_TEMPERATURE": ambient_temp,
            "MODULE_TEMPERATURE": module_temp,
            "TEMP_DELTA": temp_delta,
            "HOUR": hour,
        }

        healthy_df = pd.DataFrame(
            [{**base_row, "DEFECT_AREA_RATIO": 0.0, "SEVERITY_INDEX": 0.0}]
        )[FEATURE_COLUMNS]
        degraded_df = pd.DataFrame(
            [{**base_row, "DEFECT_AREA_RATIO": defect_area_ratio, "SEVERITY_INDEX": severity_index}]
        )[FEATURE_COLUMNS]

        healthy_kw = float(self.model.predict(healthy_df)[0])
        degraded_kw = float(self.model.predict(degraded_df)[0])
        kw_loss = max(0.0, healthy_kw - degraded_kw)

        return {
            "healthy_dc_power_kw": round(healthy_kw, 2),
            "degraded_dc_power_kw": round(degraded_kw, 2),
            "power_loss_kw": round(kw_loss, 2),
        }