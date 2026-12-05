"""
Simulation-Based Solar Power Degradation Estimator — Training & Evaluation Script

Important Modeling Note:
- Baseline plant telemetry (IRRADIATION, AMBIENT_TEMPERATURE, MODULE_TEMPERATURE, DC_POWER)
  comes from real multi-plant SCADA sensor logs (Kaggle Solar Power Generation Data).
- DEFECT_AREA_RATIO, SEVERITY_INDEX, and DEGRADED_DC_POWER are synthetically generated
  using a physics-informed thermal & string-mismatch attenuation model.
- Accordingly, reported evaluation metrics validate surrogate model fidelity against
  simulated degradation responses rather than empirical field measurements of module defects.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)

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


def load_and_clean_plant(gen_path: Path, weather_path: Path, plant_id: int, dc_scale: float) -> pd.DataFrame:
    gen = pd.read_csv(gen_path)
    weather = pd.read_csv(weather_path)

    gen["DATE_TIME"] = pd.to_datetime(gen["DATE_TIME"], format="mixed", dayfirst=True)
    weather["DATE_TIME"] = pd.to_datetime(weather["DATE_TIME"], format="mixed", dayfirst=True)

    # Verify DC-to-AC scale consistency (Plant 1 raw DC_POWER is ~10x AC_POWER in Kaggle CSVs)
    daytime_raw = gen[gen["AC_POWER"] > 0]
    raw_dc_ac_ratio = (daytime_raw["DC_POWER"] / daytime_raw["AC_POWER"]).median()
    scaled_dc_ac_ratio = raw_dc_ac_ratio * dc_scale
    print(
        f"Plant {plant_id} unit check -> Raw median DC/AC ratio: {raw_dc_ac_ratio:.2f} | "
        f"Applied dc_scale={dc_scale} -> Scaled DC/AC ratio: {scaled_dc_ac_ratio:.3f}"
    )

    # Aggregate inverter-level DC power per 15-min timestamp and normalize to kW
    plant_gen = (
        gen.groupby("DATE_TIME", as_index=False)["DC_POWER"]
        .sum()
        .assign(DC_POWER=lambda df: df["DC_POWER"] * dc_scale)
    )

    merged = pd.merge(plant_gen, weather, on="DATE_TIME", how="inner")

    # Filter out nighttime and zero-power inverter trip glitches
    merged = merged[(merged["DC_POWER"] > 50.0) & (merged["IRRADIATION"] > 0.05)].copy()
    merged = merged.sort_values("DATE_TIME").reset_index(drop=True)

    merged["PLANT_ID"] = plant_id
    merged["TEMP_DELTA"] = merged["MODULE_TEMPERATURE"] - merged["AMBIENT_TEMPERATURE"]
    merged["HOUR"] = merged["DATE_TIME"].dt.hour
    return merged


def synthesize_degradation_states(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(df)

    # ~25% healthy baseline rows (0.0), ~75% simulated fault rows across [0.01, 0.35]
    is_healthy = rng.random(n) < 0.25
    defect_area = np.where(is_healthy, 0.0, rng.uniform(0.01, 0.35, size=n))
    severity = np.where(is_healthy, 0.0, rng.uniform(0.35, 1.0, size=n))

    # String-level mismatch & thermal stress attenuation model
    thermal_factor = 1.0 + 0.005 * np.clip(df["TEMP_DELTA"].values, 0.0, 40.0)
    loss_fraction = np.clip(1.85 * defect_area * severity * thermal_factor, 0.0, 0.75)

    out = df.copy()
    out["DEFECT_AREA_RATIO"] = defect_area
    out["SEVERITY_INDEX"] = severity
    out["DEGRADED_DC_POWER"] = out["DC_POWER"] * (1.0 - loss_fraction)
    return out


def chronological_split(df: pd.DataFrame, train_frac: float = 0.70, val_frac: float = 0.15):
    """Splits each plant chronologically (70% train / 15% val / 15% test) to prevent temporal leakage."""
    train_parts, val_parts, test_parts = [], [], []
    for _, grp in df.groupby("PLANT_ID"):
        grp = grp.sort_values("DATE_TIME").reset_index(drop=True)
        n = len(grp)
        train_end = int(n * train_frac)
        val_end = int(n * (train_frac + val_frac))
        train_parts.append(grp.iloc[:train_end])
        val_parts.append(grp.iloc[train_end:val_end])
        test_parts.append(grp.iloc[val_end:])

    return (
        pd.concat(train_parts, ignore_index=True),
        pd.concat(val_parts, ignore_index=True),
        pd.concat(test_parts, ignore_index=True),
    )


def main():
    data_dir = Path("data")
    p1 = load_and_clean_plant(
        data_dir / "Plant_1_Generation_Data.csv",
        data_dir / "Plant_1_Weather_Sensor_Data.csv",
        plant_id=1,
        dc_scale=0.1,  # Plant 1 raw DC_POWER is logged at ~10x kW scale (0.1 kW units)
    )
    p2 = load_and_clean_plant(
        data_dir / "Plant_2_Generation_Data.csv",
        data_dir / "Plant_2_Weather_Sensor_Data.csv",
        plant_id=2,
        dc_scale=1.0,  # Plant 2 DC_POWER is logged directly in kW
    )

    full_df = synthesize_degradation_states(pd.concat([p1, p2], ignore_index=True))
    train_df, val_df, test_df = chronological_split(full_df, train_frac=0.70, val_frac=0.15)

    X_train, y_train = train_df[FEATURE_COLUMNS], train_df["DEGRADED_DC_POWER"]
    X_val, y_val = val_df[FEATURE_COLUMNS], val_df["DEGRADED_DC_POWER"]
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df["DEGRADED_DC_POWER"]

    model = xgb.XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=42,
        early_stopping_rounds=30,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    preds = model.predict(X_test)
    print(
        f"\nChronological Test Set -> MAPE: {mean_absolute_percentage_error(y_test, preds)*100:.2f}% | "
        f"MAE: {mean_absolute_error(y_test, preds):.1f} kW | "
        f"RMSE: {root_mean_squared_error(y_test, preds):.1f} kW | "
        f"R2: {r2_score(y_test, preds):.4f}"
    )

    eval_df = X_test.assign(ACTUAL_KW=y_test.values, PRED_KW=preds)
    for pid, grp in eval_df.groupby("PLANT_ID"):
        print(
            f"Plant {int(pid)} -> "
            f"MAPE: {mean_absolute_percentage_error(grp['ACTUAL_KW'], grp['PRED_KW'])*100:.2f}% | "
            f"MAE: {mean_absolute_error(grp['ACTUAL_KW'], grp['PRED_KW']):.1f} kW | "
            f"RMSE: {root_mean_squared_error(grp['ACTUAL_KW'], grp['PRED_KW']):.1f} kW | "
            f"R2: {r2_score(grp['ACTUAL_KW'], grp['PRED_KW']):.4f}"
        )

    out_path = Path("backend/app/ml/degradation/models/xgb_degradation.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(out_path))
    print(f"Saved model to {out_path}")


if __name__ == "__main__":
    main()
