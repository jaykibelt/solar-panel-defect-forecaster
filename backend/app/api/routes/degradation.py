from fastapi import APIRouter, HTTPException, status

from app.ml.degradation.inference import DegradationForecaster
from app.schemas.degradation import DegradationRequest, DegradationResponse

router = APIRouter(prefix="/predict", tags=["Prediction"])

forecaster = DegradationForecaster()


@router.post("/power", response_model=DegradationResponse)
async def predict_power_degradation(payload: DegradationRequest) -> DegradationResponse:
    """Estimate healthy and degraded DC power output from telemetry and defect inputs."""
    try:
        prediction = forecaster.predict_power_kw(
            plant_id=payload.plant_id,
            irradiation=payload.irradiation,
            ambient_temp=payload.ambient_temp,
            module_temp=payload.module_temp,
            hour=payload.hour,
            defect_area_ratio=payload.defect_area_ratio,
            severity_index=payload.severity_index,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Power degradation inference failed.",
        ) from exc

    return DegradationResponse(**prediction)
