from typing import Literal

from pydantic import BaseModel, Field, model_validator


class DegradationRequest(BaseModel):
    """Input telemetry and simulated defect parameters for power degradation estimation."""

    plant_id: Literal[1, 2]
    irradiation: float = Field(..., ge=0.0, allow_inf_nan=False)
    ambient_temp: float = Field(..., allow_inf_nan=False)
    module_temp: float = Field(..., allow_inf_nan=False)
    hour: int = Field(..., ge=0, le=23)
    defect_area_ratio: float = Field(..., ge=0.0, le=0.35, allow_inf_nan=False)
    severity_index: float = Field(..., ge=0.0, le=1.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_defect_state_consistency(self) -> "DegradationRequest":
        """Ensure healthy inputs have zero defect/severity and defective inputs have positive severity."""
        if self.defect_area_ratio == 0.0 and self.severity_index != 0.0:
            raise ValueError(
                "Healthy inputs with defect_area_ratio=0 must also have severity_index=0."
            )
        if self.defect_area_ratio > 0.0 and self.severity_index <= 0.0:
            raise ValueError(
                "Defective inputs with defect_area_ratio > 0 must have a positive severity_index (> 0)."
            )
        return self


class DegradationResponse(BaseModel):
    """Predicted baseline and degraded DC power output in kW."""

    healthy_dc_power_kw: float
    degraded_dc_power_kw: float
    power_loss_kw: float
