from pydantic import BaseModel


class ClassificationResponse(BaseModel):
    predicted_class: str
    defect_probability: float
    no_anomaly_probability: float
    threshold: float
