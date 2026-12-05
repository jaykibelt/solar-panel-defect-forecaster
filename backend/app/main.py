import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes.degradation import router as degradation_router
from app.api.routes.health import router as health_router
from app.api.routes.predict import router as predict_router


app = FastAPI(
    title="Solar Panel Defect & Output Degradation Forecaster",
    description="API for solar panel defect analysis and power degradation forecasting.",
    version="0.2.0",
)

# Configure deployed frontend origins with a comma-separated FRONTEND_ORIGINS
# environment variable. Local Vite origins are allowed by default.
_default_origins = "http://localhost:5173,http://127.0.0.1:5173"
_allowed_origins = [
    origin.strip()
    for origin in os.getenv("FRONTEND_ORIGINS", _default_origins).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

app.include_router(health_router)
app.include_router(predict_router)
app.include_router(degradation_router)
