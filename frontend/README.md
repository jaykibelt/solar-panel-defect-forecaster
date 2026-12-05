# SolarScope — Solar Panel Defect & Output Degradation Forecaster

React + TypeScript + Vite dashboard for the Project 121 academic prototype.

## Run locally

```powershell
cd frontend
Copy-Item .env.example .env   # only if .env does not already exist
npm install
npm run dev
```

The frontend reads `VITE_API_BASE_URL` from `.env`. The default local value is `http://127.0.0.1:8000`.

## Connected API routes

- `GET /health` — backend availability indicator.
- `POST /predict/classify` — multipart JPEG/PNG image upload for CNN binary classification.
- `POST /predict/power` — XGBoost estimate from plant telemetry and supplied defect-area/severity scenario.

## Important model boundaries

- The integrated CNN produces image-level `Defect` / `No-Anomaly` probabilities. It does not produce a pixel mask.
- No trained U-Net checkpoint or verified pixel-level masks are currently available in this repository. The dashboard therefore shows segmentation as pending and does not invent a mask.
- Defect area ratio and severity index are entered separately for the XGBoost scenario; they are not automatically inferred from the CNN output.
- The XGBoost target includes simulated degradation values derived by a physics-inspired rule. Treat its output as a prototype scenario estimate, not field-validated power forecasting.
- The financial panel uses simple arithmetic: estimated kW difference × entered productive hours × tariff. It is not a revenue prediction.

## Production configuration

Set `VITE_API_BASE_URL` to the deployed FastAPI origin. Configure the backend's `FRONTEND_ORIGINS` environment variable to the exact deployed frontend origin.
