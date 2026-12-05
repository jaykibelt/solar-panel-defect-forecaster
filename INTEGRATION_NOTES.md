# SolarScope dashboard rebuild

This rebuild implements the dashboard described in the merged PR #5 and connects it to the repository's existing FastAPI endpoints. It uses the current API contracts and no additional charting package.

## Files updated

- `frontend/src/App.tsx`
- `frontend/src/App.css`
- `frontend/src/index.css`
- `frontend/index.html`
- `frontend/.env.example`
- `frontend/README.md`

The existing backend is not rewritten by this patch. It expects the already-applied CORS configuration in `backend/app/main.py` to allow local Vite origins and `FRONTEND_ORIGINS` in production.

## API contracts used

- `GET /health`
- `POST /predict/classify` with multipart field `file` and response fields `predicted_class`, `defect_probability`, `no_anomaly_probability`, `threshold`.
- `POST /predict/power` with `plant_id`, `irradiation`, `ambient_temp`, `module_temp`, `hour`, `defect_area_ratio`, `severity_index`; response fields `healthy_dc_power_kw`, `degraded_dc_power_kw`, `power_loss_kw`.

## Honesty / scope notes

- No U-Net inference is shown because the project repo currently lacks a trained U-Net checkpoint and verified pixel-level masks.
- The CNN output is not automatically converted into defect area ratio or severity index. Those remain separate scenario inputs for XGBoost.
- The XGBoost model was trained with simulated defect-related inputs and simulated degraded-power targets. The app labels its output as a prototype estimate, not as field-validated forecasting.
- Financial impact is calculated locally from power difference, user-entered productive hours and tariff. It is not an API output or a revenue guarantee.
