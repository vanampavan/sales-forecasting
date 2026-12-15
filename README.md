# Sales Forecasting Dashboard

A web dashboard for exploring retail sales history and forecasting future sales.

## Features
- Sales overview cards and interactive history/forecast chart
- 7, 14, or 30-day sales forecasts
- Upload a CSV containing `Date` and `Sales` columns (also accepts `Order_Date` and `Revenue` / `Amount`)
- Random Forest regression using lagged sales, rolling averages, and calendar features
- Chronological holdout evaluation with MAE, RMSE, and MAPE

## Run locally
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:5000.

## Deploy on Render
- Runtime: Python
- Build command: `pip install -r requirements.txt`
- Start command: `gunicorn --workers 1 --threads 4 app:app`

## CSV format
```csv
Date,Sales
2025-01-01,1200
2025-01-02,1350
```
Use at least 75 valid daily observations. If multiple rows share a date, their sales values are added.

## Notes and limitations
- The built-in dataset is synthetic and is only for demonstrating the dashboard.
- Uploaded data is held in process memory; it is not persistent and is shared by visitors to this demo instance. Do not upload confidential or personal customer data.
- Forecasts are estimates, not guarantees. Model metrics describe a chronological holdout period and do not prove future performance.
- This web dashboard uses a lightweight Random Forest forecasting model so it can run on a free web-service plan. The repository's original LSTM/PyTorch experiment remains documented in the project README and archive; this dashboard does not load that archived LSTM model.
