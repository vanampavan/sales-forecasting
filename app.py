import os
from datetime import timedelta

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

app = Flask(__name__)
current_data = None


def sample_sales():
    rng = np.random.default_rng(42)
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=4 * 365, freq="D")
    t = np.arange(len(dates))
    weekly = 1 + 0.13 * np.sin(2 * np.pi * t / 7)
    yearly = 1 + 0.18 * np.sin(2 * np.pi * t / 365.25 - 0.8)
    trend = 850 + 0.42 * t
    festive = np.where((dates.month == 10) | (dates.month == 11), 1.25, 1.0)
    sales = trend * weekly * yearly * festive + rng.normal(0, 65, len(dates))
    return pd.DataFrame({"date": dates, "sales": np.maximum(sales, 20).round(2)})


def make_features(series):
    frame = pd.DataFrame({"sales": series})
    for lag in (1, 2, 3, 7, 14, 21, 28):
        frame[f"lag_{lag}"] = frame["sales"].shift(lag)
    frame["rolling_7"] = frame["sales"].shift(1).rolling(7).mean()
    frame["rolling_14"] = frame["sales"].shift(1).rolling(14).mean()
    frame["rolling_28"] = frame["sales"].shift(1).rolling(28).mean()
    idx = pd.DatetimeIndex(frame.index)
    frame["day_of_week"] = idx.dayofweek
    frame["day_of_year"] = idx.dayofyear
    frame["month"] = idx.month
    frame["is_weekend"] = (idx.dayofweek >= 5).astype(int)
    return frame.dropna()


def train_and_forecast(data, horizon):
    data = data.sort_values("date").drop_duplicates("date", keep="last").copy()
    data = data.set_index("date").asfreq("D")
    data["sales"] = data["sales"].interpolate().ffill().bfill().clip(lower=0)
    series = data["sales"]
    features = make_features(series)
    if len(features) < 45:
        raise ValueError("Please upload at least 75 days of daily sales data.")

    x = features.drop(columns="sales")
    y = features["sales"]
    split = max(int(len(features) * 0.8), len(features) - 60)
    split = min(split, len(features) - 14)
    model = RandomForestRegressor(
        n_estimators=180, max_depth=10, min_samples_leaf=2,
        random_state=42, n_jobs=-1
    )
    model.fit(x.iloc[:split], y.iloc[:split])
    test_pred = model.predict(x.iloc[split:])
    actual = y.iloc[split:].to_numpy()
    mae = float(mean_absolute_error(actual, test_pred))
    rmse = float(np.sqrt(mean_squared_error(actual, test_pred)))
    nonzero = actual != 0
    mape = float(np.mean(np.abs((actual[nonzero] - test_pred[nonzero]) / actual[nonzero])) * 100) if nonzero.any() else None

    history = series.copy()
    future_rows = []
    for _ in range(horizon):
        next_date = history.index[-1] + timedelta(days=1)
        values = history.to_numpy()
        row = {f"lag_{lag}": float(values[-lag]) for lag in (1, 2, 3, 7, 14, 21, 28)}
        row.update({
            "rolling_7": float(np.mean(values[-7:])),
            "rolling_14": float(np.mean(values[-14:])),
            "rolling_28": float(np.mean(values[-28:])),
            "day_of_week": next_date.dayofweek,
            "day_of_year": next_date.dayofyear,
            "month": next_date.month,
            "is_weekend": int(next_date.dayofweek >= 5),
        })
        row = pd.DataFrame([row])
        prediction = max(0.0, float(model.predict(row)[0]))
        history.loc[next_date] = prediction
        future_rows.append({"date": next_date.strftime("%Y-%m-%d"), "sales": round(prediction, 2)})

    recent = series.tail(90)
    return {
        "history": [{"date": d.strftime("%Y-%m-%d"), "sales": round(float(v), 2)} for d, v in recent.items()],
        "forecast": future_rows,
        "metrics": {"mae": round(mae, 2), "rmse": round(rmse, 2), "mape": round(mape, 2) if mape is not None else None},
        "summary": {
            "total_sales": round(float(series.sum()), 2),
            "average_daily": round(float(series.mean()), 2),
            "best_day": round(float(series.max()), 2),
            "forecast_total": round(sum(x["sales"] for x in future_rows), 2),
            "last_date": series.index[-1].strftime("%Y-%m-%d"),
            "records": int(len(series)),
        },
    }


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.post("/api/upload")
def upload():
    global current_data
    file = request.files.get("file")
    if not file or not file.filename.lower().endswith(".csv"):
        return jsonify({"error": "Upload a CSV file."}), 400
    try:
        frame = pd.read_csv(file)
        columns = {str(c).strip().lower(): c for c in frame.columns}
        date_col = columns.get("date") or columns.get("order_date") or columns.get("ds")
        sales_col = columns.get("sales") or columns.get("revenue") or columns.get("amount")
        if date_col is None or sales_col is None:
            return jsonify({"error": "CSV must contain Date and Sales columns (Revenue or Amount is also accepted)."}), 400
        frame = frame[[date_col, sales_col]].rename(columns={date_col: "date", sales_col: "sales"})
        frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
        frame["sales"] = pd.to_numeric(frame["sales"], errors="coerce")
        frame = frame.dropna().groupby("date", as_index=False)["sales"].sum()
        if len(frame) < 75:
            return jsonify({"error": "At least 75 valid daily records are required."}), 400
        if (frame["sales"] < 0).any():
            return jsonify({"error": "Sales values cannot be negative."}), 400
        current_data = frame
        return jsonify({"message": "Dataset uploaded successfully.", "records": len(frame), "start": frame.date.min().strftime("%Y-%m-%d"), "end": frame.date.max().strftime("%Y-%m-%d")})
    except Exception as exc:
        return jsonify({"error": f"Could not read CSV: {exc}"}), 400


@app.get("/api/forecast")
def forecast():
    horizon = request.args.get("days", default=14, type=int)
    if horizon not in (7, 14, 30):
        return jsonify({"error": "Choose a forecast horizon of 7, 14, or 30 days."}), 400
    data = current_data if current_data is not None else sample_sales()
    try:
        result = train_and_forecast(data, horizon)
        result["source"] = "uploaded" if current_data is not None else "sample"
        return jsonify(result)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
