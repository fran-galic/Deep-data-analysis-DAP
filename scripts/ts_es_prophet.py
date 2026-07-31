from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing

ROOT = Path(__file__).resolve().parents[1]
DF = pd.read_pickle(ROOT / ".cache" / "ts_hourly.pkl")
OUT = ROOT / "results" / "ts_es_prophet.json"


def split(df: pd.DataFrame):
    idx = int(len(df) * 0.7)
    return df.iloc[:idx].copy(), df.iloc[idx:].copy()


def metrics(y_true, y_pred):
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def run_es(train, test):
    configs = [
        {"name": "baseline", "trend": None, "seasonal": "add", "seasonal_periods": 24, "damped_trend": False},
        {"name": "add_add_24", "trend": "add", "seasonal": "add", "seasonal_periods": 24, "damped_trend": False},
        {"name": "add_add_24_damped", "trend": "add", "seasonal": "add", "seasonal_periods": 24, "damped_trend": True},
        {"name": "add_add_168", "trend": "add", "seasonal": "add", "seasonal_periods": 168, "damped_trend": False},
    ]
    rows = []
    for cfg in configs:
        model = ExponentialSmoothing(
            train,
            trend=cfg["trend"],
            seasonal=cfg["seasonal"],
            seasonal_periods=cfg["seasonal_periods"],
            damped_trend=cfg["damped_trend"],
            initialization_method="estimated",
        ).fit(optimized=True, use_brute=False)
        pred = model.forecast(len(test))
        rows.append({**cfg, **metrics(test, pred)})
    return pd.DataFrame(rows).sort_values("rmse")


def build_holidays():
    dates = [
        ("new_year", "2016-01-01"),
        ("memorial_day", "2016-05-30"),
        ("independence_day", "2016-07-04"),
        ("labor_day", "2016-09-05"),
        ("thanksgiving", "2016-11-24"),
        ("christmas_observed", "2016-12-26"),
        ("new_year_observed", "2017-01-02"),
        ("memorial_day", "2017-05-29"),
        ("independence_day", "2017-07-04"),
        ("labor_day", "2017-09-04"),
        ("thanksgiving", "2017-11-23"),
        ("christmas", "2017-12-25"),
    ]
    return pd.DataFrame(dates, columns=["holiday", "ds"]).assign(ds=lambda x: pd.to_datetime(x["ds"]))


def run_prophet(train_df, test_df):
    configs = [
        {"name": "baseline", "daily_fourier": 6, "weekly_fourier": 4, "yearly_fourier": 6, "holidays": False},
        {"name": "manual", "daily_fourier": 10, "weekly_fourier": 8, "yearly_fourier": 10, "holidays": False},
        {"name": "manual_holidays", "daily_fourier": 10, "weekly_fourier": 8, "yearly_fourier": 10, "holidays": True},
    ]
    holidays_df = build_holidays()
    rows = []
    for cfg in configs:
        m = Prophet(
            daily_seasonality=False,
            weekly_seasonality=False,
            yearly_seasonality=False,
            holidays=holidays_df if cfg["holidays"] else None,
        )
        m.add_seasonality("daily", period=1, fourier_order=cfg["daily_fourier"])
        m.add_seasonality("weekly", period=7, fourier_order=cfg["weekly_fourier"])
        m.add_seasonality("yearly", period=365.25, fourier_order=cfg["yearly_fourier"])
        m.fit(train_df)
        fc = m.predict(test_df[["ds"]])
        rows.append({**cfg, **metrics(test_df["y"], fc["yhat"])})
    return pd.DataFrame(rows).sort_values("rmse")


def main():
    train, test = split(DF)
    es_table = run_es(train["Total_Consumption"], test["Total_Consumption"])
    prophet_train = train.rename(columns={"timestamp": "ds", "Total_Consumption": "y"})
    prophet_test = test.rename(columns={"timestamp": "ds", "Total_Consumption": "y"})
    prophet_table = run_prophet(prophet_train[["ds", "y"]], prophet_test[["ds", "y"]])
    payload = {
        "es": es_table.to_dict(orient="records"),
        "prophet": prophet_table.to_dict(orient="records"),
    }
    OUT.write_text(json.dumps(payload, indent=2))
    print(es_table)
    print(prophet_table)


if __name__ == "__main__":
    main()
