from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from prophet import Prophet
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBRegressor


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results" / "ts_summary.json"
KBTU_TO_KWH = 0.29307107

warnings.filterwarnings("ignore")


def load_total_consumption() -> tuple[pd.DataFrame, pd.DataFrame]:
    buildings = pd.read_csv(RAW / "buildings.csv", usecols=["building_id", "site_id"])
    consumption = pd.read_csv(
        RAW / "consumption.csv",
        usecols=["building_id", "meter", "timestamp", "meter_reading"],
        parse_dates=["timestamp"],
    )
    weather = pd.read_csv(RAW / "weather_data.csv", parse_dates=["timestamp"])

    electricity = consumption[consumption["meter"] == 0].dropna(subset=["meter_reading"]).copy()
    electricity = electricity.merge(buildings, on="building_id", how="left", validate="many_to_one")
    site0_mask = electricity["site_id"] == 0
    electricity.loc[site0_mask, "meter_reading"] = electricity.loc[site0_mask, "meter_reading"] * KBTU_TO_KWH

    total = (
        electricity.groupby("timestamp", as_index=False)["meter_reading"]
        .sum()
        .rename(columns={"meter_reading": "Total_Consumption"})
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    weather["precip_depth_1_hr"] = weather["precip_depth_1_hr"].mask(weather["precip_depth_1_hr"] < 0)
    weather["cloud_coverage"] = weather["cloud_coverage"].clip(lower=0, upper=9)

    weather_hourly = (
        weather.groupby("timestamp")
        .agg(
            air_temperature_mean=("air_temperature", "mean"),
            air_temperature_std=("air_temperature", "std"),
            dew_temperature_mean=("dew_temperature", "mean"),
            sea_level_pressure_mean=("sea_level_pressure", "mean"),
            wind_speed_mean=("wind_speed", "mean"),
            cloud_coverage_mean=("cloud_coverage", "mean"),
            precip_depth_sum=("precip_depth_1_hr", "sum"),
        )
        .reset_index()
    )
    weather_hourly = weather_hourly.ffill().bfill()

    ts_df = total.merge(weather_hourly, on="timestamp", how="left").sort_values("timestamp").reset_index(drop=True)
    return ts_df, total


def chronological_split(series_df: pd.DataFrame, ratio: float = 0.7) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_idx = int(len(series_df) * ratio)
    return series_df.iloc[:split_idx].copy(), series_df.iloc[split_idx:].copy()


def evaluate_forecast(y_true: pd.Series, y_pred: pd.Series | np.ndarray) -> dict[str, float]:
    y_pred = pd.Series(np.asarray(y_pred), index=y_true.index)
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def run_exp_smoothing(train: pd.Series, test: pd.Series) -> dict[str, object]:
    configs = [
        {"name": "baseline", "trend": None, "seasonal": "add", "seasonal_periods": 24, "damped_trend": False},
        {"name": "add_add_24", "trend": "add", "seasonal": "add", "seasonal_periods": 24, "damped_trend": False},
        {"name": "add_add_168", "trend": "add", "seasonal": "add", "seasonal_periods": 168, "damped_trend": False},
        {"name": "add_add_24_damped", "trend": "add", "seasonal": "add", "seasonal_periods": 24, "damped_trend": True},
        {"name": "mul_add_24", "trend": "mul", "seasonal": "add", "seasonal_periods": 24, "damped_trend": False},
    ]
    rows = []
    best = None
    best_forecast = None
    for cfg in configs:
        try:
            model = ExponentialSmoothing(
                train,
                trend=cfg["trend"],
                seasonal=cfg["seasonal"],
                seasonal_periods=cfg["seasonal_periods"],
                damped_trend=cfg["damped_trend"],
                initialization_method="estimated",
            ).fit(optimized=True, use_brute=False)
            pred = model.forecast(len(test))
            metrics = evaluate_forecast(test, pred)
            row = {**cfg, **metrics}
            rows.append(row)
            if best is None or metrics["rmse"] < best["rmse"]:
                best = row
                best_forecast = pred
        except Exception as exc:
            rows.append({**cfg, "rmse": np.nan, "mae": np.nan, "error": str(exc)})
    return {"table": pd.DataFrame(rows), "best": best, "forecast": pd.Series(best_forecast, index=test.index)}


def fit_arima_order(train: pd.Series, test: pd.Series, order: tuple[int, int, int]) -> tuple[dict[str, float], pd.Series, pd.DataFrame]:
    model = ARIMA(train, order=order)
    fitted = model.fit()
    forecast_res = fitted.get_forecast(steps=len(test))
    pred = forecast_res.predicted_mean
    ci = forecast_res.conf_int()
    metrics = evaluate_forecast(test, pred)
    return metrics, pd.Series(pred.values, index=test.index), ci


def run_arima(train: pd.Series, test: pd.Series) -> dict[str, object]:
    results = {}

    base_metrics, base_pred, base_ci = fit_arima_order(train, test, (1, 0, 0))
    results["baseline"] = {"order": (1, 0, 0), **base_metrics}

    p_rows = []
    best_p = None
    best_p_pred = None
    for p in [1, 2, 3, 6, 12]:
        metrics, pred, _ = fit_arima_order(train, test, (p, 0, 0))
        row = {"p": p, **metrics}
        p_rows.append(row)
        if best_p is None or metrics["rmse"] < best_p["rmse"]:
            best_p = row
            best_p_pred = pred

    q_rows = []
    best_q = None
    best_q_pred = None
    for q in [1, 2, 3, 6, 12]:
        metrics, pred, _ = fit_arima_order(train, test, (0, 0, q))
        row = {"q": q, **metrics}
        q_rows.append(row)
        if best_q is None or metrics["rmse"] < best_q["rmse"]:
            best_q = row
            best_q_pred = pred

    d_rows = []
    best_d = None
    best_d_pred = None
    for d in [0, 1, 2]:
        metrics, pred, _ = fit_arima_order(train, test, (0, d, 0))
        row = {"d": d, **metrics}
        d_rows.append(row)
        if best_d is None or metrics["rmse"] < best_d["rmse"]:
            best_d = row
            best_d_pred = pred

    joint_rows = []
    best_joint = None
    best_joint_pred = None
    best_joint_ci = None
    for p in [0, 1, 2, 3]:
        for d in [0, 1]:
            for q in [0, 1, 2, 3]:
                try:
                    metrics, pred, ci = fit_arima_order(train, test, (p, d, q))
                    row = {"order": (p, d, q), **metrics}
                    joint_rows.append(row)
                    if best_joint is None or metrics["rmse"] < best_joint["rmse"]:
                        best_joint = row
                        best_joint_pred = pred
                        best_joint_ci = ci
                except Exception:
                    continue

    seasonal_rows = []
    best_seasonal = None
    best_seasonal_pred = None
    for s in [24, 168]:
        try:
            model = SARIMAX(
                train,
                order=(1, 0, 1),
                seasonal_order=(1, 0, 1, s),
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            fitted = model.fit(disp=False)
            pred = fitted.get_forecast(steps=len(test)).predicted_mean
            metrics = evaluate_forecast(test, pred)
            row = {"seasonal_order": (1, 0, 1, s), **metrics}
            seasonal_rows.append(row)
            if best_seasonal is None or metrics["rmse"] < best_seasonal["rmse"]:
                best_seasonal = row
                best_seasonal_pred = pd.Series(pred.values, index=test.index)
        except Exception:
            continue

    return {
        "baseline": results["baseline"],
        "baseline_pred": base_pred,
        "baseline_ci": base_ci,
        "p_table": pd.DataFrame(p_rows),
        "best_p": best_p,
        "best_p_pred": best_p_pred,
        "q_table": pd.DataFrame(q_rows),
        "best_q": best_q,
        "best_q_pred": best_q_pred,
        "d_table": pd.DataFrame(d_rows),
        "best_d": best_d,
        "best_d_pred": best_d_pred,
        "joint_table": pd.DataFrame(joint_rows),
        "best_joint": best_joint,
        "best_joint_pred": best_joint_pred,
        "best_joint_ci": best_joint_ci,
        "seasonal_table": pd.DataFrame(seasonal_rows),
        "best_seasonal": best_seasonal,
        "best_seasonal_pred": best_seasonal_pred,
    }


def build_holidays() -> pd.DataFrame:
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
    return pd.DataFrame(dates, columns=["holiday", "ds"]).assign(ds=lambda df: pd.to_datetime(df["ds"]))


def run_prophet(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, object]:
    holidays_df = build_holidays()
    configs = [
        {"name": "baseline", "daily_fourier": 6, "weekly_fourier": 5, "yearly_fourier": 8, "holidays": False},
        {"name": "manual_seasonality", "daily_fourier": 10, "weekly_fourier": 8, "yearly_fourier": 12, "holidays": False},
        {"name": "manual_seasonality_holidays", "daily_fourier": 10, "weekly_fourier": 8, "yearly_fourier": 12, "holidays": True},
    ]
    rows = []
    best = None
    best_forecast = None
    best_components = None

    for cfg in configs:
        prophet = Prophet(
            daily_seasonality=False,
            weekly_seasonality=False,
            yearly_seasonality=False,
            holidays=holidays_df if cfg["holidays"] else None,
        )
        prophet.add_seasonality(name="daily", period=1, fourier_order=cfg["daily_fourier"])
        prophet.add_seasonality(name="weekly", period=7, fourier_order=cfg["weekly_fourier"])
        prophet.add_seasonality(name="yearly", period=365.25, fourier_order=cfg["yearly_fourier"])
        prophet.fit(train_df[["ds", "y"]])
        forecast = prophet.predict(test_df[["ds"]])
        metrics = evaluate_forecast(test_df["y"], forecast["yhat"])
        row = {**cfg, **metrics}
        rows.append(row)
        if best is None or metrics["rmse"] < best["rmse"]:
            best = row
            best_forecast = forecast
            best_components = prophet

    return {"table": pd.DataFrame(rows), "best": best, "forecast": best_forecast, "model": best_components}


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["hour"] = df["timestamp"].dt.hour
    df["dayofweek"] = df["timestamp"].dt.dayofweek
    df["month"] = df["timestamp"].dt.month
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    return df


def build_supervised(ts_df: pd.DataFrame) -> pd.DataFrame:
    df = add_calendar_features(ts_df)
    df = df.copy()
    lags = [1, 2, 3, 6, 12, 24, 48, 168]
    for lag in lags:
        df[f"lag_{lag}"] = df["Total_Consumption"].shift(lag)
    for window in [3, 6, 24, 48, 168]:
        shifted = df["Total_Consumption"].shift(1)
        df[f"roll_mean_{window}"] = shifted.rolling(window).mean()
        df[f"roll_std_{window}"] = shifted.rolling(window).std()
        df[f"roll_min_{window}"] = shifted.rolling(window).min()
        df[f"roll_max_{window}"] = shifted.rolling(window).max()
    df["expanding_mean"] = df["Total_Consumption"].shift(1).expanding().mean()
    df["expanding_std"] = df["Total_Consumption"].shift(1).expanding().std()
    df["target_t_plus_1"] = df["Total_Consumption"].shift(-1)
    return df.dropna().reset_index(drop=True)


def run_ml(supervised_df: pd.DataFrame) -> dict[str, object]:
    train_df, test_df = chronological_split(supervised_df, 0.7)
    feature_cols = [c for c in supervised_df.columns if c not in ["timestamp", "target_t_plus_1"]]
    X_train = train_df[feature_cols]
    y_train = train_df["target_t_plus_1"]
    X_test = test_df[feature_cols]
    y_test = test_df["target_t_plus_1"]

    models = {
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=300,
            random_state=42,
            n_jobs=-1,
            min_samples_leaf=2,
        ),
        "XGBRegressor": XGBRegressor(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
        ),
    }

    summary = []
    predictions = {}
    importances = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        metrics = evaluate_forecast(y_test, pred)
        predictions[name] = pd.Series(pred, index=test_df["timestamp"])
        summary.append({"model": name, **metrics})
        perm = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1)
        importances[name] = (
            pd.DataFrame({"feature": feature_cols, "importance_mean": perm.importances_mean, "importance_std": perm.importances_std})
            .sort_values("importance_mean", ascending=False)
            .reset_index(drop=True)
        )
    return {
        "summary": pd.DataFrame(summary).sort_values("rmse"),
        "predictions": predictions,
        "importances": importances,
        "train_df": train_df,
        "test_df": test_df,
        "feature_cols": feature_cols,
    }


def main() -> None:
    ts_df, total_only = load_total_consumption()
    train_df, test_df = chronological_split(ts_df, 0.7)

    es = run_exp_smoothing(train_df["Total_Consumption"], test_df["Total_Consumption"])
    arima = run_arima(train_df["Total_Consumption"], test_df["Total_Consumption"])

    prophet_train = train_df.rename(columns={"timestamp": "ds", "Total_Consumption": "y"})
    prophet_test = test_df.rename(columns={"timestamp": "ds", "Total_Consumption": "y"})
    prophet_res = run_prophet(prophet_train, prophet_test)

    supervised = build_supervised(ts_df)
    ml = run_ml(supervised)

    payload = {
        "shape": list(ts_df.shape),
        "total_only_shape": list(total_only.shape),
        "train_size": len(train_df),
        "test_size": len(test_df),
        "exp_smoothing_best": es["best"],
        "arima_baseline": arima["baseline"],
        "arima_best_p": arima["best_p"],
        "arima_best_q": arima["best_q"],
        "arima_best_d": arima["best_d"],
        "arima_best_joint": arima["best_joint"],
        "arima_best_seasonal": arima["best_seasonal"],
        "prophet_best": prophet_res["best"],
        "ml_summary": ml["summary"].to_dict(orient="records"),
        "rf_top_features": ml["importances"]["RandomForestRegressor"].head(10).to_dict(orient="records"),
        "xgb_top_features": ml["importances"]["XGBRegressor"].head(10).to_dict(orient="records"),
    }
    OUT.write_text(json.dumps(payload, indent=2, default=str))
    print(json.dumps(payload, indent=2, default=str))


if __name__ == "__main__":
    main()
