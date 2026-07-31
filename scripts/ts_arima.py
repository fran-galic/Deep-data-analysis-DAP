from __future__ import annotations

import json
import warnings
from pathlib import Path

import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DF = pd.read_pickle(ROOT / ".cache" / "ts_hourly.pkl")
OUT = ROOT / "results" / "ts_arima.json"


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    idx = int(len(df) * 0.7)
    return df.iloc[:idx].copy(), df.iloc[idx:].copy()


def metrics(y_true: pd.Series, y_pred) -> dict[str, float]:
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def fit_arima(train: pd.Series, test: pd.Series, order: tuple[int, int, int]):
    fitted = ARIMA(train, order=order).fit()
    fc = fitted.get_forecast(steps=len(test))
    pred = pd.Series(fc.predicted_mean.values, index=test.index)
    ci = fc.conf_int()
    return metrics(test, pred), pred, ci


def fit_sarima(
    train: pd.Series,
    test: pd.Series,
    order: tuple[int, int, int],
    seasonal_order: tuple[int, int, int, int],
):
    fitted = SARIMAX(
        train,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(disp=False)
    fc = fitted.get_forecast(steps=len(test))
    pred = pd.Series(fc.predicted_mean.values, index=test.index)
    ci = fc.conf_int()
    return metrics(test, pred), pred, ci


def main() -> None:
    train_df, test_df = split(DF)
    train = train_df["Total_Consumption"]
    test = test_df["Total_Consumption"]

    payload: dict[str, object] = {}

    baseline_metrics, baseline_pred, baseline_ci = fit_arima(train, test, (1, 0, 0))
    payload["baseline"] = {
        "order": [1, 0, 0],
        **baseline_metrics,
        "pred_head": baseline_pred.head(10).tolist(),
        "ci_head": baseline_ci.head(10).round(6).values.tolist(),
    }

    p_rows = []
    best_p = None
    for p in [1, 2, 3]:
        row_metrics, pred, _ = fit_arima(train, test, (p, 0, 0))
        row = {"p": p, **row_metrics, "pred_head": pred.head(10).tolist()}
        p_rows.append(row)
        if best_p is None or row["rmse"] < best_p["rmse"]:
            best_p = row
    payload["p_sweep"] = p_rows
    payload["best_p"] = best_p

    q_rows = []
    best_q = None
    for q in [1, 2, 3]:
        row_metrics, pred, _ = fit_arima(train, test, (0, 0, q))
        row = {"q": q, **row_metrics, "pred_head": pred.head(10).tolist()}
        q_rows.append(row)
        if best_q is None or row["rmse"] < best_q["rmse"]:
            best_q = row
    payload["q_sweep"] = q_rows
    payload["best_q"] = best_q

    d_rows = []
    best_d = None
    for d in [0, 1, 2]:
        row_metrics, pred, _ = fit_arima(train, test, (0, d, 0))
        row = {"d": d, **row_metrics, "pred_head": pred.head(10).tolist()}
        d_rows.append(row)
        if best_d is None or row["rmse"] < best_d["rmse"]:
            best_d = row
    payload["d_sweep"] = d_rows
    payload["best_d"] = best_d

    joint_rows = []
    best_joint = None
    for p in [0, 1, 2]:
        for d in [0, 1]:
            for q in [0, 1, 2]:
                try:
                    row_metrics, pred, ci = fit_arima(train, test, (p, d, q))
                    row = {
                        "order": [p, d, q],
                        **row_metrics,
                        "pred_head": pred.head(10).tolist(),
                        "ci_head": ci.head(10).round(6).values.tolist(),
                    }
                    joint_rows.append(row)
                    if best_joint is None or row["rmse"] < best_joint["rmse"]:
                        best_joint = row
                except Exception:
                    continue
    joint_rows = sorted(joint_rows, key=lambda x: x["rmse"])
    payload["joint_sweep"] = joint_rows
    payload["best_joint"] = best_joint

    seasonal_rows = []
    best_seasonal = None
    for seasonal_order in [(1, 0, 0, 24), (1, 0, 0, 168)]:
        try:
            row_metrics, pred, ci = fit_sarima(train, test, (1, 0, 0), seasonal_order)
            row = {
                "order": [1, 0, 0],
                "seasonal_order": list(seasonal_order),
                **row_metrics,
                "pred_head": pred.head(10).tolist(),
                "ci_head": ci.head(10).round(6).values.tolist(),
            }
            seasonal_rows.append(row)
            if best_seasonal is None or row["rmse"] < best_seasonal["rmse"]:
                best_seasonal = row
        except Exception:
            continue
    seasonal_rows = sorted(seasonal_rows, key=lambda x: x["rmse"])
    payload["seasonal_sweep"] = seasonal_rows
    payload["best_seasonal"] = best_seasonal

    OUT.write_text(json.dumps(payload, indent=2))
    print(json.dumps({k: payload[k] for k in ["baseline", "best_p", "best_q", "best_d", "best_joint", "best_seasonal"]}, indent=2))


if __name__ == "__main__":
    main()
