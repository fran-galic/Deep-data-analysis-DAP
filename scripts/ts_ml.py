from __future__ import annotations

import json
import warnings
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DF = pd.read_pickle(ROOT / ".cache" / "ts_hourly.pkl")
OUT = ROOT / "results" / "ts_ml.json"


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["hour"] = out["timestamp"].dt.hour
    out["dayofweek"] = out["timestamp"].dt.dayofweek
    out["month"] = out["timestamp"].dt.month
    out["dayofyear"] = out["timestamp"].dt.dayofyear
    out["is_weekend"] = (out["dayofweek"] >= 5).astype(int)
    return out


def build_supervised(df: pd.DataFrame) -> pd.DataFrame:
    out = add_calendar_features(df)
    lags = [1, 2, 3, 6, 12, 24, 48, 168]
    for lag in lags:
        out[f"lag_{lag}"] = out["Total_Consumption"].shift(lag)

    shifted = out["Total_Consumption"].shift(1)
    for window in [3, 6, 12, 24, 48, 168]:
        out[f"roll_mean_{window}"] = shifted.rolling(window).mean()
        out[f"roll_std_{window}"] = shifted.rolling(window).std()
        out[f"roll_min_{window}"] = shifted.rolling(window).min()
        out[f"roll_max_{window}"] = shifted.rolling(window).max()

    out["expanding_mean"] = shifted.expanding().mean()
    out["expanding_std"] = shifted.expanding().std()
    out["target_t_plus_1"] = out["Total_Consumption"].shift(-1)
    return out.dropna().reset_index(drop=True)


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    idx = int(len(df) * 0.7)
    return df.iloc[:idx].copy(), df.iloc[idx:].copy()


def metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def main() -> None:
    supervised = build_supervised(DF)
    train_df, test_df = split(supervised)
    feature_cols = [c for c in supervised.columns if c not in ["timestamp", "target_t_plus_1"]]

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

    payload = {
        "feature_cols": feature_cols,
        "train_size": int(len(train_df)),
        "test_size": int(len(test_df)),
        "results": [],
    }

    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        score = metrics(y_test, pred)
        perm = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1)
        importance_df = (
            pd.DataFrame(
                {
                    "feature": feature_cols,
                    "importance_mean": perm.importances_mean,
                    "importance_std": perm.importances_std,
                }
            )
            .sort_values("importance_mean", ascending=False)
            .head(20)
        )
        payload["results"].append(
            {
                "model": name,
                **score,
                "pred_head": pred[:10].tolist(),
                "top_importances": importance_df.to_dict(orient="records"),
            }
        )

    OUT.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload["results"], indent=2))


if __name__ == "__main__":
    main()
