from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.combine import SMOTEENN
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results" / "ferules_summary.json"


def prepare_weather(weather: pd.DataFrame) -> pd.DataFrame:
    weather = weather.copy()
    weather["timestamp"] = pd.to_datetime(weather["timestamp"])
    weather["precip_depth_1_hr"] = weather["precip_depth_1_hr"].mask(
        weather["precip_depth_1_hr"] < 0
    )

    numeric_fill_cols = [
        "air_temperature",
        "dew_temperature",
        "sea_level_pressure",
        "wind_speed",
    ]
    for col in numeric_fill_cols:
        weather[col] = weather.groupby("site_id")[col].transform(
            lambda s: s.interpolate(limit_direction="both")
        )
        weather[col] = weather[col].fillna(weather.groupby("site_id")[col].transform("median"))
        weather[col] = weather[col].fillna(weather[col].median())

    weather["cloud_coverage"] = weather["cloud_coverage"].fillna(
        weather.groupby("site_id")["cloud_coverage"].transform("median")
    )
    weather["cloud_coverage"] = weather["cloud_coverage"].fillna(weather["cloud_coverage"].median())
    weather["cloud_coverage"] = weather["cloud_coverage"].round().clip(0, 9)

    weather["precip_depth_1_hr"] = weather["precip_depth_1_hr"].fillna(0)

    wind_mode = (
        weather.groupby("site_id")["wind_direction"]
        .agg(lambda s: s.mode().iloc[0] if not s.mode().empty else np.nan)
        .to_dict()
    )
    weather["wind_direction"] = weather["wind_direction"].fillna(weather["site_id"].map(wind_mode))
    weather["wind_direction"] = weather["wind_direction"].fillna(weather["wind_direction"].median())

    weather["dew_temperature"] = np.minimum(
        weather["dew_temperature"], weather["air_temperature"]
    )
    return weather


def prepare_merged() -> pd.DataFrame:
    buildings = pd.read_csv(RAW / "buildings.csv")
    weather = pd.read_csv(RAW / "weather_data.csv")
    consumption = pd.read_csv(RAW / "consumption.csv")

    buildings["is_residential"] = (buildings["primary_use"] == "Lodging/residential").astype(int)

    weather = prepare_weather(weather)

    consumption["timestamp"] = pd.to_datetime(consumption["timestamp"])
    consumption = consumption.dropna(subset=["meter_reading"]).copy()
    consumption = consumption.merge(
        buildings[["building_id", "site_id"]], on="building_id", how="left", validate="many_to_one"
    )
    mask_site0 = (consumption["site_id"] == 0) & (consumption["meter"] == 0)
    consumption.loc[mask_site0, "meter_reading"] = (
        consumption.loc[mask_site0, "meter_reading"] * 0.29307107
    )

    merged = consumption.merge(
        weather,
        on=["site_id", "timestamp"],
        how="left",
        validate="many_to_one",
    )
    merged = merged.merge(
        buildings.drop(columns=["site_id"]),
        on="building_id",
        how="left",
        validate="many_to_one",
    )
    merged["hour"] = merged["timestamp"].dt.hour.astype("int8")
    merged["day_of_week"] = merged["timestamp"].dt.dayofweek.astype("int8")
    merged["month"] = merged["timestamp"].dt.month.astype("int8")
    merged["is_weekend"] = (merged["day_of_week"] >= 5).astype("int8")
    merged["date"] = merged["timestamp"].dt.floor("D")
    return merged


def build_base(buildings: pd.DataFrame, merged: pd.DataFrame) -> pd.DataFrame:
    meter_counts = (
        merged.groupby(["building_id", "meter"]).size().unstack(fill_value=0).add_prefix("count_meter_")
    )
    meter_presence = (meter_counts > 0).astype(int).add_prefix("has_")
    record_count = merged.groupby("building_id").size().rename("record_count")

    base = buildings.set_index("building_id").join([record_count, meter_counts, meter_presence]).reset_index()
    for col in base.columns:
        if col.startswith("count_meter_"):
            base[col] = base[col].fillna(0)
        if col.startswith("has_count_meter_"):
            base[col] = base[col].fillna(0)
    return base


def build_agg(buildings: pd.DataFrame, merged: pd.DataFrame) -> pd.DataFrame:
    agg = merged.groupby("building_id").agg(
        meter_reading_mean=("meter_reading", "mean"),
        meter_reading_median=("meter_reading", "median"),
        meter_reading_max=("meter_reading", "max"),
        meter_reading_std=("meter_reading", "std"),
        meter_reading_sum=("meter_reading", "sum"),
        air_temperature_mean=("air_temperature", "mean"),
        air_temperature_std=("air_temperature", "std"),
        air_temperature_min=("air_temperature", "min"),
        air_temperature_max=("air_temperature", "max"),
        dew_temperature_mean=("dew_temperature", "mean"),
        sea_level_pressure_mean=("sea_level_pressure", "mean"),
        wind_speed_mean=("wind_speed", "mean"),
        cloud_coverage_mean=("cloud_coverage", "mean"),
        precip_depth_mean=("precip_depth_1_hr", "mean"),
    )

    meter_stats = (
        merged.groupby(["building_id", "meter"])["meter_reading"]
        .agg(["mean", "median", "max", "sum"])
        .unstack("meter")
    )
    meter_stats.columns = [f"{stat}_meter_{meter}" for stat, meter in meter_stats.columns]
    meter_counts = (
        merged.groupby(["building_id", "meter"]).size().unstack(fill_value=0).add_prefix("count_meter_")
    )
    meter_presence = (meter_counts > 0).astype(int).add_prefix("has_")

    agg = (
        buildings.set_index("building_id")
        .join([agg, meter_stats, meter_counts, meter_presence])
        .reset_index()
    )
    return agg


def build_feature_dataset(agg_df: pd.DataFrame, merged: pd.DataFrame) -> pd.DataFrame:
    feat = agg_df.copy()

    feat["building_age"] = 2017 - feat["year_built"]
    feat["log_square_feet"] = np.log1p(feat["square_feet"])
    feat["mean_energy_intensity"] = feat["meter_reading_mean"] / feat["square_feet"]
    feat["max_energy_intensity"] = feat["meter_reading_max"] / feat["square_feet"]
    feat["sum_energy_intensity"] = feat["meter_reading_sum"] / feat["square_feet"]

    meter_sum_cols = [f"sum_meter_{i}" for i in range(4)]
    meter_sum = feat.reindex(columns=meter_sum_cols, fill_value=np.nan).fillna(0)
    total_sum = meter_sum.sum(axis=1).replace(0, np.nan)
    for i in range(4):
        feat[f"share_meter_{i}"] = meter_sum[f"sum_meter_{i}"] / total_sum
    feat["steam_to_electricity_ratio"] = meter_sum["sum_meter_2"] / meter_sum["sum_meter_0"].replace(0, np.nan)
    feat["chilled_to_electricity_ratio"] = meter_sum["sum_meter_1"] / meter_sum["sum_meter_0"].replace(0, np.nan)

    daily = (
        merged.groupby(["building_id", "date"])
        .agg(
            daily_total=("meter_reading", "sum"),
            daily_mean_temp=("air_temperature", "mean"),
            weekend=("is_weekend", "max"),
        )
        .reset_index()
        .sort_values(["building_id", "date"])
    )
    daily["roll7_mean"] = daily.groupby("building_id")["daily_total"].transform(
        lambda s: s.rolling(7, min_periods=3).mean()
    )
    daily["roll7_std"] = daily.groupby("building_id")["daily_total"].transform(
        lambda s: s.rolling(7, min_periods=3).std()
    )
    daily["roll30_mean"] = daily.groupby("building_id")["daily_total"].transform(
        lambda s: s.rolling(30, min_periods=7).mean()
    )
    daily["lag1"] = daily.groupby("building_id")["daily_total"].shift(1)

    def safe_autocorr(s: pd.Series) -> float:
        return float(s.autocorr(lag=1)) if s.size > 2 else np.nan

    def safe_corr(df: pd.DataFrame) -> float:
        if df["daily_total"].nunique() <= 1 or df["daily_mean_temp"].nunique() <= 1:
            return np.nan
        return float(df["daily_total"].corr(df["daily_mean_temp"]))

    daily_features = daily.groupby("building_id").agg(
        daily_total_mean=("daily_total", "mean"),
        daily_total_std=("daily_total", "std"),
        daily_total_max=("daily_total", "max"),
        roll7_mean_mean=("roll7_mean", "mean"),
        roll7_std_mean=("roll7_std", "mean"),
        roll30_mean_mean=("roll30_mean", "mean"),
        weekend_daily_mean=("daily_total", lambda s: s[daily.loc[s.index, "weekend"] == 1].mean()),
    )

    weekday_mean = (
        daily[daily["weekend"] == 0].groupby("building_id")["daily_total"].mean().rename("weekday_daily_mean")
    )
    weekend_mean = (
        daily[daily["weekend"] == 1].groupby("building_id")["daily_total"].mean().rename("weekend_daily_mean_alt")
    )
    daily_features = daily_features.join([weekday_mean, weekend_mean])
    daily_features["weekday_weekend_ratio"] = (
        daily_features["weekday_daily_mean"] / daily_features["weekend_daily_mean_alt"]
    )
    daily_features["daily_lag1_autocorr"] = daily.groupby("building_id")["daily_total"].apply(safe_autocorr)
    daily_features["daily_temp_corr"] = daily.groupby("building_id").apply(safe_corr)

    hourly = (
        merged.groupby(["building_id", "hour"])["meter_reading"]
        .mean()
        .unstack(fill_value=0)
        .sort_index(axis=1)
    )
    hourly_share = hourly.div(hourly.sum(axis=1).replace(0, np.nan), axis=0)
    hourly_features = pd.DataFrame(index=hourly.index)
    hourly_features["peak_hour"] = hourly.idxmax(axis=1)
    hourly_features["peak_hour_fraction"] = hourly_share.max(axis=1)
    hourly_features["business_hour_fraction"] = hourly_share.loc[:, 8:18].sum(axis=1)
    hourly_features["hourly_entropy"] = -hourly_share.mul(np.log(hourly_share.replace(0, np.nan))).sum(axis=1)

    feat = (
        feat.set_index("building_id")
        .join([daily_features, hourly_features])
        .reset_index()
    )
    return feat


def split_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    target = df["is_residential"].astype(int)
    drop_cols = ["is_residential", "primary_use", "building_id"]
    X = df.drop(columns=[c for c in drop_cols if c in df.columns]).copy()

    categorical_cols = [col for col in ["site_id", "peak_hour"] if col in X.columns]
    for col in categorical_cols:
        X[col] = X[col].astype("category")

    numeric_cols = [col for col in X.columns if col not in categorical_cols]
    return X, target, numeric_cols, categorical_cols


def get_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    transformers = [
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), numeric_cols)
    ]
    if categorical_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_cols,
            )
        )
    return ColumnTransformer(transformers=transformers)


def get_models() -> dict[str, object]:
    return {
        "GaussianNB": GaussianNB(),
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=100, n_jobs=-1, random_state=42
        ),
        "XGBClassifier": XGBClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1,
            eval_metric="logloss",
            verbosity=0,
        ),
    }


def cv_results(
    df: pd.DataFrame,
    use_sampling: bool,
    selected_features: list[str] | None = None,
    models: dict[str, object] | None = None,
) -> dict[str, dict[str, list[float] | float]]:
    X, y, numeric_cols, categorical_cols = split_features(df)
    if selected_features is not None:
        X = X[selected_features].copy()
        categorical_cols = [c for c in categorical_cols if c in selected_features]
        numeric_cols = [c for c in selected_features if c not in categorical_cols]

    models = models or get_models()
    preprocessor = get_preprocessor(numeric_cols, categorical_cols)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results: dict[str, dict[str, list[float] | float]] = {}

    for name, model in models.items():
        fold_scores: list[float] = []
        for train_idx, test_idx in cv.split(X, y):
            X_train = X.iloc[train_idx]
            X_test = X.iloc[test_idx]
            y_train = y.iloc[train_idx]
            y_test = y.iloc[test_idx]

            steps: list[tuple[str, object]] = [("preprocessor", clone(preprocessor))]
            if use_sampling:
                steps.append(("sampler", SMOTEENN(random_state=42)))
            steps.append(("model", clone(model)))
            pipeline = ImbPipeline(steps)
            pipeline.fit(X_train, y_train)
            preds = pipeline.predict(X_test)
            fold_scores.append(float(f1_score(y_test, preds)))

        results[name] = {"folds": fold_scores, "average": float(np.mean(fold_scores))}
    return results


def pick_initial_15(feature_df: pd.DataFrame) -> list[str]:
    X, y, numeric_cols, categorical_cols = split_features(feature_df)
    preprocessor = get_preprocessor(numeric_cols, categorical_cols)
    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )
    pipe = ImbPipeline(
        [("preprocessor", preprocessor), ("sampler", SMOTEENN(random_state=42)), ("model", model)]
    )
    pipe.fit(X, y)
    feature_names = pipe.named_steps["preprocessor"].get_feature_names_out()
    importances = pd.Series(pipe.named_steps["model"].feature_importances_, index=feature_names).sort_values(
        ascending=False
    )
    original_map: dict[str, float] = {}
    for fname, value in importances.items():
        base_name = fname.split("__", 1)[1]
        if base_name.startswith("site_id_"):
            key = "site_id"
        elif base_name.startswith("peak_hour_"):
            key = "peak_hour"
        else:
            key = base_name
        original_map[key] = max(original_map.get(key, 0.0), float(value))
    ranked = sorted(original_map.items(), key=lambda x: x[1], reverse=True)
    return [name for name, _ in ranked[:15]]


def run_wrapper(feature_df: pd.DataFrame, initial_features: list[str]) -> dict[str, object]:
    current = initial_features.copy()
    history: list[dict[str, object]] = []

    svc_models = {"LinearSVC": LinearSVC(random_state=42, dual="auto", max_iter=5000)}

    while len(current) > 12:
        scores = {}
        for excluded in current:
            subset = [f for f in current if f != excluded]
            res = cv_results(feature_df, use_sampling=True, selected_features=subset, models=svc_models)
            scores[excluded] = res["LinearSVC"]["average"]
        best_drop = max(scores, key=scores.get)
        history.append(
            {"removed_feature": best_drop, "best_score_after_removal": float(scores[best_drop]), "remaining": len(current) - 1}
        )
        current.remove(best_drop)

    return {"initial_features": initial_features, "history": history, "final_features": current}


def main() -> None:
    merged = prepare_merged()
    buildings = (
        merged[
            [
                "building_id",
                "site_id",
                "primary_use",
                "square_feet",
                "year_built",
                "floor_count",
                "is_residential",
            ]
        ]
        .drop_duplicates("building_id")
        .sort_values("building_id")
    )
    base = build_base(buildings, merged)
    agg = build_agg(buildings, merged)
    engineered = build_feature_dataset(agg, merged)

    base_no = cv_results(base, use_sampling=False)
    base_sm = cv_results(base, use_sampling=True)
    agg_no = cv_results(agg, use_sampling=False)
    agg_sm = cv_results(agg, use_sampling=True)
    eng_no = cv_results(engineered, use_sampling=False)
    eng_sm = cv_results(engineered, use_sampling=True)

    initial_15 = pick_initial_15(engineered)
    wrapper = run_wrapper(engineered, initial_15)
    sel_no = cv_results(engineered, use_sampling=False, selected_features=wrapper["final_features"])
    sel_sm = cv_results(engineered, use_sampling=True, selected_features=wrapper["final_features"])

    payload = {
        "shapes": {
            "merged": list(merged.shape),
            "base": list(base.shape),
            "agg": list(agg.shape),
            "engineered": list(engineered.shape),
        },
        "positive_share": float(engineered["is_residential"].mean()),
        "results": {
            "base_no_sampling": base_no,
            "base_smoteenn": base_sm,
            "agg_no_sampling": agg_no,
            "agg_smoteenn": agg_sm,
            "engineered_no_sampling": eng_no,
            "engineered_smoteenn": eng_sm,
            "selected12_no_sampling": sel_no,
            "selected12_smoteenn": sel_sm,
        },
        "wrapper": wrapper,
    }
    OUT.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload["shapes"], indent=2))
    print("positive share", payload["positive_share"])
    print("initial 15", initial_15)
    print("final 12", wrapper["final_features"])


if __name__ == "__main__":
    main()
