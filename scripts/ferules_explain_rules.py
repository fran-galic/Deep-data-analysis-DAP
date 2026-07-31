from __future__ import annotations

import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import shap
import wittgenstein as lw
from imblearn.combine import SMOTEENN
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT = ROOT / "results" / "ferules_explain_rules.json"

from scripts.ferules_prototype import (
    build_agg,
    build_feature_dataset,
    get_preprocessor,
    prepare_merged,
    split_features,
)


SELECTED_12 = [
    "weekday_weekend_ratio",
    "business_hour_fraction",
    "hourly_entropy",
    "peak_hour",
    "daily_lag1_autocorr",
    "cloud_coverage_mean",
    "wind_speed_mean",
    "sea_level_pressure_mean",
    "mean_meter_0",
    "meter_reading_median",
    "sum_meter_0",
    "mean_energy_intensity",
]


def fit_final_pipeline(feature_df: pd.DataFrame) -> tuple[ImbPipeline, pd.DataFrame, pd.Series]:
    X, y, numeric_cols, categorical_cols = split_features(feature_df)
    X = X[SELECTED_12].copy()
    categorical_cols = [c for c in categorical_cols if c in SELECTED_12]
    numeric_cols = [c for c in SELECTED_12 if c not in categorical_cols]

    preprocessor = get_preprocessor(numeric_cols, categorical_cols)
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    pipe = ImbPipeline(
        [
            ("preprocessor", preprocessor),
            ("sampler", SMOTEENN(random_state=42)),
            ("model", model),
        ]
    )
    pipe.fit(X, y)
    return pipe, X, y


def choose_building(feature_df: pd.DataFrame, merged: pd.DataFrame, pipe: ImbPipeline) -> int:
    X, y, _, _ = split_features(feature_df)
    X_sel = X[SELECTED_12].copy()
    preds = pipe.predict(X_sel)
    proba = pipe.predict_proba(X_sel)[:, 1]
    result = feature_df[["building_id", "is_residential"]].copy()
    result["pred"] = preds
    result["proba"] = proba
    counts = merged.groupby("building_id").size().rename("record_count")
    result = result.merge(counts, on="building_id", how="left")
    candidates = result[(result["pred"] == result["is_residential"]) & (result["record_count"] >= 5)]
    if candidates.empty:
        return int(result.sort_values("record_count", ascending=False).iloc[0]["building_id"])
    building_meta = feature_df[
        ["building_id", "site_id", "primary_use", "square_feet", "year_built", "floor_count", "is_residential"]
    ].drop_duplicates("building_id")

    # Prefer a building whose monthly snapshots are also stable, so the local narrative is cleaner.
    ordered = candidates.sort_values(["is_residential", "proba"], ascending=[False, False])
    for building_id in ordered["building_id"].head(40):
        snapshots = monthly_snapshot_features(merged, building_meta, int(building_id))
        if len(snapshots) < 5:
            continue
        snap_X = snapshots.reindex(columns=SELECTED_12).replace([np.inf, -np.inf], np.nan).copy()
        snap_preds = pipe.predict(snap_X)
        if (snap_preds == snapshots["is_residential"].to_numpy()).mean() >= 0.8:
            return int(building_id)

    residential = candidates[candidates["is_residential"] == 1]
    if not residential.empty:
        return int(residential.sort_values("proba", ascending=False).iloc[0]["building_id"])
    return int(candidates.sort_values("proba", ascending=False).iloc[0]["building_id"])


def monthly_snapshot_features(merged: pd.DataFrame, building_meta: pd.DataFrame, building_id: int) -> pd.DataFrame:
    building_rows = merged[merged["building_id"] == building_id].copy()
    building_rows["year_month"] = building_rows["timestamp"].dt.to_period("M").astype(str)
    month_counts = building_rows["year_month"].value_counts().sort_index()
    valid_months = month_counts[month_counts >= 24].index.tolist()
    if len(valid_months) < 5:
        valid_months = month_counts.index.tolist()[:5]
    valid_months = valid_months[:5]

    snapshots = []
    for month in valid_months:
        subset = building_rows[building_rows["year_month"] == month].copy()
        agg = build_agg(building_meta[building_meta["building_id"] == building_id], subset)
        feat = build_feature_dataset(agg, subset)
        feat["snapshot_month"] = month
        snapshots.append(feat)
    return pd.concat(snapshots, ignore_index=True)


def explain_building(
    feature_df: pd.DataFrame, merged: pd.DataFrame, pipe: ImbPipeline
) -> dict[str, object]:
    building_id = choose_building(feature_df, merged, pipe)
    building_meta = feature_df[
        ["building_id", "site_id", "primary_use", "square_feet", "year_built", "floor_count", "is_residential"]
    ].drop_duplicates("building_id")

    snapshots = monthly_snapshot_features(merged, building_meta, building_id)
    snapshots_X = snapshots.reindex(columns=SELECTED_12).replace([np.inf, -np.inf], np.nan).copy()
    transformed = pipe.named_steps["preprocessor"].transform(snapshots_X)
    feature_names = pipe.named_steps["preprocessor"].get_feature_names_out()
    model = pipe.named_steps["model"]

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(transformed)
    if isinstance(shap_values, list):
        shap_values_pos = shap_values[1]
        expected_value = explainer.expected_value[1]
    elif getattr(shap_values, "ndim", None) == 3:
        shap_values_pos = shap_values[:, :, 1]
        expected_value = explainer.expected_value[1]
    else:
        shap_values_pos = shap_values
        expected_value = explainer.expected_value

    preds = pipe.predict(snapshots_X)
    proba = pipe.predict_proba(snapshots_X)[:, 1]

    global_abs = np.abs(shap_values_pos).mean(axis=0)
    top_idx = np.argsort(global_abs)[::-1][:8]
    top_features = [
        {"feature": str(feature_names[i]), "mean_abs_shap": float(global_abs[i])} for i in top_idx
    ]

    snapshot_rows = []
    for i, row in snapshots.iterrows():
        local_idx = np.argsort(np.abs(shap_values_pos[i]))[::-1][:5]
        snapshot_rows.append(
            {
                "snapshot_month": row["snapshot_month"],
                "predicted_class": int(preds[i]),
                "predicted_probability_residential": float(proba[i]),
                "true_class": int(row["is_residential"]),
                "top_contributors": [
                    {"feature": str(feature_names[j]), "shap_value": float(shap_values_pos[i, j])}
                    for j in local_idx
                ],
                "base_value": float(expected_value),
            }
        )

    return {
        "building_id": int(building_id),
        "top_features": top_features,
        "snapshots": snapshot_rows,
    }


def ripper_grid_search(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, object]:
    candidate_params = {
        "k": [1, 2, 3],
        "prune_size": [0.1, 0.2, 0.33],
        "dl_allowance": [16, 32, 64],
    }
    features_df = train_df.copy()
    y = features_df["is_residential"].astype(int)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    best_score = -1.0
    best_params = None

    for values in itertools.product(*candidate_params.values()):
        params = dict(zip(candidate_params.keys(), values))
        fold_scores = []
        for train_idx, valid_idx in cv.split(features_df, y):
            train_fold = features_df.iloc[train_idx].copy()
            valid_fold = features_df.iloc[valid_idx].copy()
            clf = lw.RIPPER(random_state=42, **params)
            clf.fit(train_fold, class_feat="is_residential")
            preds = np.array(clf.predict(valid_fold), dtype=int)
            fold_scores.append(f1_score(valid_fold["is_residential"], preds))
        avg_score = float(np.mean(fold_scores))
        if avg_score > best_score:
            best_score = avg_score
            best_params = params

    tuned = lw.RIPPER(random_state=42, **best_params)
    tuned.fit(train_df, class_feat="is_residential")
    tuned_preds = np.array(tuned.predict(test_df), dtype=int)
    tuned_f1 = f1_score(test_df["is_residential"], tuned_preds)

    constrained = lw.RIPPER(
        random_state=42,
        **best_params,
        max_rules=3,
        max_rule_conds=2,
    )
    constrained.fit(train_df, class_feat="is_residential")
    constrained_preds = np.array(constrained.predict(test_df), dtype=int)
    constrained_f1 = f1_score(test_df["is_residential"], constrained_preds)

    return {
        "best_params": best_params,
        "cv_f1": best_score,
        "tuned_test_f1": float(tuned_f1),
        "tuned_rules": repr(tuned.ruleset_),
        "constrained_test_f1": float(constrained_f1),
        "constrained_rules": repr(constrained.ruleset_),
    }


def run_ripper(feature_df: pd.DataFrame) -> dict[str, object]:
    ripper_df = feature_df[SELECTED_12 + ["is_residential"]].copy()
    ripper_df["peak_hour"] = ripper_df["peak_hour"].astype(str)

    train_df, test_df = train_test_split(
        ripper_df,
        test_size=0.33,
        stratify=ripper_df["is_residential"],
        random_state=42,
    )

    base = lw.RIPPER(random_state=42)
    base.fit(train_df, class_feat="is_residential")
    base_preds = np.array(base.predict(test_df), dtype=int)
    base_f1 = f1_score(test_df["is_residential"], base_preds)

    grid = ripper_grid_search(train_df, test_df)

    return {
        "base_test_f1": float(base_f1),
        "base_rules": repr(base.ruleset_),
        **grid,
    }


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
    agg = build_agg(buildings, merged)
    feature_df = build_feature_dataset(agg, merged)

    pipe, _, _ = fit_final_pipeline(feature_df)
    shap_summary = explain_building(feature_df, merged, pipe)
    ripper_summary = run_ripper(feature_df)

    payload = {"shap": shap_summary, "ripper": ripper_summary}
    OUT.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
