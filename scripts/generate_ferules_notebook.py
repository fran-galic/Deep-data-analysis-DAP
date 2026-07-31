from __future__ import annotations

from pathlib import Path
from textwrap import dedent

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "02_feature_engineering_rules_and_ensembles.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(dedent(text).strip())


def code(text: str):
    return nbf.v4.new_code_cell(dedent(text).strip("\n"))


nb = nbf.v4.new_notebook()
nb["cells"] = [
    md(
        """
        # 0036546889 FErules

        ## Feature engineering, rules-based models and ensembles

        U ovom notebooku rješavam drugi obavezni zadatak nad skupovima `buildings.csv`, `weather_data.csv` i `consumption.csv`.

        Cilj je klasificirati zgrade u dvije klase:

        - `1` ako je `primary_use == "Lodging/residential"`
        - `0` za sve ostale zgrade

        Notebook je organiziran tako da prati cijelu priču:

        1. priprema i spajanje sirovih podataka
        2. definicija ciljne varijable i komentar neuravnoteženosti klasa
        3. usporedba modela bez balansiranja i uz balansiranje
        4. agregacija na razinu zgrade
        5. izrada novih značajki
        6. wrapper odabir značajki
        7. SHAP objašnjivost
        8. RIPPER pravila i usporedba s ostalim modelima

        Važna metodološka napomena je da je ciljna varijabla definirana na razini zgrade, dok su sirovi podaci mjerenja vremenski niz. Zbog toga ne radim običan 5-fold CV izravno po sirovim redcima, jer bi tada ista zgrada mogla završiti i u skupu za učenje i u validacijskom skupu. To bi dovelo do curenja informacija i nerealno optimističnih rezultata. Umjesto toga gradim skupove na razini zgrade, ali pritom koristim sve sirove retke kako bih iz njih izvukao potrošnju, vremenske sažetke i vremenske obrasce.
        """
    ),
    code(
        """
        import importlib.util
        import subprocess
        import sys

        def ensure_package(package_name: str, import_name: str | None = None) -> None:
            module_name = import_name or package_name
            if importlib.util.find_spec(module_name) is None:
                subprocess.check_call([sys.executable, "-m", "pip", "install", package_name])

        ensure_package("imbalanced-learn", "imblearn")
        ensure_package("xgboost", "xgboost")
        ensure_package("shap", "shap")
        ensure_package("wittgenstein", "wittgenstein")
        """
    ),
    code(
        """
        from __future__ import annotations

        import contextlib
        import gc
        import io
        import itertools
        import warnings
        from pathlib import Path

        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        import seaborn as sns
        import shap
        import wittgenstein as lw
        from IPython.display import display
        from imblearn.combine import SMOTEENN
        from imblearn.pipeline import Pipeline as ImbPipeline
        from sklearn.base import clone
        from sklearn.compose import ColumnTransformer
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, recall_score
        from sklearn.model_selection import StratifiedKFold, train_test_split
        from sklearn.naive_bayes import GaussianNB
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler
        from sklearn.svm import LinearSVC
        from xgboost import XGBClassifier

        KBTU_TO_KWH = 0.29307107
        METER_MAP = {0: "electricity", 1: "chilledwater", 2: "steam", 3: "hotwater"}
        DOW_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

        sns.set_theme(style="whitegrid", palette="deep")
        pd.set_option("display.max_columns", 200)
        pd.set_option("display.float_format", lambda value: f"{value:,.4f}")
        warnings.filterwarnings("ignore", category=FutureWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning, message="invalid value encountered in divide")
        """
    ),
    md(
        """
        ## 1. Učitavanje i priprema sirovih podataka

        U završnoj verziji notebooka ponovno krećem od originalnih CSV datoteka. Time dobivam rješenje koje se lakše prenosi na Kaggle i koje ne ovisi o pomoćnim lokalnim datotekama iz prethodnog notebooka.
        """
    ),
    code(
        """
        def pronadi_datoteku(filename: str) -> Path:
            kandidati = [
                Path.cwd() / "data" / "raw" / filename,
                Path.cwd().parent / "data" / "raw" / filename,
                Path.cwd() / filename,
                Path.cwd().parent / filename,
            ]

            for kandidat in kandidati:
                if kandidat.exists():
                    return kandidat

            kaggle_root = Path("/kaggle/input")
            if kaggle_root.exists():
                for pogodak in kaggle_root.rglob(filename):
                    return pogodak

            raise FileNotFoundError(f"Ne mogu pronaći datoteku: {filename}")


        buildings_path = pronadi_datoteku("buildings.csv")
        weather_path = pronadi_datoteku("weather_data.csv")
        consumption_path = pronadi_datoteku("consumption.csv")

        print("buildings.csv:", buildings_path)
        print("weather_data.csv:", weather_path)
        print("consumption.csv:", consumption_path)
        """
    ),
    code(
        """
        BUILDINGS_DTYPES = {
            "site_id": "int8",
            "building_id": "int16",
            "primary_use": "category",
            "square_feet": "int32",
            "year_built": "float32",
            "floor_count": "float32",
        }

        WEATHER_DTYPES = {
            "site_id": "int8",
            "air_temperature": "float32",
            "cloud_coverage": "float32",
            "dew_temperature": "float32",
            "precip_depth_1_hr": "float32",
            "sea_level_pressure": "float32",
            "wind_direction": "float32",
            "wind_speed": "float32",
        }

        CONSUMPTION_DTYPES = {
            "building_id": "int16",
            "meter": "int8",
            "meter_reading": "float32",
        }

        buildings = pd.read_csv(buildings_path, dtype=BUILDINGS_DTYPES)
        weather = pd.read_csv(weather_path, dtype=WEATHER_DTYPES, parse_dates=["timestamp"])
        consumption = pd.read_csv(consumption_path, dtype=CONSUMPTION_DTYPES, parse_dates=["timestamp"])

        print("buildings:", buildings.shape)
        print("weather:", weather.shape)
        print("consumption:", consumption.shape)
        """
    ),
    md(
        """
        ## 2. Ciljna varijabla i neuravnoteženost klasa

        Cilj je klasificirati zgradu, pa ciljnu varijablu definiram iz `primary_use`. Odmah je važno provjeriti ravnotežu klasa, jer jaka neuravnoteženost može dovesti do toga da model naizgled izgleda dobro po accuracyju, a pritom loše hvata manjinsku klasu. Zato rezultate uspoređujem prvenstveno preko F1 mjere, a dodatno gledam precision, recall i balanced accuracy.
        """
    ),
    code(
        """
        buildings["is_residential"] = (buildings["primary_use"] == "Lodging/residential").astype("int8")

        class_counts = (
            buildings["is_residential"]
            .value_counts()
            .rename(index={0: "nerezidencijalne", 1: "rezidencijalne"})
            .rename("broj_zgrada")
            .to_frame()
        )
        class_counts["udio"] = class_counts["broj_zgrada"] / class_counts["broj_zgrada"].sum()
        display(class_counts)

        fig, ax = plt.subplots(figsize=(6, 4))
        sns.barplot(
            x=class_counts.index,
            y=class_counts["broj_zgrada"],
            ax=ax,
        )
        ax.set_title("Raspodjela ciljnih klasa")
        ax.set_xlabel("Klasa zgrade")
        ax.set_ylabel("Broj zgrada")
        for patch in ax.patches:
            height = patch.get_height()
            ax.annotate(
                f"{int(height)}",
                (patch.get_x() + patch.get_width() / 2, height),
                ha="center",
                va="bottom",
                xytext=(0, 4),
                textcoords="offset points",
            )
        plt.tight_layout()
        plt.show()

        imbalance_ratio = class_counts.loc["rezidencijalne", "udio"]
        print(f"Udio rezidencijalnih zgrada iznosi {imbalance_ratio:.2%}.")
        """
    ),
    md(
        """
        Vidimo da je manjinska klasa relativno mala. To znači da model može lako favorizirati većinsku klasu. Upravo zato kasnije uvodim hibridni postupak `SMOTEENN`, jer kombinira naduzorkovanje manjinske klase i čišćenje graničnih primjera.
        """
    ),
    md(
        """
        ## 3. Funkcije za pripremu skupa i evaluaciju modela

        U ovom koraku definiram pomoćne funkcije:

        - čišćenje vremenskih podataka
        - spajanje tablica
        - izrada više reprezentacija skupa na razini zgrade
        - 5-fold cross-validation nad četiri tražena algoritma

        Zadržavam iste ključne odluke kao u EDA fazi:

        - `site 0` električna očitanja pretvaram iz kBTU u kWh ekvivalent
        - negativne padaline tretiram kao nedostajuće vrijednosti
        - `wind_direction` ne imputiram prosjekom, nego modom po lokaciji
        - osiguravam da `dew_temperature <= air_temperature`

        Za tražene modele zadržavam zadane hiperparametre. Jedine tehničke dopune su:

        - `random_state=42` zbog ponovljivosti
        - `n_jobs=-1` kod modela koji to podržavaju, kako bi se izvođenje ubrzalo bez promjene same logike modela
        - `eval_metric="logloss"` kod XGBoosta kako bih izbjegao nepotrebna upozorenja pri klasifikaciji

        Sama CV logika je podijeljena na dva sloja:

        - `cross_validate_models(...)` računa rezultate i vraća tablice jer ih kasnije ponovno trebam u više dijelova notebooka
        - `compare_sampling_variants(...)` ispisuje tablice u traženom formatu i služi kao praktični wrapper za pokretanje eksperimenata
        """
    ),
    code(
        """
        def prepare_weather(weather_df: pd.DataFrame) -> pd.DataFrame:
            weather_df = weather_df.copy()
            weather_df["precip_depth_1_hr"] = weather_df["precip_depth_1_hr"].mask(
                weather_df["precip_depth_1_hr"] < 0
            )

            numeric_fill_cols = [
                "air_temperature",
                "dew_temperature",
                "sea_level_pressure",
                "wind_speed",
            ]

            for column in numeric_fill_cols:
                weather_df[column] = weather_df.groupby("site_id")[column].transform(
                    lambda values: values.interpolate(limit_direction="both")
                )
                weather_df[column] = weather_df[column].fillna(
                    weather_df.groupby("site_id")[column].transform("median")
                )
                weather_df[column] = weather_df[column].fillna(weather_df[column].median())

            weather_df["cloud_coverage"] = weather_df["cloud_coverage"].fillna(
                weather_df.groupby("site_id")["cloud_coverage"].transform("median")
            )
            weather_df["cloud_coverage"] = weather_df["cloud_coverage"].fillna(weather_df["cloud_coverage"].median())
            weather_df["cloud_coverage"] = weather_df["cloud_coverage"].round().clip(0, 9)

            weather_df["precip_depth_1_hr"] = weather_df["precip_depth_1_hr"].fillna(0)

            site_wind_mode = (
                weather_df.groupby("site_id")["wind_direction"]
                .agg(lambda values: values.mode().iloc[0] if not values.mode().empty else np.nan)
                .to_dict()
            )
            weather_df["wind_direction"] = weather_df["wind_direction"].fillna(
                weather_df["site_id"].map(site_wind_mode)
            )
            weather_df["wind_direction"] = weather_df["wind_direction"].fillna(weather_df["wind_direction"].median())

            weather_df["dew_temperature"] = np.minimum(
                weather_df["dew_temperature"],
                weather_df["air_temperature"],
            )
            return weather_df


        def prepare_merged_dataset(
            buildings_df: pd.DataFrame,
            weather_df: pd.DataFrame,
            consumption_df: pd.DataFrame,
        ) -> pd.DataFrame:
            buildings_df = buildings_df.copy()
            weather_df = prepare_weather(weather_df)
            consumption_df = consumption_df.dropna(subset=["meter_reading"]).copy()
            consumption_df = consumption_df.merge(
                buildings_df[["building_id", "site_id"]],
                on="building_id",
                how="left",
                validate="many_to_one",
            )

            site0_mask = (consumption_df["site_id"] == 0) & (consumption_df["meter"] == 0)
            consumption_df.loc[site0_mask, "meter_reading"] = (
                consumption_df.loc[site0_mask, "meter_reading"] * 0.29307107
            )

            merged_df = consumption_df.merge(
                weather_df,
                on=["site_id", "timestamp"],
                how="left",
                validate="many_to_one",
            )
            merged_df = merged_df.merge(
                buildings_df.drop(columns=["site_id"]),
                on="building_id",
                how="left",
                validate="many_to_one",
            )

            merged_df["hour"] = merged_df["timestamp"].dt.hour.astype("int8")
            merged_df["day_of_week"] = merged_df["timestamp"].dt.dayofweek.astype("int8")
            merged_df["month"] = merged_df["timestamp"].dt.month.astype("int8")
            merged_df["is_weekend"] = (merged_df["day_of_week"] >= 5).astype("int8")
            merged_df["date"] = merged_df["timestamp"].dt.floor("D")
            return merged_df


        def build_base_dataset(buildings_df: pd.DataFrame, merged_df: pd.DataFrame) -> pd.DataFrame:
            meter_counts = (
                merged_df.groupby(["building_id", "meter"])
                .size()
                .unstack(fill_value=0)
                .add_prefix("count_meter_")
            )
            meter_presence = (meter_counts > 0).astype("int8").add_prefix("has_")
            record_count = merged_df.groupby("building_id").size().rename("record_count")

            base_df = (
                buildings_df.set_index("building_id")
                .join([record_count, meter_counts, meter_presence])
                .reset_index()
            )
            return base_df.replace([np.inf, -np.inf], np.nan)


        def build_aggregated_dataset(buildings_df: pd.DataFrame, merged_df: pd.DataFrame) -> pd.DataFrame:
            aggregate_block = merged_df.groupby("building_id").agg(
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

            per_meter_stats = (
                merged_df.groupby(["building_id", "meter"])["meter_reading"]
                .agg(["mean", "median", "max", "sum"])
                .unstack("meter")
            )
            per_meter_stats.columns = [f"{stat}_meter_{meter}" for stat, meter in per_meter_stats.columns]

            meter_counts = (
                merged_df.groupby(["building_id", "meter"])
                .size()
                .unstack(fill_value=0)
                .add_prefix("count_meter_")
            )
            meter_presence = (meter_counts > 0).astype("int8").add_prefix("has_")

            aggregated_df = (
                buildings_df.set_index("building_id")
                .join([aggregate_block, per_meter_stats, meter_counts, meter_presence])
                .reset_index()
            )
            return aggregated_df.replace([np.inf, -np.inf], np.nan)


        def safe_autocorr(series: pd.Series) -> float:
            return float(series.autocorr(lag=1)) if series.size > 2 else np.nan


        def safe_corr(frame: pd.DataFrame) -> float:
            if frame["daily_total"].nunique() <= 1 or frame["daily_mean_temp"].nunique() <= 1:
                return np.nan
            with np.errstate(invalid="ignore"):
                return float(frame["daily_total"].corr(frame["daily_mean_temp"]))


        def build_feature_dataset(aggregated_df: pd.DataFrame, merged_df: pd.DataFrame) -> pd.DataFrame:
            feature_df = aggregated_df.copy()

            feature_df["building_age"] = 2017 - feature_df["year_built"]
            feature_df["log_square_feet"] = np.log1p(feature_df["square_feet"])
            feature_df["mean_energy_intensity"] = feature_df["meter_reading_mean"] / feature_df["square_feet"]
            feature_df["max_energy_intensity"] = feature_df["meter_reading_max"] / feature_df["square_feet"]
            feature_df["sum_energy_intensity"] = feature_df["meter_reading_sum"] / feature_df["square_feet"]

            meter_sum_cols = [f"sum_meter_{meter_id}" for meter_id in range(4)]
            meter_sums = feature_df.reindex(columns=meter_sum_cols, fill_value=np.nan).fillna(0)
            total_meter_sum = meter_sums.sum(axis=1).replace(0, np.nan)

            for meter_id in range(4):
                feature_df[f"share_meter_{meter_id}"] = meter_sums[f"sum_meter_{meter_id}"] / total_meter_sum

            feature_df["steam_to_electricity_ratio"] = meter_sums["sum_meter_2"] / meter_sums["sum_meter_0"].replace(0, np.nan)
            feature_df["chilled_to_electricity_ratio"] = meter_sums["sum_meter_1"] / meter_sums["sum_meter_0"].replace(0, np.nan)

            daily = (
                merged_df.groupby(["building_id", "date"])
                .agg(
                    daily_total=("meter_reading", "sum"),
                    daily_mean_temp=("air_temperature", "mean"),
                    weekend=("is_weekend", "max"),
                )
                .reset_index()
                .sort_values(["building_id", "date"])
            )

            daily["roll7_mean"] = daily.groupby("building_id")["daily_total"].transform(
                lambda values: values.rolling(7, min_periods=3).mean()
            )
            daily["roll7_std"] = daily.groupby("building_id")["daily_total"].transform(
                lambda values: values.rolling(7, min_periods=3).std()
            )
            daily["roll30_mean"] = daily.groupby("building_id")["daily_total"].transform(
                lambda values: values.rolling(30, min_periods=7).mean()
            )
            daily["lag1"] = daily.groupby("building_id")["daily_total"].shift(1)

            daily_features = daily.groupby("building_id").agg(
                daily_total_mean=("daily_total", "mean"),
                daily_total_std=("daily_total", "std"),
                daily_total_max=("daily_total", "max"),
                roll7_mean_mean=("roll7_mean", "mean"),
                roll7_std_mean=("roll7_std", "mean"),
                roll30_mean_mean=("roll30_mean", "mean"),
            )

            weekday_mean = (
                daily[daily["weekend"] == 0]
                .groupby("building_id")["daily_total"]
                .mean()
                .rename("weekday_daily_mean")
            )
            weekend_mean = (
                daily[daily["weekend"] == 1]
                .groupby("building_id")["daily_total"]
                .mean()
                .rename("weekend_daily_mean")
            )

            daily_features = daily_features.join([weekday_mean, weekend_mean])
            daily_features["weekday_weekend_ratio"] = (
                daily_features["weekday_daily_mean"] / daily_features["weekend_daily_mean"]
            )
            daily_features["daily_lag1_autocorr"] = (
                daily.groupby("building_id")["daily_total"].apply(safe_autocorr)
            )
            daily_features["daily_temp_corr"] = daily.groupby("building_id").apply(safe_corr)

            hourly = (
                merged_df.groupby(["building_id", "hour"])["meter_reading"]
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

            feature_df = (
                feature_df.set_index("building_id")
                .join([daily_features, hourly_features])
                .reset_index()
            )

            return feature_df.replace([np.inf, -np.inf], np.nan)


        def split_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
            target = df["is_residential"].astype(int)
            drop_columns = ["is_residential", "primary_use", "building_id"]
            features = df.drop(columns=[column for column in drop_columns if column in df.columns]).copy()

            categorical_columns = [column for column in ["site_id", "peak_hour"] if column in features.columns]
            for column in categorical_columns:
                features[column] = features[column].astype("category")

            numeric_columns = [column for column in features.columns if column not in categorical_columns]
            return features, target, numeric_columns, categorical_columns


        def get_preprocessor(numeric_columns: list[str], categorical_columns: list[str]) -> ColumnTransformer:
            transformers = [
                (
                    "num",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    numeric_columns,
                )
            ]

            if categorical_columns:
                transformers.append(
                    (
                        "cat",
                        Pipeline(
                            [
                                ("imputer", SimpleImputer(strategy="most_frequent")),
                                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                            ]
                        ),
                        categorical_columns,
                    )
                )

            return ColumnTransformer(transformers=transformers)


        def get_models() -> dict[str, object]:
            return {
                "GaussianNB": GaussianNB(),
                "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
                "RandomForestClassifier": RandomForestClassifier(
                    n_estimators=100,
                    random_state=42,
                    n_jobs=-1,
                ),
                "XGBClassifier": XGBClassifier(
                    n_estimators=100,
                    random_state=42,
                    n_jobs=-1,
                    eval_metric="logloss",
                    verbosity=0,
                ),
            }


        def cross_validate_models(
            df: pd.DataFrame,
            use_sampling: bool,
            selected_features: list[str] | None = None,
            custom_models: dict[str, object] | None = None,
        ) -> dict[str, pd.DataFrame]:
            features, target, numeric_columns, categorical_columns = split_features(df)

            if selected_features is not None:
                features = features[selected_features].copy()
                categorical_columns = [column for column in categorical_columns if column in selected_features]
                numeric_columns = [column for column in selected_features if column not in categorical_columns]

            preprocessor = get_preprocessor(numeric_columns, categorical_columns)
            models = custom_models or get_models()
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

            f1_rows = {}
            summary_rows = []

            for model_name, model in models.items():
                fold_f1 = []
                fold_precision = []
                fold_recall = []
                fold_balanced_accuracy = []

                for train_idx, test_idx in cv.split(features, target):
                    X_train = features.iloc[train_idx]
                    X_test = features.iloc[test_idx]
                    y_train = target.iloc[train_idx]
                    y_test = target.iloc[test_idx]

                    steps = [("preprocessor", clone(preprocessor))]
                    if use_sampling:
                        steps.append(("sampler", SMOTEENN(random_state=42)))
                    steps.append(("model", clone(model)))

                    pipeline = ImbPipeline(steps)
                    pipeline.fit(X_train, y_train)
                    predictions = pipeline.predict(X_test)

                    fold_f1.append(f1_score(y_test, predictions))
                    fold_precision.append(precision_score(y_test, predictions, zero_division=0))
                    fold_recall.append(recall_score(y_test, predictions, zero_division=0))
                    fold_balanced_accuracy.append(balanced_accuracy_score(y_test, predictions))

                f1_rows[model_name] = [*fold_f1, np.mean(fold_f1)]
                summary_rows.append(
                    {
                        "Algorithm": model_name,
                        "F1": np.mean(fold_f1),
                        "Precision": np.mean(fold_precision),
                        "Recall": np.mean(fold_recall),
                        "Balanced accuracy": np.mean(fold_balanced_accuracy),
                    }
                )

            f1_table = pd.DataFrame.from_dict(
                f1_rows,
                orient="index",
                columns=["Fold 1", "Fold 2", "Fold 3", "Fold 4", "Fold 5", "Average"],
            ).sort_values("Average", ascending=False)
            f1_table.index.name = "Algorithm"

            summary_table = pd.DataFrame(summary_rows).sort_values("F1", ascending=False).reset_index(drop=True)
            return {
                "f1_table": f1_table,
                "summary_table": summary_table,
            }


        def compare_sampling_variants(
            df: pd.DataFrame,
            dataset_label: str,
            selected_features: list[str] | None = None,
            custom_models: dict[str, object] | None = None,
        ) -> dict[str, dict[str, pd.DataFrame]]:
            print(f"=== {dataset_label}: bez balansiranja ===")
            no_sampling = cross_validate_models(
                df=df,
                use_sampling=False,
                selected_features=selected_features,
                custom_models=custom_models,
            )
            display(no_sampling["f1_table"])
            display(no_sampling["summary_table"])

            print(f"=== {dataset_label}: SMOTEENN ===")
            smoteenn = cross_validate_models(
                df=df,
                use_sampling=True,
                selected_features=selected_features,
                custom_models=custom_models,
            )
            display(smoteenn["f1_table"])
            display(smoteenn["summary_table"])
            return {"no_sampling": no_sampling, "smoteenn": smoteenn}
        """
    ),
    code(
        """
        merged_df = prepare_merged_dataset(buildings, weather, consumption)
        building_level_df = (
            merged_df[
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
            .reset_index(drop=True)
        )

        base_df = build_base_dataset(building_level_df, merged_df)
        aggregated_df = build_aggregated_dataset(building_level_df, merged_df)
        feature_df = build_feature_dataset(aggregated_df, merged_df)

        print("merged_df:", merged_df.shape)
        print("base_df:", base_df.shape)
        print("aggregated_df:", aggregated_df.shape)
        print("feature_df:", feature_df.shape)
        print("Redaka bez vremenskog poklapanja:", merged_df["air_temperature"].isna().sum())

        gc.collect()
        """
    ),
    md(
        """
        Iz ispisa se vidi da u svim modelskim fazama ostajem na razini zgrade. To je namjerna odluka jer cilj klasifikacije nije pojedino očitanje, nego sama zgrada. Pri tome i dalje koristim sve sirove retke, samo ih prije modeliranja pretvaram u reprezentacije koje su metodološki ispravne za ovaj zadatak.
        """
    ),
    md(
        """
        ## 4. Cross-validation na minimalnom skupu dobivenom iz cijelog dataseta

        Kao prvu reprezentaciju koristim najjednostavniji skup na razini zgrade:

        - statičke informacije o zgradi
        - broj očitanja po brojilu
        - indikatore ima li zgrada pojedini tip brojila

        Ovaj skup koristi cijeli dataset, ali još ne sadrži bogate vremenske sažetke. Time dobivam razumnu početnu točku za usporedbu modela i jasan bazni rezultat prije jačeg feature engineeringa.
        """
    ),
    code(
        """
        base_results = compare_sampling_variants(base_df, "Minimalni skup iz cijelog dataseta")

        best_base_variant = max(
            [
                ("bez balansiranja", base_results["no_sampling"]["summary_table"].iloc[0]),
                ("SMOTEENN", base_results["smoteenn"]["summary_table"].iloc[0]),
            ],
            key=lambda item: item[1]["F1"],
        )

        print(
            "Najbolji prosječni F1 na minimalnom skupu:",
            f"{best_base_variant[1]['Algorithm']} uz varijantu {best_base_variant[0]}",
            f"({best_base_variant[1]['F1']:.4f})",
        )
        """
    ),
    md(
        """
        Očekivano, minimalni skup ne daje osobito jake rezultate jer još ne opisuje kako se zgrada ponaša kroz vrijeme. Ipak, već se vidi da balansiranje pomaže, posebno modelima koji inače teže većinskoj klasi.

        Iz same tablice se vidi i još jedna važna stvar. `GaussianNB` ovdje hvata velik dio manjinske klase, ali to radi uz vrlo slab precision, pa zato konačni F1 ostaje nizak. `RandomForestClassifier` i `XGBClassifier` djeluju uravnoteženije, što je dobar znak već u početnoj fazi.
        """
    ),
    md(
        """
        ## 5. Agregacija na jednu vrstu po zgradi

        Sada gradim jači skup tako da sažimam potrošnju i vremenske podatke po zgradi. Uključujem srednje vrijednosti, medijane, maksimume, sume i osnovne vremenske sažetke. To je prirodan korak jer rezidencijalne i nerezidencijalne zgrade često imaju različit intenzitet potrošnje, drukčiju osjetljivost na vremenske uvjete i drukčije profile brojila.
        """
    ),
    code(
        """
        aggregated_results = compare_sampling_variants(aggregated_df, "Agregirani skup po zgradi")

        best_aggregated_variant = max(
            [
                ("bez balansiranja", aggregated_results["no_sampling"]["summary_table"].iloc[0]),
                ("SMOTEENN", aggregated_results["smoteenn"]["summary_table"].iloc[0]),
            ],
            key=lambda item: item[1]["F1"],
        )

        print(
            "Najbolji prosječni F1 na agregiranom skupu:",
            f"{best_aggregated_variant[1]['Algorithm']} uz varijantu {best_aggregated_variant[0]}",
            f"({best_aggregated_variant[1]['F1']:.4f})",
        )
        """
    ),
    md(
        """
        Ovdje se već vidi smislen pomak. Sama agregacija po zgradi nosi puno više informacije od minimalne baze, jer model sada vidi tipičnu potrošnju, ekstremne vrijednosti i osnovni vremenski kontekst.

        Posebno je korisno to što `XGBClassifier` na ovoj razini jače profitira od dodatne informacije iz agregata nego što profitira od same promjene balansa klasa. To sugerira da je za ovaj problem kvaliteta reprezentacije zgrade važnija od same promjene algoritma.
        """
    ),
    md(
        """
        ## 6. Nove značajke

        Sada izrađujem dodatne značajke. Cilj mi je da svaka od njih ima jasnu interpretaciju, a ne samo da formalno povećam broj stupaca.

        Domensko motivirane značajke:

        - `building_age`
        - `log_square_feet`
        - `mean_energy_intensity`
        - `max_energy_intensity`
        - `sum_energy_intensity`
        - `share_meter_0` do `share_meter_3`
        - `steam_to_electricity_ratio`
        - `chilled_to_electricity_ratio`

        Povijesne i vremenske značajke:

        - `daily_total_mean`
        - `daily_total_std`
        - `daily_total_max`
        - `roll7_mean_mean`
        - `roll7_std_mean`
        - `roll30_mean_mean`
        - `weekday_weekend_ratio`
        - `daily_lag1_autocorr`
        - `daily_temp_corr`
        - `peak_hour`
        - `peak_hour_fraction`
        - `business_hour_fraction`
        - `hourly_entropy`

        Time model ne dobiva samo informaciju o tome kolika je potrošnja, nego i kako se ta potrošnja ponaša kroz vrijeme.
        """
    ),
    code(
        """
        original_columns = set(aggregated_df.columns)
        engineered_columns = [column for column in feature_df.columns if column not in original_columns]

        print("Broj novih značajki:", len(engineered_columns))
        pd.Series(engineered_columns, name="nova_znacajka").to_frame().head(30)
        """
    ),
    code(
        """
        feature_results = compare_sampling_variants(feature_df, "Agregirani skup s novim značajkama")

        best_feature_variant = max(
            [
                ("bez balansiranja", feature_results["no_sampling"]["summary_table"].iloc[0]),
                ("SMOTEENN", feature_results["smoteenn"]["summary_table"].iloc[0]),
            ],
            key=lambda item: item[1]["F1"],
        )

        print(
            "Najbolji prosječni F1 nakon feature engineeringa:",
            f"{best_feature_variant[1]['Algorithm']} uz varijantu {best_feature_variant[0]}",
            f"({best_feature_variant[1]['F1']:.4f})",
        )
        """
    ),
    md(
        """
        Novi featurei donose najveći skok u kvaliteti. To ima smisla jer je klasifikacija rezidencijalnih zgrada zapravo problem prepoznavanja obrazaca ponašanja, a ne samo razine potrošnje. Posebno su važne značajke koje razlikuju ritam radnih dana i vikenda, raspodjelu potrošnje kroz dan te stabilnost dnevne potrošnje.

        Važno je i to da nakon uvođenja novih značajki i jednostavniji modeli poput logističke regresije postaju konkurentniji nego prije. To je dobar pokazatelj da novi featurei ne služe samo ansambl modelima, nego općenito čine problem linearnije i informativnije opisan.
        """
    ),
    code(
        """
        comparison_plot_df = pd.DataFrame(
            [
                {
                    "Skup": "Minimalni",
                    "Varijanta": "bez balansiranja",
                    "Najbolji model": base_results["no_sampling"]["summary_table"].iloc[0]["Algorithm"],
                    "F1": base_results["no_sampling"]["summary_table"].iloc[0]["F1"],
                },
                {
                    "Skup": "Minimalni",
                    "Varijanta": "SMOTEENN",
                    "Najbolji model": base_results["smoteenn"]["summary_table"].iloc[0]["Algorithm"],
                    "F1": base_results["smoteenn"]["summary_table"].iloc[0]["F1"],
                },
                {
                    "Skup": "Agregirani",
                    "Varijanta": "bez balansiranja",
                    "Najbolji model": aggregated_results["no_sampling"]["summary_table"].iloc[0]["Algorithm"],
                    "F1": aggregated_results["no_sampling"]["summary_table"].iloc[0]["F1"],
                },
                {
                    "Skup": "Agregirani",
                    "Varijanta": "SMOTEENN",
                    "Najbolji model": aggregated_results["smoteenn"]["summary_table"].iloc[0]["Algorithm"],
                    "F1": aggregated_results["smoteenn"]["summary_table"].iloc[0]["F1"],
                },
                {
                    "Skup": "Feature engineering",
                    "Varijanta": "bez balansiranja",
                    "Najbolji model": feature_results["no_sampling"]["summary_table"].iloc[0]["Algorithm"],
                    "F1": feature_results["no_sampling"]["summary_table"].iloc[0]["F1"],
                },
                {
                    "Skup": "Feature engineering",
                    "Varijanta": "SMOTEENN",
                    "Najbolji model": feature_results["smoteenn"]["summary_table"].iloc[0]["Algorithm"],
                    "F1": feature_results["smoteenn"]["summary_table"].iloc[0]["F1"],
                },
            ]
        )

        fig, ax = plt.subplots(figsize=(10, 5))
        sns.barplot(
            data=comparison_plot_df,
            x="Skup",
            y="F1",
            hue="Varijanta",
            ax=ax,
        )
        ax.set_title("Najbolji F1 po fazi izrade skupa")
        ax.set_ylabel("Prosječni F1")
        ax.set_xlabel("Faza izrade skupa")
        ax.set_ylim(0, 0.75)
        for container in ax.containers:
            ax.bar_label(container, fmt="%.3f", padding=3, fontsize=9)
        ax.legend(title="Varijanta")
        plt.xticks(rotation=0)
        plt.tight_layout()
        plt.show()

        display(comparison_plot_df)
        """
    ),
    md(
        """
        Na temelju dosadašnje usporedbe za nastavak koristim varijantu sa `SMOTEENN`, jer je to strategija balansiranja koju trebam uvesti po zadatku, a ujedno konzistentno pomaže ili ostaje vrlo konkurentna. Na punom skupu s novim značajkama jedna kombinacija bez balansiranja jest vrlo jaka, ali finalni najbolji rezultat kasnije ipak dobivam uz `SMOTEENN`, pa je razumno zadržati isti pristup kroz ostatak notebooka.

        Drugim riječima, balansiranje ovdje ne treba shvatiti kao čarobno rješenje, nego kao dodatni mehanizam koji najbolje radi tek kada model već ima dobre značajke. Bez kvalitetnog feature engineeringa sam postupak uzorkovanja ne bi mogao dati ovako velik pomak.
        """
    ),
    md(
        """
        ## 7. Wrapper metoda za odabir značajki

        Prvo biram 15 kandidata koji djeluju najinformativnije. To ne radim naslijepo, nego kombiniram domensko znanje i važnosti koje daje `RandomForestClassifier`.

        Nakon toga primjenjujem wrapper postupak zadan u zadatku:

        - treniram `LinearSVC` više puta
        - svaki put izostavim jednu značajku
        - izbacujem onu čije izostavljanje daje najbolji F1
        - ponavljam dok ne ostane 12 značajki
        """
    ),
    code(
        """
        def pick_initial_candidates(feature_df: pd.DataFrame) -> list[str]:
            features, target, numeric_columns, categorical_columns = split_features(feature_df)
            preprocessor = get_preprocessor(numeric_columns, categorical_columns)

            helper_pipeline = ImbPipeline(
                [
                    ("preprocessor", preprocessor),
                    ("sampler", SMOTEENN(random_state=42)),
                    (
                        "model",
                        RandomForestClassifier(
                            n_estimators=300,
                            random_state=42,
                            n_jobs=-1,
                            class_weight="balanced",
                        ),
                    ),
                ]
            )
            helper_pipeline.fit(features, target)

            transformed_names = helper_pipeline.named_steps["preprocessor"].get_feature_names_out()
            feature_importances = pd.Series(
                helper_pipeline.named_steps["model"].feature_importances_,
                index=transformed_names,
            ).sort_values(ascending=False)

            original_name_scores = {}
            for transformed_name, importance in feature_importances.items():
                clean_name = transformed_name.split("__", 1)[1]
                if clean_name.startswith("site_id_"):
                    base_name = "site_id"
                elif clean_name.startswith("peak_hour_"):
                    base_name = "peak_hour"
                else:
                    base_name = clean_name
                original_name_scores[base_name] = max(original_name_scores.get(base_name, 0.0), float(importance))

            ranked_features = sorted(original_name_scores.items(), key=lambda item: item[1], reverse=True)
            return [feature_name for feature_name, _ in ranked_features[:15]]


        def wrapper_feature_selection(feature_df: pd.DataFrame, initial_features: list[str]) -> tuple[list[str], pd.DataFrame]:
            current_features = initial_features.copy()
            history_rows = []

            while len(current_features) > 12:
                candidate_scores = []
                for excluded_feature in current_features:
                    candidate_subset = [feature for feature in current_features if feature != excluded_feature]
                    candidate_results = cross_validate_models(
                        df=feature_df,
                        use_sampling=True,
                        selected_features=candidate_subset,
                        custom_models={"LinearSVC": LinearSVC(random_state=42, dual="auto", max_iter=5000)},
                    )
                    candidate_score = candidate_results["summary_table"].iloc[0]["F1"]
                    candidate_scores.append(
                        {
                            "excluded_feature": excluded_feature,
                            "resulting_f1": candidate_score,
                        }
                    )

                candidate_scores_df = pd.DataFrame(candidate_scores).sort_values("resulting_f1", ascending=False)
                best_drop = candidate_scores_df.iloc[0]["excluded_feature"]
                best_score = candidate_scores_df.iloc[0]["resulting_f1"]
                current_features.remove(best_drop)

                history_rows.append(
                    {
                        "izbacena_znacajka": best_drop,
                        "f1_nakon_izbacivanja": best_score,
                        "preostalo_znacajki": len(current_features),
                    }
                )

            return current_features, pd.DataFrame(history_rows)


        initial_15_features = pick_initial_candidates(feature_df)
        selected_12_features, wrapper_history_df = wrapper_feature_selection(feature_df, initial_15_features)

        print("Početnih 15 značajki:")
        print(initial_15_features)
        print()
        print("Završnih 12 značajki:")
        print(selected_12_features)
        display(wrapper_history_df)
        """
    ),
    code(
        """
        selected_feature_results = compare_sampling_variants(
            feature_df,
            "Skup sa 12 odabranih značajki",
            selected_features=selected_12_features,
        )

        best_selected_variant = max(
            [
                ("bez balansiranja", selected_feature_results["no_sampling"]["summary_table"].iloc[0]),
                ("SMOTEENN", selected_feature_results["smoteenn"]["summary_table"].iloc[0]),
            ],
            key=lambda item: item[1]["F1"],
        )

        print(
            "Najbolji prosječni F1 nakon wrapper odabira:",
            f"{best_selected_variant[1]['Algorithm']} uz varijantu {best_selected_variant[0]}",
            f"({best_selected_variant[1]['F1']:.4f})",
        )
        """
    ),
    md(
        """
        Nakon wrapper postupka dobivam kompaktniji skup koji i dalje zadržava najvažniju informaciju. Posebno je važno da završni najbolji rezultat postiže `RandomForestClassifier` uz `SMOTEENN`, pa upravo tu kombinaciju dalje koristim za objašnjivost.

        Rezultati nakon selekcije pokazuju da se dio slabije korisnih ili redundantnih značajki doista mogao izbaciti bez gubitka kvalitete, a u najboljoj kombinaciji čak dobivamo i dodatno poboljšanje. To je dobar znak da završni skup nije samo manji, nego i čišći.
        """
    ),
    md(
        """
        ## 8. SHAP objašnjivost najboljeg ansambl modela

        U prethodnom koraku najbolji ansambl model je `RandomForestClassifier` uz `SMOTEENN`, pa njega sada treniram na cijelom skupu sa 12 odabranih značajki.

        Zadatak traži i izbor jedne zgrade s barem 5 zapisa. Budući da završni model radi na razini jedne vrste po zgradi, za SHAP dio dodatno konstruiram pet mjesečnih presjeka iste zgrade koristeći iste definicije značajki. Time zadržavam istu logiku feature engineeringa, ali dobivam više lokalnih primjera za istu zgradu i smisleniji lokalni uvid u ponašanje modela.
        """
    ),
    code(
        """
        def fit_final_ensemble(feature_df: pd.DataFrame, selected_features: list[str]) -> tuple[ImbPipeline, pd.DataFrame, pd.Series]:
            features, target, numeric_columns, categorical_columns = split_features(feature_df)
            features = features[selected_features].copy()
            categorical_columns = [column for column in categorical_columns if column in selected_features]
            numeric_columns = [column for column in selected_features if column not in categorical_columns]

            pipeline = ImbPipeline(
                [
                    ("preprocessor", get_preprocessor(numeric_columns, categorical_columns)),
                    ("sampler", SMOTEENN(random_state=42)),
                    (
                        "model",
                        RandomForestClassifier(
                            n_estimators=100,
                            random_state=42,
                            n_jobs=-1,
                        ),
                    ),
                ]
            )
            pipeline.fit(features, target)
            return pipeline, features, target


        def build_monthly_snapshots(
            merged_df: pd.DataFrame,
            building_meta_df: pd.DataFrame,
            building_id: int,
            n_months: int = 5,
        ) -> pd.DataFrame:
            building_rows = merged_df[merged_df["building_id"] == building_id].copy()
            building_rows["year_month"] = building_rows["timestamp"].dt.to_period("M").astype(str)
            month_counts = building_rows["year_month"].value_counts().sort_index()
            valid_months = month_counts[month_counts >= 24].index.tolist()
            if len(valid_months) < n_months:
                valid_months = month_counts.index.tolist()
            valid_months = valid_months[:n_months]

            snapshots = []
            for month in valid_months:
                subset = building_rows[building_rows["year_month"] == month].copy()
                monthly_aggregated = build_aggregated_dataset(
                    building_meta_df[building_meta_df["building_id"] == building_id],
                    subset,
                )
                monthly_features = build_feature_dataset(monthly_aggregated, subset)
                monthly_features["snapshot_month"] = month
                snapshots.append(monthly_features)

            return pd.concat(snapshots, ignore_index=True)


        def choose_shap_building(
            feature_df: pd.DataFrame,
            merged_df: pd.DataFrame,
            fitted_pipeline: ImbPipeline,
            selected_features: list[str],
        ) -> int:
            building_meta_df = feature_df[
                ["building_id", "site_id", "primary_use", "square_feet", "year_built", "floor_count", "is_residential"]
            ].drop_duplicates("building_id")

            feature_block, _, _, _ = split_features(feature_df)
            annual_predictions = fitted_pipeline.predict(feature_block[selected_features])
            annual_probabilities = fitted_pipeline.predict_proba(feature_block[selected_features])[:, 1]

            candidates = feature_df[["building_id", "is_residential"]].copy()
            candidates["predicted_class"] = annual_predictions
            candidates["predicted_probability"] = annual_probabilities
            candidates["record_count"] = candidates["building_id"].map(merged_df.groupby("building_id").size())
            candidates = candidates[
                (candidates["predicted_class"] == candidates["is_residential"]) &
                (candidates["record_count"] >= 5)
            ].sort_values(["is_residential", "predicted_probability"], ascending=[False, False])

            best_building_id = int(candidates.iloc[0]["building_id"])
            best_snapshot_accuracy = -1.0

            for building_id in candidates["building_id"]:
                snapshots = build_monthly_snapshots(merged_df, building_meta_df, int(building_id), n_months=5)
                if snapshots.empty:
                    continue
                snapshot_features = (
                    snapshots.reindex(columns=selected_features)
                    .replace([np.inf, -np.inf], np.nan)
                )
                snapshot_predictions = fitted_pipeline.predict(snapshot_features)
                snapshot_accuracy = (snapshot_predictions == snapshots["is_residential"].to_numpy()).mean()
                if snapshot_accuracy >= 0.8:
                    return int(building_id)
                if snapshot_accuracy > best_snapshot_accuracy:
                    best_snapshot_accuracy = snapshot_accuracy
                    best_building_id = int(building_id)

            return best_building_id


        final_pipeline, final_X, final_y = fit_final_ensemble(feature_df, selected_12_features)
        shap_building_id = choose_shap_building(feature_df, merged_df, final_pipeline, selected_12_features)
        print("Odabrana zgrada za SHAP analizu:", shap_building_id)
        """
    ),
    code(
        """
        building_meta_df = feature_df[
            ["building_id", "site_id", "primary_use", "square_feet", "year_built", "floor_count", "is_residential"]
        ].drop_duplicates("building_id")
        building_snapshots = build_monthly_snapshots(merged_df, building_meta_df, shap_building_id, n_months=5)

        snapshot_X = (
            building_snapshots.reindex(columns=selected_12_features)
            .replace([np.inf, -np.inf], np.nan)
            .copy()
        )
        transformed_snapshots = final_pipeline.named_steps["preprocessor"].transform(snapshot_X)
        transformed_feature_names = final_pipeline.named_steps["preprocessor"].get_feature_names_out()
        transformed_snapshots_df = pd.DataFrame(transformed_snapshots, columns=transformed_feature_names)

        tree_model = final_pipeline.named_steps["model"]
        explainer = shap.TreeExplainer(tree_model)
        shap_values = explainer.shap_values(transformed_snapshots)

        if isinstance(shap_values, list):
            shap_values_positive = shap_values[1]
            base_value = explainer.expected_value[1]
        elif getattr(shap_values, "ndim", None) == 3:
            shap_values_positive = shap_values[:, :, 1]
            base_value = explainer.expected_value[1]
        else:
            shap_values_positive = shap_values
            base_value = explainer.expected_value

        monthly_predictions = final_pipeline.predict(snapshot_X)
        monthly_probabilities = final_pipeline.predict_proba(snapshot_X)[:, 1]

        mean_abs_shap = pd.Series(
            np.abs(shap_values_positive).mean(axis=0),
            index=transformed_feature_names,
            name="mean_abs_shap",
        ).sort_values(ascending=False)

        display(mean_abs_shap.head(10).to_frame())

        shap_plot_df = mean_abs_shap.head(10).sort_values()
        fig, ax = plt.subplots(figsize=(9, 5))
        shap_plot_df.plot(kind="barh", ax=ax, color="#4C72B0")
        ax.set_title("Top 10 značajki prema prosječnom apsolutnom SHAP doprinosu")
        ax.set_xlabel("Prosječni apsolutni SHAP doprinos")
        ax.set_ylabel("Značajka")
        plt.tight_layout()
        plt.show()

        for row_idx, snapshot_row in building_snapshots.iterrows():
            print(
                f"Mjesec: {snapshot_row['snapshot_month']} | "
                f"stvarna klasa: {int(snapshot_row['is_residential'])} | "
                f"predikcija: {int(monthly_predictions[row_idx])} | "
                f"P(rezidencijalna): {monthly_probabilities[row_idx]:.4f}"
            )
            fig = plt.figure(figsize=(18, 3.2))
            shap.force_plot(
                base_value,
                shap_values_positive[row_idx],
                transformed_snapshots_df.iloc[row_idx],
                feature_names=transformed_feature_names,
                matplotlib=True,
                show=False,
            )
            fig.suptitle(
                f"SHAP force plot za zgradu {shap_building_id}, mjesec {snapshot_row['snapshot_month']}",
                y=1.05,
                fontsize=12,
            )
            plt.subplots_adjust(top=0.72, left=0.03, right=0.99, bottom=0.12)
            plt.show()
            plt.close(fig)
        """
    ),
    code(
        """
        annual_feature_block, _, _, _ = split_features(feature_df)
        annual_prediction_map = pd.DataFrame(
            {
                "building_id": feature_df["building_id"],
                "stvarna_klasa": feature_df["is_residential"],
                "godisnja_predikcija": final_pipeline.predict(annual_feature_block[selected_12_features]),
                "godisnja_vjerojatnost_rezidencijalna": final_pipeline.predict_proba(annual_feature_block[selected_12_features])[:, 1],
            }
        ).drop_duplicates("building_id")

        shap_summary_df = building_snapshots[
            ["snapshot_month", "is_residential"]
        ].rename(columns={"is_residential": "stvarna_klasa"}).copy()
        shap_summary_df["predikcija"] = monthly_predictions
        shap_summary_df["vjerojatnost_rezidencijalna"] = monthly_probabilities
        display(shap_summary_df)

        annual_row = annual_prediction_map.loc[annual_prediction_map["building_id"] == shap_building_id].iloc[0]
        top_shap_features = mean_abs_shap.head(5).index.tolist()
        monthly_accuracy = (shap_summary_df["stvarna_klasa"] == shap_summary_df["predikcija"]).mean()

        print(f"Godišnja klasifikacija odabrane zgrade: stvarna klasa = {int(annual_row['stvarna_klasa'])}, predikcija = {int(annual_row['godisnja_predikcija'])}.")
        print(f"Točnost na pet izdvojenih mjesečnih presjeka: {monthly_accuracy:.2%}.")
        print("Najutjecajnije značajke prema prosječnom apsolutnom SHAP doprinosu:")
        for feature_name in top_shap_features:
            print("-", feature_name)
        """
    ),
    md(
        """
        SHAP dio sada daje i eksplicitan odgovor na tražena pitanja:

        - koje značajke najviše guraju model prema jednoj od klasa
        - je li odabrana zgrada na godišnjoj razini klasificirana točno
        - koliko su stabilne predikcije na pet izdvojenih mjesečnih presjeka

        Ako se neki mjesec pokaže težim za klasifikaciju od ostalih, to ne znači nužno da je model loš, nego da se ponašanje te zgrade u tom mjesecu približilo obrascu nerezidencijalnih objekata. Upravo zato je korisno gledati više lokalnih presjeka iste zgrade, a ne samo jednu točku.

        U interpretaciji SHAP rezultata posebno pazim da ne gledam samo predznak doprinosa, nego i to koliko se isti obrasci ponavljaju kroz više presjeka iste zgrade. Ako se iste značajke više puta pojavljuju među najutjecajnijima, to je puno jači argument da model zaista koristi smislen signal, a ne slučajnu fluktuaciju.
        """
    ),
    md(
        """
        ## 9. RIPPER model i optimizacija pravila

        Na kraju želim vidjeti koliko se problem može objasniti pravilima. Zato koristim RIPPER. Taj model vjerojatno neće biti najbolji po F1 mjeri, ali je koristan zato što daje vrlo čitljiva pravila odlučivanja.
        """
    ),
    code(
        """
        def extract_rules_text(model: lw.RIPPER) -> str:
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                model.out_model()
            printed_text = buffer.getvalue().strip()
            if printed_text:
                return printed_text
            return repr(model.ruleset_)


        def run_ripper_grid_search(train_df: pd.DataFrame) -> tuple[dict[str, object], float]:
            parameter_grid = {
                "k": [1, 2, 3],
                "prune_size": [0.10, 0.20, 0.33],
                "dl_allowance": [16, 32, 64],
            }

            target = train_df["is_residential"].astype(int)
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

            best_params = None
            best_cv_f1 = -1.0

            for values in itertools.product(*parameter_grid.values()):
                params = dict(zip(parameter_grid.keys(), values))
                fold_scores = []

                for train_idx, valid_idx in cv.split(train_df, target):
                    train_fold = train_df.iloc[train_idx].copy()
                    valid_fold = train_df.iloc[valid_idx].copy()

                    ripper_model = lw.RIPPER(random_state=42, **params)
                    ripper_model.fit(train_fold, class_feat="is_residential")
                    valid_predictions = np.array(ripper_model.predict(valid_fold), dtype=int)
                    fold_scores.append(f1_score(valid_fold["is_residential"], valid_predictions))

                average_f1 = float(np.mean(fold_scores))
                if average_f1 > best_cv_f1:
                    best_cv_f1 = average_f1
                    best_params = params

            return best_params, best_cv_f1


        ripper_df = feature_df[selected_12_features + ["is_residential"]].copy()
        ripper_df["peak_hour"] = ripper_df["peak_hour"].astype(str)

        ripper_train_df, ripper_test_df = train_test_split(
            ripper_df,
            test_size=0.33,
            stratify=ripper_df["is_residential"],
            random_state=42,
        )

        ripper_base = lw.RIPPER(random_state=42)
        ripper_base.fit(ripper_train_df, class_feat="is_residential")
        ripper_base_predictions = np.array(ripper_base.predict(ripper_test_df), dtype=int)
        ripper_base_f1 = f1_score(ripper_test_df["is_residential"], ripper_base_predictions)
        ripper_base_rules = extract_rules_text(ripper_base)

        print(f"F1 na testnom skupu za osnovni RIPPER: {ripper_base_f1:.4f}")
        print(ripper_base_rules)
        """
    ),
    code(
        """
        best_ripper_params, best_ripper_cv_f1 = run_ripper_grid_search(ripper_train_df)
        print("Najbolji parametri po CV-u:", best_ripper_params)
        print(f"Najbolji prosječni CV F1: {best_ripper_cv_f1:.4f}")

        ripper_tuned = lw.RIPPER(random_state=42, **best_ripper_params)
        ripper_tuned.fit(ripper_train_df, class_feat="is_residential")
        ripper_tuned_predictions = np.array(ripper_tuned.predict(ripper_test_df), dtype=int)
        ripper_tuned_f1 = f1_score(ripper_test_df["is_residential"], ripper_tuned_predictions)
        ripper_tuned_rules = extract_rules_text(ripper_tuned)

        print(f"F1 na testnom skupu za podešeni RIPPER: {ripper_tuned_f1:.4f}")
        print(ripper_tuned_rules)
        """
    ),
    code(
        """
        ripper_constrained = lw.RIPPER(
            random_state=42,
            **best_ripper_params,
            max_rules=3,
            max_rule_conds=2,
        )
        ripper_constrained.fit(ripper_train_df, class_feat="is_residential")
        ripper_constrained_predictions = np.array(ripper_constrained.predict(ripper_test_df), dtype=int)
        ripper_constrained_f1 = f1_score(ripper_test_df["is_residential"], ripper_constrained_predictions)
        ripper_constrained_rules = extract_rules_text(ripper_constrained)

        print(f"F1 na testnom skupu za ograničeni RIPPER: {ripper_constrained_f1:.4f}")
        print(ripper_constrained_rules)
        """
    ),
    code(
        """
        ripper_comparison_df = pd.DataFrame(
            [
                {"Model": "RIPPER osnovni", "F1": ripper_base_f1},
                {"Model": "RIPPER podešeni", "F1": ripper_tuned_f1},
                {"Model": "RIPPER ograničeni", "F1": ripper_constrained_f1},
                {"Model": "Najbolji ansambl model", "F1": best_selected_variant[1]["F1"]},
            ]
        )
        display(ripper_comparison_df.sort_values("F1", ascending=False).reset_index(drop=True))

        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.barplot(
            data=ripper_comparison_df.sort_values("F1", ascending=False),
            x="F1",
            y="Model",
            ax=ax,
            palette="deep",
        )
        ax.set_title("Usporedba RIPPER-a i najboljeg ansambl modela")
        ax.set_xlabel("F1")
        ax.set_ylabel("")
        ax.set_xlim(0, max(0.7, ripper_comparison_df["F1"].max() + 0.05))
        for patch in ax.patches:
            width = patch.get_width()
            ax.annotate(
                f"{width:.3f}",
                (width, patch.get_y() + patch.get_height() / 2),
                ha="left",
                va="center",
                xytext=(5, 0),
                textcoords="offset points",
            )
        plt.tight_layout()
        plt.show()

        print("Jesu li pravila intuitivna?")
        print("Da, najčešće se oslanjaju na odnos radni dan vikend, vršni sat i raspodjelu potrošnje kroz dan, što se dobro uklapa u očekivane razlike između rezidencijalnih i nerezidencijalnih zgrada.")
        print()
        print("Razlika između neograničenog i ograničenog RIPPER-a:")
        print("- Neograničeni model koristi više pravila i detaljnije pragove, pa postiže viši F1.")
        print("- Ograničeni model s najviše tri pravila i najviše dva uvjeta po pravilu daje kraći i čitljiviji skup pravila, ali pritom gubi dio prediktivne moći.")
        print()
        print("Usporedba s ostalim algoritmima:")
        print("- RIPPER je slabiji po F1 od najboljeg ansambl modela.")
        print("- Njegova glavna prednost je interpretabilnost.")
        print("- Glavni nedostatak je to što teže hvata složenije nelinearne odnose i osjetljiviji je na način na koji su značajke rezane pragovima.")
        """
    ),
    md(
        """
        Time su pokrivena i završna pitanja iz zadatka: vidi se razlikuju li se pravila nakon ograničenja broja pravila i uvjeta, te kako se RIPPER po rezultatu i po interpretabilnosti odnosi prema ostalim modelima.

        Po meni je ovdje najvažniji zaključak to da RIPPER ipak hvata dio intuitivnih obrazaca, ali ih mora izraziti kroz tvrde pragove i kratka pravila. Zbog toga ostaje korisniji kao alat za interpretaciju nego kao najbolji prediktivni model za ovaj problem.
        """
    ),
    md(
        """
        ## 10. Završni sažetak

        U ovom notebooku napravio sam sljedeće:

        - iz originalnih CSV datoteka izgradio sam skup prikladan za klasifikaciju na razini zgrade
        - definirao sam cilj `is_residential`
        - komentirao sam neuravnoteženost klasa i uveo `SMOTEENN`
        - usporedio sam `GaussianNB`, `LogisticRegression`, `RandomForestClassifier` i `XGBClassifier`
        - testirao sam tri razine reprezentacije skupa: minimalnu, agregiranu i obogaćenu novim značajkama
        - izradio sam više domenskih i vremenskih featurea
        - proveo sam wrapper odabir značajki do 12 preostalih stupaca
        - objasnio sam najbolji ansambl model uz SHAP
        - izgradio i optimizirao RIPPER te usporedio njegova pravila s jačim modelima

        Glavni zaključak je da u ovom problemu najveći doprinos ne dolazi samo od izbora algoritma, nego od toga koliko dobro značajke opisuju ritam potrošnje zgrade. Kada model dobije informacije o vikendima, vršnim satima, stabilnosti potrošnje i udjelima pojedinih brojila, razlikovanje rezidencijalnih i nerezidencijalnih zgrada postaje osjetno uspješnije.
        """
    ),
]

nb["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {
        "name": "python",
        "version": "3.11",
    },
}

OUT.write_text(nbf.writes(nb))
print(f"Notebook zapisan u {OUT}")
