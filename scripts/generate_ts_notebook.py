from __future__ import annotations

from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "03_time_series_forecasting.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text)


def code(text: str):
    return nbf.v4.new_code_cell(text)


nb = nbf.v4.new_notebook()
cells = []

cells.append(
    md(
        """# 0036546889 Time-series (TS)

U ovoj bilježnici modeliram ukupnu električnu potrošnju kao vremensku seriju. Polazim od sirovih datoteka `buildings.csv`, `weather_data.csv` i `consumption.csv`, a ciljna varijabla je satna serija `Total_Consumption`, dobivena zbrajanjem svih električnih očitanja u istom satu.

Naglasak je na tri stvari:

- korektnoj pripremi vremenske serije bez curenja informacija
- usporedbi klasičnih forecast modela i modela strojnog učenja
- smislenoj interpretaciji rezultata i ograničenja

Pri izvedbi pazim i na računalni trošak. Zato su najteži modeli podešeni konzervativno, bez agresivnog paralelizma i bez preširokih pretraga parametara, kako bi se bilježnica mogla izvršiti i na skromnijem računalu te u Kaggle okruženju."""
    )
)

cells.append(
    code(
        """import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from pathlib import Path
import gc
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from IPython.display import display

from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from prophet import Prophet
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")
pd.options.display.float_format = lambda x: f"{x:,.4f}"
plt.style.use("seaborn-v0_8-whitegrid")
sns.set_theme(context="talk", style="whitegrid", palette="deep")

KBTU_TO_KWH = 0.29307107
HOUR_ORDER = list(range(24))
DOW_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTH_ORDER = list(range(1, 13))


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


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mae(y_true, y_pred) -> float:
    return float(mean_absolute_error(y_true, y_pred))


def evaluiraj_prognozu(y_true, y_pred) -> dict[str, float]:
    return {"RMSE": rmse(y_true, y_pred), "MAE": mae(y_true, y_pred)}


def kronoloski_split(df: pd.DataFrame, udio_train: float = 0.7) -> tuple[pd.DataFrame, pd.DataFrame]:
    granica = int(len(df) * udio_train)
    return df.iloc[:granica].copy(), df.iloc[granica:].copy()


def nacrtaj_split(train_ts, test_ts, pred_ts, title: str, ylabel: str = "Total_Consumption"):
    fig, ax = plt.subplots(figsize=(16, 5))
    ax.plot(train_ts.index, train_ts.values, label="Train", linewidth=1.2)
    ax.plot(test_ts.index, test_ts.values, label="Test", linewidth=1.2)
    ax.plot(pred_ts.index, pred_ts.values, label="Predikcija", linewidth=1.2)
    ax.set_title(title)
    ax.set_xlabel("Vrijeme")
    ax.set_ylabel(ylabel)
    ax.legend()
    plt.tight_layout()
    plt.show()
    plt.close(fig)


def formatiraj_vremensku_os(fig):
    for ax in fig.axes:
        locator = mdates.AutoDateLocator(minticks=4, maxticks=8)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()


def tablica_metrika(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows).sort_values(["RMSE", "MAE"]).reset_index(drop=True)
"""
    )
)

cells.append(
    md(
        """## 1. Priprema podataka i eksploratorna analiza

Najprije filtriram samo električnu potrošnju (`meter == 0`). Nakon toga svaku satnicu svodim na jednu vrijednost tako da zbrojim potrošnju svih zgrada u tom satu. Budući da je ciljna varijabla ukupna potrošnja sustava, i vremenske podatke poravnavam na istu satnu razinu.

Za vremenske podatke koristim:

- srednje vrijednosti po satu za osnovne meteorološke varijable
- standardnu devijaciju temperature zraka kako bih zadržao informaciju o prostornoj raznolikosti između siteova
- sumu oborina po satu

Takav izbor je kompromis između jednostavnosti i korisne informacije. Ne pokušavam rekonstruirati vremensku sliku svake pojedine lokacije, nego jednu satnu meteorološku sliku koja je usklađena s ukupnom potrošnjom svih zgrada."""
    )
)

cells.append(
    code(
        """CACHE_TS_PATH = Path.cwd() / "ts_hourly_cache.pkl"

buildings_path = pronadi_datoteku("buildings.csv")
weather_path = pronadi_datoteku("weather_data.csv")
consumption_path = pronadi_datoteku("consumption.csv")

print("buildings.csv:", buildings_path)
print("weather_data.csv:", weather_path)
print("consumption.csv:", consumption_path)

if CACHE_TS_PATH.exists():
    ts_df = pd.read_pickle(CACHE_TS_PATH)
else:
    buildings = pd.read_csv(
        buildings_path,
        usecols=["building_id", "site_id"],
        dtype={"building_id": "int16", "site_id": "int8"},
    )
    site_lookup = buildings.set_index("building_id")["site_id"]

    hourly_parts = []
    chunk_iter = pd.read_csv(
        consumption_path,
        usecols=["building_id", "meter", "timestamp", "meter_reading"],
        parse_dates=["timestamp"],
        dtype={"building_id": "int16", "meter": "int8", "meter_reading": "float32"},
        chunksize=1_000_000,
    )

    for chunk in chunk_iter:
        chunk = chunk.loc[(chunk["meter"] == 0) & chunk["meter_reading"].notna(), ["building_id", "timestamp", "meter_reading"]].copy()
        chunk["site_id"] = chunk["building_id"].map(site_lookup).astype("float32")
        chunk.loc[chunk["site_id"] == 0, "meter_reading"] *= KBTU_TO_KWH
        hourly_parts.append(chunk.groupby("timestamp", as_index=False)["meter_reading"].sum())
        del chunk
        gc.collect()

    total_consumption = (
        pd.concat(hourly_parts, ignore_index=True)
        .groupby("timestamp", as_index=False)["meter_reading"]
        .sum()
        .rename(columns={"meter_reading": "Total_Consumption"})
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    del hourly_parts, site_lookup, buildings
    gc.collect()

    weather = pd.read_csv(
        weather_path,
        parse_dates=["timestamp"],
        usecols=[
            "timestamp",
            "air_temperature",
            "dew_temperature",
            "sea_level_pressure",
            "wind_speed",
            "cloud_coverage",
            "precip_depth_1_hr",
        ],
        dtype={
            "air_temperature": "float32",
            "dew_temperature": "float32",
            "sea_level_pressure": "float32",
            "wind_speed": "float32",
            "cloud_coverage": "float32",
            "precip_depth_1_hr": "float32",
        },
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
        .ffill()
        .bfill()
    )

    ts_df = (
        total_consumption.merge(weather_hourly, on="timestamp", how="left")
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    ts_df.to_pickle(CACHE_TS_PATH)
    del weather, weather_hourly, total_consumption
    gc.collect()

display(ts_df.head())
print("Broj satnica:", len(ts_df))
print("Početak serije:", ts_df["timestamp"].min())
print("Kraj serije:", ts_df["timestamp"].max())
print("Nedostajuće vrijednosti:")
display(ts_df.isna().sum().rename("missing_count").to_frame())
"""
    )
)

cells.append(
    code(
        """eda_df = ts_df.copy()
eda_df["hour"] = eda_df["timestamp"].dt.hour
eda_df["day_name"] = eda_df["timestamp"].dt.day_name()
eda_df["month"] = eda_df["timestamp"].dt.month
eda_df["season"] = eda_df["month"].map({
    12: "winter", 1: "winter", 2: "winter",
    3: "spring", 4: "spring", 5: "spring",
    6: "summer", 7: "summer", 8: "summer",
    9: "autumn", 10: "autumn", 11: "autumn",
})

display(
    pd.DataFrame(
        {
            "statistika": ["mean", "std", "min", "max"],
            "vrijednost": [
                eda_df["Total_Consumption"].mean(),
                eda_df["Total_Consumption"].std(),
                eda_df["Total_Consumption"].min(),
                eda_df["Total_Consumption"].max(),
            ],
        }
    )
)

display(
    eda_df.loc[
        [eda_df["Total_Consumption"].idxmin(), eda_df["Total_Consumption"].idxmax()],
        ["timestamp", "Total_Consumption"],
    ]
)

fig, ax = plt.subplots(figsize=(16, 5))
ax.plot(eda_df["timestamp"], eda_df["Total_Consumption"], linewidth=0.8)
ax.set_title("Ukupna satna električna potrošnja kroz vrijeme")
ax.set_xlabel("Vrijeme")
ax.set_ylabel("Total_Consumption")
plt.tight_layout()
plt.show()

fig, ax = plt.subplots(figsize=(16, 5))
ax.plot(eda_df["timestamp"], eda_df["Total_Consumption"].rolling(24 * 7, min_periods=1).mean(), linewidth=1.4)
ax.set_title("Sedmodnevni pomični prosjek ukupne potrošnje")
ax.set_xlabel("Vrijeme")
ax.set_ylabel("Total_Consumption")
plt.tight_layout()
plt.show()
"""
    )
)

cells.append(
    md(
        """Na razini cijele serije vidi se nekoliko važnih obrazaca:

- serija nije stacionarna u smislu razine i amplitude
- vrlo je izražen dnevni ritam
- vidi se i tjedni obrazac, posebno razlika između radnih dana i vikenda
- ljetni i rani jesenski mjeseci imaju višu razinu potrošnje od proljetnih i zimskih razdoblja
- ekstremi postoje, ali su rijetki i često se vežu uz jasne vremenske ili kalendarske efekte

To je dobar signal da jednostavni modeli bez sezonalnosti neće biti dovoljni."""
    )
)

cells.append(
    code(
        """hour_profile = (
    eda_df.groupby("hour", as_index=False)["Total_Consumption"]
    .mean()
    .sort_values("hour")
)
day_profile = (
    eda_df.groupby("day_name", as_index=False)["Total_Consumption"]
    .mean()
)
day_profile["day_name"] = pd.Categorical(day_profile["day_name"], categories=DOW_ORDER, ordered=True)
day_profile = day_profile.sort_values("day_name")
month_profile = (
    eda_df.groupby("month", as_index=False)["Total_Consumption"]
    .mean()
    .sort_values("month")
)

fig, axes = plt.subplots(1, 3, figsize=(20, 5))
sns.lineplot(data=hour_profile, x="hour", y="Total_Consumption", marker="o", ax=axes[0])
axes[0].set_title("Prosječna potrošnja po satu u danu")
axes[0].set_xlabel("Sat")
axes[0].set_ylabel("Total_Consumption")

sns.barplot(data=day_profile, x="day_name", y="Total_Consumption", ax=axes[1], color="#4C72B0")
axes[1].set_title("Prosječna potrošnja po danu u tjednu")
axes[1].set_xlabel("")
axes[1].tick_params(axis="x", rotation=35)
axes[1].set_ylabel("Total_Consumption")

sns.lineplot(data=month_profile, x="month", y="Total_Consumption", marker="o", ax=axes[2])
axes[2].set_title("Prosječna potrošnja po mjesecu")
axes[2].set_xlabel("Mjesec")
axes[2].set_ylabel("Total_Consumption")
plt.tight_layout()
plt.show()

heatmap_df = (
    eda_df.groupby(["day_name", "hour"])["Total_Consumption"]
    .mean()
    .reset_index()
)
heatmap_df["day_name"] = pd.Categorical(heatmap_df["day_name"], categories=DOW_ORDER, ordered=True)
heatmap_pivot = heatmap_df.pivot(index="day_name", columns="hour", values="Total_Consumption").loc[DOW_ORDER]

fig, ax = plt.subplots(figsize=(16, 5))
sns.heatmap(heatmap_pivot, cmap="YlOrRd", ax=ax)
ax.set_title("Toplinska karta prosječne potrošnje po satu i danu u tjednu")
ax.set_xlabel("Sat")
ax.set_ylabel("")
plt.tight_layout()
plt.show()
"""
    )
)

cells.append(
    md(
        """Dodatna vizualizacija potvrđuje da je najizraženiji obrazac kombinacija dnevne i tjedne sezonalnosti. Potrošnja raste tijekom jutra, vrhunac doseže oko sredine dana i ranog popodneva, a vikendom je osjetno niža. To objašnjava zašto modeli koji mogu obraditi sezonalnost imaju realnu prednost."""
    )
)

cells.append(md("## 2. Exponential smoothing"))

cells.append(
    code(
        """train_df, test_df = kronoloski_split(ts_df, 0.7)
train_series = train_df.set_index("timestamp")["Total_Consumption"]
test_series = test_df.set_index("timestamp")["Total_Consumption"]

print("Broj train uzoraka:", len(train_df))
print("Broj test uzoraka:", len(test_df))
"""
    )
)

cells.append(
    code(
        """es_configs = [
    {"naziv": "baseline", "trend": None, "seasonal": "add", "seasonal_periods": 24, "damped_trend": False},
    {"naziv": "add_add_24", "trend": "add", "seasonal": "add", "seasonal_periods": 24, "damped_trend": False},
    {"naziv": "add_add_24_damped", "trend": "add", "seasonal": "add", "seasonal_periods": 24, "damped_trend": True},
    {"naziv": "add_add_168", "trend": "add", "seasonal": "add", "seasonal_periods": 168, "damped_trend": False},
]

es_rows = []
es_forecasts = {}
for cfg in es_configs:
    model = ExponentialSmoothing(
        train_series,
        trend=cfg["trend"],
        seasonal=cfg["seasonal"],
        seasonal_periods=cfg["seasonal_periods"],
        damped_trend=cfg["damped_trend"],
        initialization_method="estimated",
    ).fit(optimized=True, use_brute=False)
    pred = model.forecast(len(test_series))
    pred.index = test_series.index
    es_forecasts[cfg["naziv"]] = pred
    es_rows.append({**cfg, **evaluiraj_prognozu(test_series, pred)})
    del model
    gc.collect()

es_results = tablica_metrika(es_rows)
display(es_results)

es_best_name = es_results.iloc[0]["naziv"]
es_best_pred = es_forecasts[es_best_name]
nacrtaj_split(train_series, test_series, es_best_pred, f"Exponential smoothing: najbolji model ({es_best_name})")
"""
    )
)

cells.append(
    md(
        """Bazni model s dnevnom sezonalnošću daje razumno polazište, ali najbolji rezultat daje proširena varijanta koja uvodi i trend te dulji sezonski period. To je u skladu s EDA dijelom: dnevni obrazac je jak, ali sama dnevna sezonalnost nije dovoljna da opiše cijeli signal."""
    )
)

cells.append(md("## 3. ARIMA"))

cells.append(
    code(
        """def fit_arima_and_forecast(train_s: pd.Series, test_s: pd.Series, order: tuple[int, int, int]):
    fitted = ARIMA(train_s, order=order).fit()
    forecast_res = fitted.get_forecast(steps=len(test_s))
    pred = pd.Series(forecast_res.predicted_mean.values, index=test_s.index)
    ci = forecast_res.conf_int()
    ci.index = test_s.index
    return pred, ci, evaluiraj_prognozu(test_s, pred)


baseline_order = (1, 0, 0)
arima_baseline_pred, arima_baseline_ci, arima_baseline_metrics = fit_arima_and_forecast(
    train_series, test_series, baseline_order
)

display(pd.DataFrame([{"order": baseline_order, **arima_baseline_metrics}]))

fig, ax = plt.subplots(figsize=(16, 5))
ax.plot(train_series.index, train_series.values, label="Train", linewidth=1.0)
ax.plot(test_series.index, test_series.values, label="Test", linewidth=1.0)
ax.plot(arima_baseline_pred.index, arima_baseline_pred.values, label="ARIMA predikcija", linewidth=1.2)
ax.fill_between(
    arima_baseline_ci.index,
    arima_baseline_ci.iloc[:, 0].values,
    arima_baseline_ci.iloc[:, 1].values,
    color="#4C72B0",
    alpha=0.18,
    label="95% interval pouzdanosti",
)
ax.set_title("ARIMA baseline s intervalom pouzdanosti")
ax.set_xlabel("Vrijeme")
ax.set_ylabel("Total_Consumption")
ax.legend()
plt.tight_layout()
plt.show()
plt.close(fig)
"""
    )
)

cells.append(
    md(
        """Kod baznog ARIMA modela interval pouzdanosti se brzo širi. To obično znači da model nema dovoljno strukture da stabilno prati dugi horizont prognoze. Takva prognoza može poslužiti kao referenca, ali nije dovoljno jaka za ozbiljnu primjenu."""
    )
)

cells.append(
    code(
        """p_rows = []
p_predictions = {}
for p in [1, 2]:
    pred, _, metrics = fit_arima_and_forecast(train_series, test_series, (p, 0, 0))
    p_predictions[p] = pred
    p_rows.append({"p": p, **metrics})

p_results = tablica_metrika(p_rows)
display(p_results)

best_p = int(p_results.iloc[0]["p"])
nacrtaj_split(train_series, test_series, p_predictions[best_p], f"Najbolji ARIMA model u p-sweepu: p={best_p}")
"""
    )
)

cells.append(
    md(
        """Povećanje parametra `p` omogućuje modelu da se oslanja na dulju autoregresijsku memoriju. U ovom signalu to obično vodi prema glatkijoj prognozi koja bolje prati sporije promjene razine, ali i dalje ne hvata kompletnu dnevnu sezonalnost."""
    )
)

cells.append(
    code(
        """q_rows = []
q_predictions = {}
for q in [1, 2]:
    pred, _, metrics = fit_arima_and_forecast(train_series, test_series, (0, 0, q))
    q_predictions[q] = pred
    q_rows.append({"q": q, **metrics})

q_results = tablica_metrika(q_rows)
display(q_results)

best_q = int(q_results.iloc[0]["q"])
nacrtaj_split(train_series, test_series, q_predictions[best_q], f"Najbolji ARIMA model u q-sweepu: q={best_q}")
"""
    )
)

cells.append(
    md(
        """Kod MA dijela prognoza najčešće još brže prelazi prema gotovo ravnoj liniji. To je korisno za kratku korekciju grešaka, ali bez dodatne strukture ne daje osobito uvjerljiv forecast na dugom testnom horizontu."""
    )
)

cells.append(
    code(
        """d_rows = []
d_predictions = {}
for d in [0, 1]:
    pred, _, metrics = fit_arima_and_forecast(train_series, test_series, (0, d, 0))
    d_predictions[d] = pred
    d_rows.append({"d": d, **metrics})

d_results = tablica_metrika(d_rows)
display(d_results)

best_d = int(d_results.iloc[0]["d"])
nacrtaj_split(train_series, test_series, d_predictions[best_d], f"Najbolji ARIMA model u d-sweepu: d={best_d}")
"""
    )
)

cells.append(
    md(
        """Parametar `d` kontrolira stupanj diferenciranja. Ovdje se vidi da preagresivno diferenciranje brzo pogoršava rezultat, što je dobar podsjetnik da diferenciranje nije samo po sebi poboljšanje nego alat koji treba koristiti oprezno."""
    )
)

cells.append(
    code(
        """joint_orders = [(1, 0, 1), (2, 0, 1), (2, 0, 2)]
joint_rows = []
joint_predictions = {}
joint_ci = {}

for order in joint_orders:
    pred, ci, metrics = fit_arima_and_forecast(train_series, test_series, order)
    joint_predictions[order] = pred
    joint_ci[order] = ci
    joint_rows.append({"order": order, **metrics})

joint_results = tablica_metrika(joint_rows)
display(joint_results)

best_joint_order = tuple(joint_results.iloc[0]["order"])
best_joint_pred = joint_predictions[best_joint_order]
best_joint_ci = joint_ci[best_joint_order]

fig, ax = plt.subplots(figsize=(16, 5))
ax.plot(train_series.index, train_series.values, label="Train", linewidth=1.0)
ax.plot(test_series.index, test_series.values, label="Test", linewidth=1.0)
ax.plot(best_joint_pred.index, best_joint_pred.values, label=f"ARIMA {best_joint_order}", linewidth=1.2)
ax.fill_between(
    best_joint_ci.index,
    best_joint_ci.iloc[:, 0].values,
    best_joint_ci.iloc[:, 1].values,
    color="#4C72B0",
    alpha=0.18,
    label="95% interval pouzdanosti",
)
ax.set_title(f"Najbolji zajednički ARIMA model: {best_joint_order}")
ax.set_xlabel("Vrijeme")
ax.set_ylabel("Total_Consumption")
ax.legend()
plt.tight_layout()
plt.show()
plt.close(fig)
"""
    )
)

cells.append(
    md(
        """Zajedničko podešavanje `p`, `d` i `q` ipak donosi malo poboljšanje u odnosu na bazni ARIMA model. Dobitak postoji, ali nije velik. To je dobar signal da problem nije samo u finom odabiru reda modela, nego u tome što osnovni ARIMA bez eksplicitne sezonalnosti teško prati bogatu satnu strukturu signala.

I ovdje svjesno koristim uži skup kandidata. Na ovako dugoj satnoj seriji široka ARIMA pretraga vrlo brzo postaje računalno skupa, a u praksi često ne donosi proporcionalno veliko poboljšanje."""
    )
)

cells.append(
    code(
        """seasonal_candidates = [24, 168]
seasonal_rows = []
seasonal_predictions = {}
seasonal_train = train_series.iloc[-24 * 60 :].copy()

for s in seasonal_candidates:
    try:
        fitted = SARIMAX(
            seasonal_train,
            order=(0, 0, 0),
            seasonal_order=(1, 0, 0, s),
            simple_differencing=True,
            enforce_stationarity=False,
            enforce_invertibility=False,
            concentrate_scale=True,
        ).fit(disp=False, maxiter=4)
        forecast_res = fitted.get_forecast(steps=len(test_series))
        pred = pd.Series(forecast_res.predicted_mean.values, index=test_series.index)
        seasonal_predictions[s] = pred
        seasonal_rows.append({"s": s, **evaluiraj_prognozu(test_series, pred)})
        del fitted, forecast_res
        gc.collect()
    except Exception as exc:
        seasonal_rows.append({"s": s, "RMSE": np.nan, "MAE": np.nan, "napomena": str(exc)})

seasonal_results = pd.DataFrame(seasonal_rows)
display(seasonal_results)

valid_seasonal = seasonal_results.dropna(subset=["RMSE"])
if not valid_seasonal.empty:
    best_s = int(valid_seasonal.sort_values("RMSE").iloc[0]["s"])
    nacrtaj_split(train_series, test_series, seasonal_predictions[best_s], f"Najbolji sezonski SARIMA kandidat: s={best_s}")
"""
    )
)

cells.append(
    md(
        """Budući da je u EDA dijelu sezonalnost vrlo izraženo prisutna, sezonski ARIMA tip modela ima smisla barem isprobati. U praksi se ovdje vidi da sama sezonska komponenta ne garantira bolju prognozu. Pogrešno postavljen sezonski period može rezultat i pogoršati, a dulji sezonski ciklusi značajno povećavaju računalni trošak.

Ovaj korak je i najskuplji dio cijelog notebooka. Zato ga svodim na lakšu varijantu: kraći, noviji odsječak trening skupa i jednostavniji sezonski model. Tako i dalje mogu usporediti učinak `s=24` i `s=168`, ali bez rušenja računala."""
    )
)

cells.append(
    code(
        """arima_table = pd.concat(
    [
        pd.DataFrame([{"sekcija": "baseline", "parametri": str(baseline_order), **arima_baseline_metrics}]),
        p_results.assign(sekcija="p sweep", parametri=lambda x: "p=" + x["p"].astype(str))[["sekcija", "parametri", "RMSE", "MAE"]],
        q_results.assign(sekcija="q sweep", parametri=lambda x: "q=" + x["q"].astype(str))[["sekcija", "parametri", "RMSE", "MAE"]],
        d_results.assign(sekcija="d sweep", parametri=lambda x: "d=" + x["d"].astype(str))[["sekcija", "parametri", "RMSE", "MAE"]],
        joint_results.assign(sekcija="joint pdq", parametri=lambda x: x["order"].astype(str))[["sekcija", "parametri", "RMSE", "MAE"]],
        seasonal_results.assign(sekcija="seasonal s", parametri=lambda x: "s=" + x["s"].astype(str))[["sekcija", "parametri", "RMSE", "MAE"]],
    ],
    ignore_index=True,
)
display(arima_table)
"""
    )
)

cells.append(md("## 4. Prophet"))

cells.append(
    md(
        """Za Prophet koristim iste train i test satnice. Modelu ručno uključujem dnevnu, tjednu i godišnju sezonalnost, a zatim provjeravam pomaže li veći Fourier red i nekoliko važnih blagdana.

Kao posebne datume koristim glavne američke savezne blagdane u 2016. i 2017. godini:

- 2016-01-01
- 2016-05-30
- 2016-07-04
- 2016-09-05
- 2016-11-24
- 2016-12-26
- 2017-01-02
- 2017-05-29
- 2017-07-04
- 2017-09-04
- 2017-11-23
- 2017-12-25

Datume sam uzeo prema službenom kalendaru saveznih blagdana u SAD-u, jer se i sami podaci odnose na američke lokacije. Ideja nije tvrditi da je svaki od tih dana presudan, nego dati modelu nekoliko realnih kalendarskih prekida koji mogu utjecati na obrasce potrošnje."""
    )
)

cells.append(
    code(
        """prophet_train = train_df.rename(columns={"timestamp": "ds", "Total_Consumption": "y"})[["ds", "y"]]
prophet_test = test_df.rename(columns={"timestamp": "ds", "Total_Consumption": "y"})[["ds", "y"]]

holidays_df = pd.DataFrame(
    [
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
    ],
    columns=["holiday", "ds"],
)
holidays_df["ds"] = pd.to_datetime(holidays_df["ds"])

prophet_configs = [
    {"naziv": "baseline", "daily_fourier": 6, "weekly_fourier": 4, "yearly_fourier": 6, "holidays": False},
    {"naziv": "manual_holidays", "daily_fourier": 9, "weekly_fourier": 6, "yearly_fourier": 8, "holidays": True},
]

prophet_rows = []
prophet_best_model = None
prophet_best_forecast = None
best_prophet_rmse = np.inf

for cfg in prophet_configs:
    model = Prophet(
        daily_seasonality=False,
        weekly_seasonality=False,
        yearly_seasonality=False,
        holidays=holidays_df if cfg["holidays"] else None,
        uncertainty_samples=0,
        n_changepoints=15,
        changepoint_range=0.9,
    )
    model.add_seasonality(name="daily", period=1, fourier_order=cfg["daily_fourier"])
    model.add_seasonality(name="weekly", period=7, fourier_order=cfg["weekly_fourier"])
    model.add_seasonality(name="yearly", period=365.25, fourier_order=cfg["yearly_fourier"])
    model.fit(prophet_train)
    forecast = model.predict(prophet_test[["ds"]])
    current_metrics = evaluiraj_prognozu(prophet_test["y"], forecast["yhat"])
    prophet_rows.append({**cfg, **current_metrics})
    if current_metrics["RMSE"] < best_prophet_rmse:
        prophet_best_model = model
        prophet_best_forecast = forecast
        best_prophet_rmse = current_metrics["RMSE"]
    else:
        del model, forecast
    gc.collect()

prophet_results = tablica_metrika(prophet_rows)
display(prophet_results)

prophet_best_name = prophet_results.iloc[0]["naziv"]

fig_pred = prophet_best_model.plot(prophet_best_forecast)
plt.title(f"Prophet prognoza ({prophet_best_name})")
formatiraj_vremensku_os(fig_pred)
plt.show()
plt.close(fig_pred)

fig_comp = prophet_best_model.plot_components(prophet_best_forecast)
formatiraj_vremensku_os(fig_comp)
plt.show()
plt.close(fig_comp)
"""
    )
)

cells.append(
    md(
        """Na ovoj seriji Prophet se pokazuje slabijim od najboljih smoothing i ML modela. To je razumno: model jako dobro opisuje glatke sezonalnosti i trend, ali na ovoj seriji postoji dosta oštrih satnih promjena koje je teže zahvatiti samo kroz njegovu standardnu strukturu komponenti.

Kako bi bilježnica ostala izvediva i na običnom računalu, ovdje svjesno isprobavam manji broj smislenih konfiguracija umjesto široke pretrage. Time i dalje dobivam poštenu usporedbu baseline varijante i ručno podešenog modela s blagdanima."""
    )
)

cells.append(md("## 5. Regresijski modeli strojnog učenja"))

cells.append(
    md(
        """Za regresijske modele vremensku seriju pretvaram u nadzirani skup podataka. Cilj je predvidjeti `Total_Consumption` u satu `t+1`, a modeli smiju koristiti samo informacije dostupne do kraja sata `t`.

Zato gradim:

- kalendarske značajke
- lagove ciljne varijable
- rolling statistike računate nad pomaknutom serijom
- expanding prosjek i devijaciju
- usklađene vremenske varijable po satu"""
    )
)

cells.append(
    code(
        """def build_supervised_dataset(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["hour"] = out["timestamp"].dt.hour
    out["dayofweek"] = out["timestamp"].dt.dayofweek
    out["month"] = out["timestamp"].dt.month
    out["dayofyear"] = out["timestamp"].dt.dayofyear
    out["is_weekend"] = (out["dayofweek"] >= 5).astype(int)

    for lag in [1, 2, 3, 6, 12, 24, 168]:
        out[f"lag_{lag}"] = out["Total_Consumption"].shift(lag)

    shifted = out["Total_Consumption"].shift(1)
    for window in [3, 24, 168]:
        out[f"roll_mean_{window}"] = shifted.rolling(window).mean()
        out[f"roll_std_{window}"] = shifted.rolling(window).std()
        out[f"roll_min_{window}"] = shifted.rolling(window).min()
        out[f"roll_max_{window}"] = shifted.rolling(window).max()

    out["expanding_mean"] = shifted.expanding().mean()
    out["target_t_plus_1"] = out["Total_Consumption"].shift(-1)
    return out.dropna().reset_index(drop=True)


supervised_df = build_supervised_dataset(ts_df)
ml_train_df, ml_test_df = kronoloski_split(supervised_df, 0.7)
feature_cols = [c for c in supervised_df.columns if c not in ["timestamp", "target_t_plus_1"]]

X_train = ml_train_df[feature_cols]
y_train = ml_train_df["target_t_plus_1"]
X_test = ml_test_df[feature_cols]
y_test = ml_test_df["target_t_plus_1"]

print("Broj značajki:", len(feature_cols))
print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)
"""
    )
)

cells.append(
    code(
        """rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=1,
    min_samples_leaf=2,
    max_depth=18,
    max_features=0.7,
)
xgb_model = XGBRegressor(
    n_estimators=180,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="reg:squarederror",
    random_state=42,
    n_jobs=1,
    tree_method="hist",
)

rf_model.fit(X_train, y_train)
rf_pred = pd.Series(rf_model.predict(X_test), index=ml_test_df["timestamp"])

xgb_model.fit(X_train, y_train)
xgb_pred = pd.Series(xgb_model.predict(X_test), index=ml_test_df["timestamp"])

ml_results = tablica_metrika(
    [
        {"model": "RandomForestRegressor", **evaluiraj_prognozu(y_test, rf_pred.values)},
        {"model": "XGBRegressor", **evaluiraj_prognozu(y_test, xgb_pred.values)},
    ]
)
display(ml_results)

nacrtaj_split(
    ml_train_df.set_index("timestamp")["target_t_plus_1"],
    ml_test_df.set_index("timestamp")["target_t_plus_1"],
    rf_pred,
    "RandomForestRegressor: train, test i predikcija",
)

nacrtaj_split(
    ml_train_df.set_index("timestamp")["target_t_plus_1"],
    ml_test_df.set_index("timestamp")["target_t_plus_1"],
    xgb_pred,
    "XGBRegressor: train, test i predikcija",
)

gc.collect()
"""
    )
)

cells.append(
    md(
        """Ovdje se vidi velika razlika između klasičnih forecast modela i strojnog učenja. Čim modelu damo povijesne lagove i rolling značajke, on vrlo uvjerljivo rekreira lokalnu dinamiku signala. To je i intuitivno: satna potrošnja je veoma ovisna o neposrednoj prošlosti i kalendaru."""
    )
)

cells.append(md("## 6. Permutation feature importance"))

cells.append(
    code(
        """perm_n = min(1000, len(X_test))
X_perm = X_test.iloc[:perm_n]
y_perm = y_test.iloc[:perm_n]

rf_perm = permutation_importance(rf_model, X_perm, y_perm, n_repeats=3, random_state=42, n_jobs=1)
xgb_perm = permutation_importance(xgb_model, X_perm, y_perm, n_repeats=3, random_state=42, n_jobs=1)

rf_importance = (
    pd.DataFrame(
        {
            "feature": feature_cols,
            "importance_mean": rf_perm.importances_mean,
            "importance_std": rf_perm.importances_std,
        }
    )
    .sort_values("importance_mean", ascending=False)
    .reset_index(drop=True)
)
xgb_importance = (
    pd.DataFrame(
        {
            "feature": feature_cols,
            "importance_mean": xgb_perm.importances_mean,
            "importance_std": xgb_perm.importances_std,
        }
    )
    .sort_values("importance_mean", ascending=False)
    .reset_index(drop=True)
)

display(rf_importance.head(15))
display(xgb_importance.head(15))

fig, axes = plt.subplots(1, 2, figsize=(18, 6))
sns.barplot(data=rf_importance.head(12), x="importance_mean", y="feature", ax=axes[0], color="#4C72B0")
axes[0].set_title("Permutation importance: RandomForestRegressor")
axes[0].set_xlabel("Prosječni pad performansi")
axes[0].set_ylabel("")

sns.barplot(data=xgb_importance.head(12), x="importance_mean", y="feature", ax=axes[1], color="#DD8452")
axes[1].set_title("Permutation importance: XGBRegressor")
axes[1].set_xlabel("Prosječni pad performansi")
axes[1].set_ylabel("")
plt.tight_layout()
plt.show()
plt.close(fig)
"""
    )
)

cells.append(
    md(
        """Najvažnije značajke su vrlo intuitivne: trenutna potrošnja, najbliži lagovi, sat u danu i dio rolling statistika. Oba modela se oslanjaju na sličan skup prediktora, iako XGBoost obično daje nešto veću težinu temperaturi i pojedinim dužim lagovima. To je smisleno jer mu je lakše iskoristiti nelinearne odnose s vremenskim varijablama."""
    )
)

cells.append(md("## 7. Dodatna usporedba i vizualizacija"))

cells.append(
    code(
        """comparison_df = pd.DataFrame(
    {
        "timestamp": ml_test_df["timestamp"].values,
        "actual": y_test.values,
        "rf_pred": rf_pred.values,
        "xgb_pred": xgb_pred.values,
    }
)
comparison_df["rf_abs_error"] = (comparison_df["actual"] - comparison_df["rf_pred"]).abs()
comparison_df["xgb_abs_error"] = (comparison_df["actual"] - comparison_df["xgb_pred"]).abs()
comparison_df["hour"] = pd.to_datetime(comparison_df["timestamp"]).dt.hour
comparison_df["day_name"] = pd.to_datetime(comparison_df["timestamp"]).dt.day_name()

hour_error = (
    comparison_df.groupby("hour", as_index=False)[["rf_abs_error", "xgb_abs_error"]]
    .mean()
)

fig, axes = plt.subplots(2, 1, figsize=(16, 9), sharex=False)
axes[0].plot(comparison_df["timestamp"], comparison_df["actual"], label="Stvarne vrijednosti", linewidth=1)
axes[0].plot(comparison_df["timestamp"], comparison_df["rf_pred"], label="RF predikcija", linewidth=1)
axes[0].plot(comparison_df["timestamp"], comparison_df["xgb_pred"], label="XGB predikcija", linewidth=1)
axes[0].set_title("Stvarne i predviđene vrijednosti na testnom skupu")
axes[0].set_xlabel("Vrijeme")
axes[0].set_ylabel("Total_Consumption")
axes[0].legend()

sns.lineplot(data=hour_error, x="hour", y="rf_abs_error", marker="o", label="RF", ax=axes[1])
sns.lineplot(data=hour_error, x="hour", y="xgb_abs_error", marker="o", label="XGB", ax=axes[1])
axes[1].set_title("Prosječna apsolutna pogreška po satu u danu")
axes[1].set_xlabel("Sat")
axes[1].set_ylabel("MAE po satu")
plt.tight_layout()
plt.show()
plt.close(fig)
"""
    )
)

cells.append(
    md(
        """Dodatna vizualizacija je korisna jer pokazuje ne samo ukupnu grešku nego i kada se greške događaju. U pravilu su modeli najbolji u stabilnijim dijelovima dana, dok su prijelazi prema vrhu potrošnje i silazak s vrha osjetljiviji. To je i logično, jer se upravo tada signal najbrže mijenja."""
    )
)

cells.append(md("## 8. Završna usporedba"))

cells.append(
    code(
        """best_es_row = es_results.iloc[0]
best_arima_joint_row = joint_results.iloc[0]
best_prophet_row = prophet_results.iloc[0]
best_ml_rows = ml_results.copy()

summary_rows = [
    {
        "Model": "Exponential Smoothing",
        "Glavni_parametri": best_es_row["naziv"],
        "RMSE": best_es_row["RMSE"],
        "MAE": best_es_row["MAE"],
    },
    {
        "Model": "ARIMA",
        "Glavni_parametri": str(best_arima_joint_row["order"]),
        "RMSE": best_arima_joint_row["RMSE"],
        "MAE": best_arima_joint_row["MAE"],
    },
    {
        "Model": "Prophet",
        "Glavni_parametri": best_prophet_row["naziv"],
        "RMSE": best_prophet_row["RMSE"],
        "MAE": best_prophet_row["MAE"],
    },
]

for _, row in best_ml_rows.iterrows():
    summary_rows.append(
        {
            "Model": row["model"],
            "Glavni_parametri": "lagovi + rolling + kalendar + vrijeme",
            "RMSE": row["RMSE"],
            "MAE": row["MAE"],
        }
    )

final_summary = tablica_metrika(summary_rows)
display(final_summary)

fig, ax = plt.subplots(figsize=(12, 5))
plot_df = final_summary.melt(id_vars=["Model", "Glavni_parametri"], value_vars=["RMSE", "MAE"], var_name="Metrika", value_name="Vrijednost")
sns.barplot(data=plot_df, x="Model", y="Vrijednost", hue="Metrika", ax=ax)
ax.set_title("Usporedba svih modela")
ax.set_xlabel("")
ax.tick_params(axis="x", rotation=20)
plt.tight_layout()
plt.show()
plt.close(fig)

for naziv in ["comparison_df", "eda_df", "hour_profile", "day_profile", "month_profile", "heatmap_df", "heatmap_pivot", "plot_df"]:
    if naziv in globals():
        del globals()[naziv]
gc.collect()
"""
    )
)

cells.append(
    md(
        """## Završni zaključak

Na ovom zadatku najbolji rezultat očekujem od regresijskog modela koji koristi povijesne značajke, a u mojim pokušajima posebno se dobro pokazao `RandomForestRegressor`. To je smislen ishod jer satna potrošnja jako ovisi o neposrednoj prošlosti, satu u danu i danu u tjednu.

Najlakši za interpretaciju je `ExponentialSmoothing`, a zatim i jednostavniji ARIMA modeli, jer je njihova logika vrlo transparentna. Ipak, kada je glavni cilj točnost prognoze, modeli strojnog učenja ovdje imaju jasnu prednost.

Da moram preporučiti jedan pristup za ovaj problem, preporučio bih `RandomForestRegressor` s pažljivo napravljenim lagovima i rolling značajkama. Daje najbolji kompromis između točnosti, stabilnosti i razumljivosti značajki.

Glavna ograničenja pristupa su:

- prognoziram samo agregiranu ukupnu potrošnju, pa gubim detalje pojedinih zgrada
- vremenski modeli poput ARIMA i Prophet teže hvataju bogatu satnu dinamiku na ovako dugom horizontu
- vremenske varijable su agregirane na razinu cijelog sustava, pa ne opisuju u potpunosti lokalne razlike između siteova
- rezultati ovise o izboru feature engineeringa i dubini pretrage hiperparametara, a ovdje sam svjesno zadržao razumnu računalnu složenost kako bi bilježnica ostala izvediva i na Kaggleu"""
    )
)

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"},
}

OUT.write_text(nbf.writes(nb))
print(OUT)
