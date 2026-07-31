from __future__ import annotations

import json
from pathlib import Path


NB_PATH = Path("kaggle/another/NB_TimeSeries_TS.ipynb")


def set_cell(nb, idx: int, source: str) -> None:
    nb["cells"][idx]["source"] = source


def replace_all(nb, old: str, new: str) -> None:
    for cell in nb["cells"]:
        src = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
        src = src.replace(old, new)
        cell["source"] = src


def main() -> None:
    nb = json.loads(NB_PATH.read_text())

    set_cell(
        nb,
        1,
        """## 1. Uvoz biblioteka i učitavanje podataka

Na početku uvozimo biblioteke koje će nam trebati za obradu podataka, crtanje grafova i modeliranje vremenskog niza. Zatim iz izvornih datoteka `consumption.csv`, `buildings.csv` i `weather_data.csv` gradimo satni niz `Total_Consumption`. Takav pristup je važan jer zadatak traži rad s originalnim podacima, a ne s već pripremljenim skupom.""",
    )

    set_cell(
        nb,
        2,
        """import os
import sys

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

try:
    from prophet import Prophet
except ImportError:
    !{sys.executable} -m pip install prophet -q
    from prophet import Prophet""",
    )

    set_cell(
        nb,
        3,
        """from pathlib import Path
import gc
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.inspection import permutation_importance
from xgboost import XGBRegressor
from itertools import product

plt.rcParams["figure.figsize"] = (14, 5)
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3

RANDOM_STATE = 42
KBTU_TO_KWH = 0.29307107
CACHE_PATH = Path("ts_cache_raw.pkl")


def pronadi_datoteku(filename: str) -> Path:
    kandidati = [
        Path.cwd() / filename,
        Path.cwd() / "data" / "raw" / filename,
        Path.cwd().parent / "data" / "raw" / filename,
    ]
    for kandidat in kandidati:
        if kandidat.exists():
            return kandidat

    kaggle_root = Path("/kaggle/input")
    if kaggle_root.exists():
        for pogodak in kaggle_root.rglob(filename):
            return pogodak

    raise FileNotFoundError(f"Ne mogu pronaći datoteku {filename}")


def formatiraj_x_os(ax):
    locator = mdates.AutoDateLocator(minticks=4, maxticks=8)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.tick_params(axis="x", rotation=20)
""",
    )

    set_cell(
        nb,
        4,
        """consumption_path = pronadi_datoteku("consumption.csv")
buildings_path = pronadi_datoteku("buildings.csv")
weather_path = pronadi_datoteku("weather_data.csv")

if CACHE_PATH.exists():
    ts = pd.read_pickle(CACHE_PATH)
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

    total = (
        pd.concat(hourly_parts, ignore_index=True)
        .groupby("timestamp", as_index=False)["meter_reading"]
        .sum()
        .rename(columns={"timestamp": "ds", "meter_reading": "Total_Consumption"})
        .sort_values("ds")
        .reset_index(drop=True)
    )

    weather = pd.read_csv(weather_path, parse_dates=["timestamp"])
    weather["precip_depth_1_hr"] = weather["precip_depth_1_hr"].mask(weather["precip_depth_1_hr"] < 0)
    weather["cloud_coverage"] = weather["cloud_coverage"].clip(lower=0, upper=9)

    weather_cols = ["air_temperature", "dew_temperature", "wind_speed", "cloud_coverage", "precip_depth_1_hr"]
    weather_cols_present = [c for c in weather_cols if c in weather.columns]
    weather_agg = weather.groupby("timestamp", as_index=False)[weather_cols_present].mean().rename(columns={"timestamp": "ds"})

    ts = total.merge(weather_agg, on="ds", how="left").sort_values("ds").reset_index(drop=True)
    ts[weather_cols_present] = ts[weather_cols_present].ffill().bfill()
    ts.to_pickle(CACHE_PATH)

    del buildings, site_lookup, hourly_parts, total, weather, weather_agg
    gc.collect()

weather_cols_present = [c for c in ["air_temperature", "dew_temperature", "wind_speed", "cloud_coverage", "precip_depth_1_hr"] if c in ts.columns]
print("Izvorne datoteke uspješno učitane i agregirane.")""",
    )

    set_cell(
        nb,
        5,
        """ts = ts.sort_values("ds").reset_index(drop=True)

print(f"Vremenski raspon: {ts['ds'].min()} – {ts['ds'].max()}")
print(f"Broj zapisa: {len(ts)}")
print(f"Nedostajuće vrijednosti Total_Consumption: {ts['Total_Consumption'].isna().sum()}")
ts.head()""",
    )

    set_cell(
        nb,
        21,
        """es_model = ExponentialSmoothing(
    train_series,
    trend="add",
    seasonal="add",
    seasonal_periods=24
).fit(optimized=True)

es_pred = es_model.forecast(len(test_series))
es_pred.index = test_series.index

es_rmse = rmse(test_series, es_pred)
es_mae = mae(test_series, es_pred)
print(f"Bazni ES\\nRMSE: {es_rmse:.2f}\\nMAE: {es_mae:.2f}")""",
    )

    set_cell(
        nb,
        25,
        """es_results = []

trend_options = ["add", None]
seasonal_options = ["add", "mul"]
period_options = [24, 168]

for trend, seasonal, period in product(trend_options, seasonal_options, period_options):
    try:
        m = ExponentialSmoothing(
            train_series,
            trend=trend,
            seasonal=seasonal,
            seasonal_periods=period
        ).fit(optimized=True)
        pred = m.forecast(len(test_series))
        pred.index = test_series.index
        r = rmse(test_series, pred)
        a = mae(test_series, pred)
        es_results.append({
            "trend": trend,
            "seasonal": seasonal,
            "period": period,
            "RMSE": round(r, 2),
            "MAE": round(a, 2)
        })
        del m, pred
        gc.collect()
    except Exception:
        pass

es_df = pd.DataFrame(es_results).sort_values("RMSE")
display(es_df.head(10))""",
    )

    set_cell(
        nb,
        28,
        """## 3. ARIMA

### 3.1 Bazni ARIMA(1,0,0)

ARIMA(p,d,q) modelira vremenski niz kombinacijom autoregresije, integracije i pokretnog prosjeka. Koristimo ga kao referentni model, ali zbog računalne zahtjevnosti radimo na kraćem odsječku trening skupa. Time zadržavamo smislen eksperiment, a bilježnica ostaje izvediva.""",
    )

    set_cell(
        nb,
        29,
        """ARIMA_TRAIN_N = min(1500, len(train_series))
ARIMA_TEST_N = len(test_series)

arima_train = train_series.iloc[-ARIMA_TRAIN_N:]
arima_test = test_series.iloc[:ARIMA_TEST_N]

arima_results_list = []

arima_base = ARIMA(arima_train, order=(1, 0, 0)).fit()
arima_base_pred = arima_base.forecast(steps=len(arima_test))
arima_base_pred.index = arima_test.index

base_rmse = rmse(arima_test, arima_base_pred)
base_mae = mae(arima_test, arima_base_pred)
print(f"Bazni ARIMA(1,0,0)\\nRMSE: {base_rmse:.2f}\\nMAE: {base_mae:.2f}")

arima_results_list.append({"p": 1, "d": 0, "q": 0, "RMSE": round(base_rmse, 2), "MAE": round(base_mae, 2)})""",
    )

    set_cell(
        nb,
        33,
        """p_values = [1, 2, 3, 24]
p_res = []

for p in p_values:
    try:
        m = ARIMA(arima_train, order=(p, 0, 0)).fit()
        pred = m.forecast(steps=len(arima_test))
        pred.index = arima_test.index
        r = rmse(arima_test, pred)
        a = mae(arima_test, pred)
        p_res.append({"p": p, "d": 0, "q": 0, "RMSE": round(r, 2), "MAE": round(a, 2)})
        arima_results_list.append({"p": p, "d": 0, "q": 0, "RMSE": round(r, 2), "MAE": round(a, 2)})
        print(f"p={p:2d}  →  RMSE: {r:.2f}  |  MAE: {a:.2f}")
    except Exception as e:
        print(f"p={p} greška: {e}")

p_df = pd.DataFrame(p_res)
best_p_row = p_df.loc[p_df["RMSE"].idxmin()]
print(f"\\nNajbolji p={int(best_p_row['p'])}  →  RMSE: {best_p_row['RMSE']}")""",
    )

    set_cell(
        nb,
        37,
        """q_values = [1, 2, 3]
q_res = []

for q in q_values:
    try:
        m = ARIMA(arima_train, order=(0, 0, q)).fit()
        pred = m.forecast(steps=len(arima_test))
        pred.index = arima_test.index
        r = rmse(arima_test, pred)
        a = mae(arima_test, pred)
        q_res.append({"p": 0, "d": 0, "q": q, "RMSE": round(r, 2), "MAE": round(a, 2)})
        arima_results_list.append({"p": 0, "d": 0, "q": q, "RMSE": round(r, 2), "MAE": round(a, 2)})
        print(f"q={q:2d}  →  RMSE: {r:.2f}  |  MAE: {a:.2f}")
    except Exception as e:
        print(f"q={q} greška: {e}")

q_df = pd.DataFrame(q_res)
best_q_row = q_df.loc[q_df["RMSE"].idxmin()]
print(f"\\nNajbolji q={int(best_q_row['q'])}  →  RMSE: {best_q_row['RMSE']}")""",
    )

    set_cell(
        nb,
        45,
        """pdq_results = []

p_range = [0, 1, 2, 24]
d_range = [0, 1]
q_range = [0, 1, 2]

for p, d, q in product(p_range, d_range, q_range):
    if p == 0 and q == 0:
        continue
    try:
        m = ARIMA(arima_train, order=(p, d, q)).fit()
        pred = m.forecast(steps=len(arima_test))
        pred.index = arima_test.index
        r = rmse(arima_test, pred)
        a = mae(arima_test, pred)
        pdq_results.append({"p": p, "d": d, "q": q, "RMSE": round(r, 2), "MAE": round(a, 2)})
        arima_results_list.append({"p": p, "d": d, "q": q, "RMSE": round(r, 2), "MAE": round(a, 2)})
    except Exception:
        pass

pdq_df = pd.DataFrame(pdq_results).sort_values("RMSE")
display(pdq_df.head(10))""",
    )

    set_cell(
        nb,
        48,
        """sarima_results = []
sarima_train = arima_train.iloc[-24 * 60:].copy()

for s in [24, 168]:
    for P, D, Q in [(1, 0, 0), (0, 1, 1)]:
        try:
            m = SARIMAX(
                sarima_train,
                order=(bp, bd, bq),
                seasonal_order=(P, D, Q, s),
                simple_differencing=True,
                enforce_stationarity=False,
                enforce_invertibility=False
            ).fit(disp=False, maxiter=5)
            pred = m.forecast(steps=len(arima_test))
            pred.index = arima_test.index
            r = rmse(arima_test, pred)
            a = mae(arima_test, pred)
            sarima_results.append({"s": s, "P": P, "D": D, "Q": Q, "RMSE": round(r, 2), "MAE": round(a, 2)})
            print(f"s={s:3d} P={P} D={D} Q={Q}  →  RMSE:{r:.2f}  MAE:{a:.2f}")
            del m, pred
            gc.collect()
        except Exception:
            pass

sarima_df = pd.DataFrame(sarima_results).sort_values("RMSE")
display(sarima_df.head(10))""",
    )

    set_cell(
        nb,
        50,
        """Komentar: Sezonski period `s=24` modelira dnevnu periodičnost, dok `s=168` modelira tjedni ritam. Ovdje koristimo uži skup sezonskih kombinacija i kraći odsječak treninga kako bismo mogli usporediti učinak sezonalnosti bez pretjeranog opterećenja računala.""",
    )

    set_cell(
        nb,
        52,
        """## 4. Prophet

### 4.1 Priprema podataka i treniranje

Prophet zahtijeva stupce `ds` i `y`. Kao polaznu točku koristimo bazni model, a zatim ručno podešavamo Fourier red i dodajemo američke blagdane. To je dobar način da provjerimo pomažu li kalendarski efekti ukupnoj potrošnji.""",
    )

    set_cell(
        nb,
        53,
        """prophet_train = train[["ds", "Total_Consumption"]].rename(columns={"Total_Consumption": "y"})
prophet_test = test[["ds", "Total_Consumption"]].rename(columns={"Total_Consumption": "y"})

prophet_results = []

m_prophet = Prophet(
    daily_seasonality=True,
    weekly_seasonality=True,
    yearly_seasonality=True,
    seasonality_mode="additive",
    uncertainty_samples=0,
    n_changepoints=15
)

m_prophet.fit(prophet_train)

future = m_prophet.make_future_dataframe(periods=len(prophet_test), freq="h")
forecast_prophet = m_prophet.predict(future)

prophet_pred = forecast_prophet[forecast_prophet["ds"].isin(prophet_test["ds"])][["ds", "yhat"]]
prophet_pred = prophet_pred.merge(prophet_test, on="ds", how="inner")

p_rmse = rmse(prophet_pred["y"], prophet_pred["yhat"])
p_mae = mae(prophet_pred["y"], prophet_pred["yhat"])
print(f"Bazni Prophet  →  RMSE: {p_rmse:.2f}  |  MAE: {p_mae:.2f}")""",
    )

    set_cell(
        nb,
        54,
        """fig = m_prophet.plot(forecast_prophet)
for ax in fig.axes:
    formatiraj_x_os(ax)
plt.title("Prophet predviđanje")
plt.tight_layout()
plt.show()
plt.close(fig)

fig2 = m_prophet.plot_components(forecast_prophet)
for ax in fig2.axes:
    formatiraj_x_os(ax)
plt.tight_layout()
plt.show()
plt.close(fig2)""",
    )

    set_cell(
        nb,
        56,
        """from prophet.make_holidays import make_holidays_df

prophet_results_list = []

for daily_order, weekly_order in [(4, 3), (10, 6)]:
    try:
        years = list(range(prophet_train["ds"].dt.year.min(), prophet_test["ds"].dt.year.max() + 1))
        holidays_df = make_holidays_df(year_list=years, country="US")

        m = Prophet(
            daily_seasonality=False,
            weekly_seasonality=False,
            yearly_seasonality=True,
            seasonality_mode="additive",
            holidays=holidays_df,
            uncertainty_samples=0,
            n_changepoints=15
        )
        m.add_seasonality(name="daily", period=1, fourier_order=daily_order)
        m.add_seasonality(name="weekly", period=7, fourier_order=weekly_order)
        m.fit(prophet_train)

        future = m.make_future_dataframe(periods=len(prophet_test), freq="h")
        fc = m.predict(future)
        pred_vals = fc[fc["ds"].isin(prophet_test["ds"])]
        pred_vals = pred_vals.merge(prophet_test, on="ds", how="inner")

        r = rmse(pred_vals["y"], pred_vals["yhat"])
        a = mae(pred_vals["y"], pred_vals["yhat"])
        prophet_results_list.append({
            "daily_fourier": daily_order,
            "weekly_fourier": weekly_order,
            "holidays": True,
            "RMSE": round(r, 2),
            "MAE": round(a, 2)
        })
        print(f"daily={daily_order:2d}, weekly={weekly_order}  →  RMSE: {r:.2f}  |  MAE: {a:.2f}")
        del m, fc, pred_vals
        gc.collect()
    except Exception as e:
        print(f"Greška: {e}")

prophet_opt_df = pd.DataFrame(prophet_results_list).sort_values("RMSE")
display(prophet_opt_df)""",
    )

    set_cell(
        nb,
        58,
        """Komentar: Prophet dobro prepoznaje glatke trendove, sezonalnost i blagdane, ali kod satnih energetskih podataka često zaostaje za modelima koji izravno koriste lag značajke. Ovdje ručno podešavanje služi prije svega tome da provjerimo pomažu li dnevna sezonalnost i blagdani.""",
    )

    set_cell(
        nb,
        63,
        """rf = RandomForestRegressor(
    n_estimators=120,
    max_depth=15,
    min_samples_leaf=5,
    random_state=RANDOM_STATE,
    n_jobs=1
)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

rf_rmse = rmse(y_test, rf_pred)
rf_mae = mae(y_test, rf_pred)
print(f"RandomForest  →  RMSE: {rf_rmse:.2f}  |  MAE: {rf_mae:.2f}")

results_table.append({
    "Model": "RandomForestRegressor",
    "Parametri": "n_estimators=120, max_depth=15",
    "RMSE": round(rf_rmse, 2),
    "MAE": round(rf_mae, 2)
})""",
    )

    set_cell(
        nb,
        64,
        """xgb = XGBRegressor(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=RANDOM_STATE,
    n_jobs=1,
    tree_method="hist",
    verbosity=0
)
xgb.fit(X_train, y_train)
xgb_pred = xgb.predict(X_test)

xgb_rmse = rmse(y_test, xgb_pred)
xgb_mae = mae(y_test, xgb_pred)
print(f"XGBoost  →  RMSE: {xgb_rmse:.2f}  |  MAE: {xgb_mae:.2f}")

results_table.append({
    "Model": "XGBRegressor",
    "Parametri": "n_estimators=200, max_depth=5, lr=0.05",
    "RMSE": round(xgb_rmse, 2),
    "MAE": round(xgb_mae, 2)
})""",
    )

    set_cell(
        nb,
        65,
        """fig, ax = plt.subplots(figsize=(16, 5))

plot_ds = ds_test.values
ax.plot(ml_df.iloc[:ml_split]["ds"].values, y_train.values, label="Trening", color="steelblue", linewidth=0.5, alpha=0.7)
ax.plot(plot_ds, y_test.values, label="Test", color="black", linewidth=0.8)
ax.plot(plot_ds, rf_pred, label="RandomForest", color="orangered", linewidth=0.8, linestyle="--")
ax.plot(plot_ds, xgb_pred, label="XGBoost", color="limegreen", linewidth=0.8, linestyle=":")
ax.set_title("ML modeli")
ax.set_xlabel("Vrijeme")
ax.set_ylabel("Total_Consumption")
ax.legend()
formatiraj_x_os(ax)
plt.tight_layout()
plt.show()
plt.close(fig)""",
    )

    set_cell(
        nb,
        68,
        """perm_n = min(1000, len(X_test))
X_perm = X_test.iloc[:perm_n]
y_perm = y_test.iloc[:perm_n]

perm_rf = permutation_importance(
    rf, X_perm, y_perm,
    n_repeats=5, random_state=RANDOM_STATE, n_jobs=1
)

perm_xgb = permutation_importance(
    xgb, X_perm, y_perm,
    n_repeats=5, random_state=RANDOM_STATE, n_jobs=1
)

imp_rf = pd.DataFrame({
    "feature": feature_cols,
    "importance_mean": perm_rf.importances_mean,
    "importance_std": perm_rf.importances_std
}).sort_values("importance_mean", ascending=False)

imp_xgb = pd.DataFrame({
    "feature": feature_cols,
    "importance_mean": perm_xgb.importances_mean,
    "importance_std": perm_xgb.importances_std
}).sort_values("importance_mean", ascending=False)

print("Top 15 značajki – RandomForest")
display(imp_rf.head(15))
print("\\nTop 15 značajki – XGBoost")
display(imp_xgb.head(15))""",
    )

    set_cell(
        nb,
        69,
        """top_n = 15

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

top_rf = imp_rf.head(top_n)
ax1.barh(top_rf["feature"][::-1], top_rf["importance_mean"][::-1],
         xerr=top_rf["importance_std"][::-1], color="steelblue", alpha=0.8, capsize=3)
ax1.set_title("Permutation importance – RandomForest")
ax1.set_xlabel("Pad RMSE")

top_xgb = imp_xgb.head(top_n)
ax2.barh(top_xgb["feature"][::-1], top_xgb["importance_mean"][::-1],
         xerr=top_xgb["importance_std"][::-1], color="darkorange", alpha=0.8, capsize=3)
ax2.set_title("Permutation importance – XGBoost")
ax2.set_xlabel("Pad RMSE")

plt.tight_layout()
plt.show()
plt.close(fig)""",
    )

    set_cell(
        nb,
        71,
        """## 7. Dodatna usporedna vizualizacija

### 7.1 Scatter plot stvarno i predviđeno""",
    )

    set_cell(
        nb,
        78,
        """## 8. Finalna usporedba svih modela

### 8.1 Tablica rezultata""",
    )

    set_cell(
        nb,
        79,
        """final_df = pd.DataFrame(results_table)
final_df = final_df.sort_values("RMSE").reset_index(drop=True)

print("Finalna usporedba modela")
display(final_df.style
        .background_gradient(subset=["RMSE", "MAE"], cmap="RdYlGn_r")
        .set_properties(**{"text-align": "left"})
        .format({"RMSE": "{:.2f}", "MAE": "{:.2f}"}))""",
    )

    set_cell(
        nb,
        80,
        """fig, ax = plt.subplots(figsize=(12, 5))
x = range(len(final_df))
bars = ax.bar(x, final_df["RMSE"], color="steelblue", alpha=0.8, width=0.5)
ax.set_xticks(x)
ax.set_xticklabels(final_df["Model"], rotation=20, ha="right")
ax.set_title("Usporedba RMSE")
ax.set_ylabel("RMSE")
for bar, val in zip(bars, final_df["RMSE"]):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01 * final_df["RMSE"].max(),
            f"{val:.1f}", ha="center", va="bottom", fontsize=9)
plt.tight_layout()
plt.show()
plt.close(fig)""",
    )

    set_cell(
        nb,
        81,
        """### 8.2 Zaključna diskusija

#### Koji model je postigao najbolje rezultate?

XGBoost i RandomForest tipično dominiraju zahvaljujući bogatom skupu lag i rolling značajki koji izravno kodiraju sezonalnost i kratkoročne trendove. Za satne energetske podatke autokorelacijska struktura je vrlo jaka, pa modeli koji vide takve uzorke imaju jasnu prednost.

#### Koji je model najlakše interpretirati?

Exponential Smoothing je najintuitivniji jer jasno odvaja trend i sezonalnost. Prophet je također pregledan kroz svoje komponente. ARIMA je teorijski čist, ali često manje intuitivan za čitanje od prva dva pristupa. ML modeli su manje transparentni, iako permutation importance daje dobru sliku važnih značajki.

#### Preporuka za ovaj problem

Za kratkoročnu prognozu preporučujem XGBoost s lag značajkama jer daje vrlo dobar odnos točnosti i fleksibilnosti. Ako je važnija interpretacija od same preciznosti, Exponential Smoothing i Prophet su jednostavniji za objašnjenje.

#### Glavna ograničenja pristupa

1. Jedan kronološki split 70/30 nije stroga zamjena za walk-forward validaciju.
2. ML modeli ovdje predviđaju jedan korak unaprijed, pa bi za duže horizonte trebalo graditi drukčiju strategiju.
3. Ukupna agregirana potrošnja skriva razlike između pojedinih zgrada i njihovih profila.
4. Vremenske varijable su agregirane na razinu cijelog sustava, pa ne opisuju sve lokalne razlike.
5. Ako se obrasci potrošnje dugoročno promijene, model može izgubiti dio točnosti.""",
    )

    # globalni stilski popravci
    replace_all(nb, "---\n", "")
    replace_all(nb, "(kWh)", "")
    replace_all(nb, "Total_Consumption (kWh)", "Total_Consumption")
    replace_all(nb, "Datum", "Vrijeme")
    replace_all(nb, "predviđanje", "prognoza")
    replace_all(nb, "mieseci", "mjeseci")
    replace_all(nb, "potršnja", "potrošnja")
    replace_all(nb, "metereološke", "meteorološke")

    NB_PATH.write_text(json.dumps(nb, ensure_ascii=False))


if __name__ == "__main__":
    main()
