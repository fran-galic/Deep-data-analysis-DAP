# Deep Data Analysis: Energy Consumption

Course project for **Deep Data Analysis (Dubinska analiza podataka)** at the
University of Zagreb Faculty of Electrical Engineering and Computing (FER),
academic year 2025/2026.

The repository follows a complete data-mining workflow on real building-energy
data: exploratory analysis, data quality assessment, feature engineering,
interpretable classification, time-series forecasting, and deep learning. The
work was developed for the Kaggle project
[Predikcija potrošnje energije](https://www.kaggle.com/competitions/predikcija-potrosnje-energije).

## Course context

Deep Data Analysis is a graduate-level elective concerned with extracting
reliable and useful knowledge from complex datasets. The course covers data
collection and preprocessing, feature selection, imbalanced learning, ensemble
methods, interpretable models, model explainability, temporal data, association
rules, and applied deep learning. The practical emphasis is on selecting methods
that fit the problem, evaluating them appropriately, and explaining the results.

Course leads: Alan Jović and Nikolina Frid. Laboratory teaching: Eda Jovičić,
Jana Faber, and Saša Kendjel.

## Data and project goal

The project uses three source tables that must be cleaned, validated, and joined
into analysis-ready datasets:

| File | Contents |
| --- | --- |
| `buildings.csv` | Building metadata, including use, size, age, and location |
| `weather_data.csv` | Timestamped weather measurements by site |
| `consumption.csv` | Timestamped energy readings by building and meter |

Meter identifiers represent electricity (`0`), chilled water (`1`), steam (`2`),
and hot water (`3`). The work addresses two related problems: distinguishing
residential from non-residential buildings and forecasting total hourly
electricity consumption across all buildings.

The raw datasets are distributed through Kaggle and are intentionally excluded
from version control.

## Laboratory notebooks

| Notebook | Focus | Main contribution |
| --- | --- | --- |
| [01 — Exploratory data analysis](notebooks/01_exploratory_data_analysis.ipynb) | Data understanding and validation | Builds the combined dataset; examines dimensions, missing values, duplicates, impossible values, feature distributions, meter-level consumption, weather relationships, seasonality, building-use categories, and the highest-consumption day in 2016. |
| [02 — Feature engineering, rules, and ensembles](notebooks/02_feature_engineering_rules_and_ensembles.ipynb) | Residential-building classification | Handles class imbalance, compares Gaussian NB, logistic regression, random forest, and XGBoost with cross-validation, adds domain and historical features, applies wrapper selection, explains the ensemble with SHAP, and derives interpretable RIPPER rules. |
| [03 — Time-series forecasting](notebooks/03_time_series_forecasting.ipynb) | Hourly electricity forecasting | Constructs `Total_Consumption`, preserves chronological order, and compares exponential smoothing, ARIMA/SARIMA, Prophet, random forest, and XGBoost using RMSE and MAE. It also analyzes permutation importance and forecast errors over time. |
| [04 — Deep learning](notebooks/04_deep_learning_forecasting.ipynb) | Sequence-based forecasting | Converts the same hourly signal into historical windows, evaluates InceptionTime and LSTM models, uses early stopping and hyperparameter tuning, and compares the best deep model with the strongest conventional model. |

Together, the notebooks move from understanding raw observations to constructing
features, interpreting decisions, and comparing statistical, machine-learning,
and deep-learning approaches under a consistent evaluation setup.

## Repository structure

```text
.
├── notebooks/               # Final project notebooks in submission order
│   └── archive/             # Earlier notebook versions retained for reference
├── reviews/                 # Peer-review source notebooks and written reviews
├── scripts/                 # Development, experiment, and notebook-generation helpers
│   └── archive/             # Superseded one-off development helpers
├── results/                 # Lightweight experiment summaries produced during development
├── data/                    # Local Kaggle data; ignored by Git
├── pyproject.toml           # Python project and dependency specification
└── uv.lock                  # Reproducible dependency lock file
```

The `reviews/` directory documents the peer-review component of the course. The
main notebooks remain self-contained and can be read independently of the
development scripts and intermediate result summaries.

## Local setup

Python 3.11 or newer and [uv](https://docs.astral.sh/uv/) are recommended:

```bash
uv sync
```

For local experiments, place the three CSV files in `data/raw/`. Supporting
scripts use that location, while the submitted notebooks retain their
Kaggle-oriented data-loading logic. Large datasets, caches, logs, and local
environment files are excluded from the repository.

The environment includes pandas, NumPy, scikit-learn, imbalanced-learn, XGBoost,
statsmodels, Prophet, SHAP, Wittgenstein, and PyTorch. Notebook-specific packages
used only in Kaggle are installed within the relevant notebook when needed.

## Project format

The semester project consists of four documented notebooks and peer reviews of
other students' work. Each notebook is written as an analytical narrative:
decisions are motivated, results are interpreted, and conclusions are connected
to the original question rather than presented as isolated code output.

## Citation

Eda Jovičić, Jana Faber, and Nikolina Frid. *Predikcija potrošnje energije*.
Kaggle, 2026. https://kaggle.com/competitions/predikcija-potrosnje-energije
