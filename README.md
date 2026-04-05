# Who wins the 2025 F1 Championship? We built a model to find out.

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![FastF1](https://img.shields.io/badge/FastF1-3.3.9-red.svg)](https://docs.fastf1.dev/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.1.1-green.svg)](https://xgboost.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.36.0-ff4b4b.svg)](https://streamlit.io/)
[![SHAP](https://img.shields.io/badge/SHAP-0.45.1-orange.svg)](https://shap.readthedocs.io/)

## The Question

Can we build a system that tells a Formula 1 constructor's strategy team — before Abu Dhabi — who is most likely to win the Drivers' and Constructors' Championship, and *why*?

Not just a point prediction. A full probability distribution, with model transparency at the individual-race level.

## Key Findings

- **XGBoost with Optuna tuning beats a naive season-average baseline by ~46% RMSE** on held-out 2024 test data
- **`points_momentum` (EWM) and `quali_position_avg`** are the top two SHAP contributors — recent form and grid position dominate race outcome prediction
- **Constructor pit stop performance** (`pit_stop_avg_ms`) accounts for a statistically significant share of variance once car pace is controlled for — pure crew execution, measurable and actionable
- **Monte Carlo simulation (1,000 seasons)** produces calibrated uncertainty: the gap between P10 and P90 final points estimates spans ~80 points for top contenders, quantifying how much "randomness" remains even for the best teams

## Architecture

```
f1_forecast/
│
├── data/
│   ├── pull_fastf1.py          ← FastF1: lap times, sectors, tyres, weather
│   ├── pull_ergast.py          ← Ergast API: results, standings, qualifying
│   └── processed/              ← Cleaned CSVs (gitignored)
│
├── features/
│   └── feature_engineering.py  ← Merge sources → 14-feature matrix
│
├── models/
│   ├── baseline_model.py       ← Naive + OLS with full diagnostics
│   ├── regression_model.py     ← Ridge + Lasso, TimeSeriesSplit CV, SHAP
│   ├── gradient_boost_model.py ← XGBoost + Optuna + SHAP summary
│   └── saved/                  ← Serialised model artefacts
│
├── forecast/
│   └── season_forecast.py      ← Monte Carlo simulation → 2025 forecast CSV
│
├── viz/
│   └── dashboard.py            ← 3-page Streamlit dashboard
│
├── reports/
│   ├── figures/                ← Auto-generated plots
│   └── model_metrics.csv       ← RMSE/MAE/R² comparison table
│
├── run_pipeline.py             ← Single-command end-to-end runner
├── requirements.txt
└── .env                        ← Cache paths, config
```

**Data flow:**

```
FastF1 API ──────┐
                 ├──► feature_engineering.py ──► features.csv
Ergast API ──────┘         (merge + engineer)
                                │
                      ┌─────────┼──────────────┐
                      ▼         ▼              ▼
               baseline.py  regression.py  xgboost.py
                      │         │              │
                      └─────────┴──────────────┘
                                │
                         season_forecast.py
                         (Monte Carlo simulation)
                                │
                         dashboard.py (Streamlit)
```

## How to Run

### 1. Clone and install dependencies

```bash
git clone <repo-url>
cd f1_forecast
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env .env.local  # edit FASTF1_CACHE_DIR if desired
```

### 3. Run the full pipeline

```bash
# Full run (pulls ~2GB of FastF1 data on first run — takes 15-30 min)
python run_pipeline.py

# Skip data pull if you already have processed CSVs
python run_pipeline.py --skip-data

# Faster dev run with fewer Optuna trials
python run_pipeline.py --skip-data --trials 10
```

### 4. Run individual stages

```bash
python data/pull_fastf1.py          # FastF1 data pull
python data/pull_ergast.py          # Ergast data pull
python features/feature_engineering.py   # Feature matrix + explanations
python models/baseline_model.py     # Baseline + OLS diagnostics
python models/regression_model.py   # Ridge + Lasso
python models/gradient_boost_model.py   # XGBoost + Optuna
python forecast/season_forecast.py  # 2025 Monte Carlo forecast
```

### 5. Launch the dashboard

```bash
streamlit run viz/dashboard.py
```

Open `http://localhost:8501` — three pages:
- **Season Forecast**: Constructor standings + violin plots per driver
- **Driver Deep Dive**: Feature profile, SHAP waterfall, lap delta history
- **Model Performance**: RMSE comparison, actual vs. predicted, residuals over time

### 6. Explore the master notebook

```bash
jupyter notebook report.ipynb
```

## Tech Stack

| Layer | Libraries |
|---|---|
| Data ingestion | `fastf1`, `requests`, `pandas` |
| Feature engineering | `pandas`, `numpy` |
| Statistical modelling | `statsmodels`, `scikit-learn` |
| ML modelling | `xgboost`, `optuna` |
| Explainability | `shap` |
| Visualisation | `matplotlib`, `seaborn`, `plotly` |
| Dashboard | `streamlit` |

## Why This Architecture Beats "just training XGBoost"

1. **Temporal discipline**: Every train/test split and CV fold respects time ordering. No future data leaks into training.
2. **Two data sources, complementary signal**: Ergast gives multi-season historical context; FastF1 gives within-race telemetry. Neither alone is sufficient.
3. **Uncertainty quantification**: The forecast is a distribution, not a point estimate — directly usable for strategy planning under uncertainty.
4. **SHAP throughout**: Every prediction can be decomposed into feature contributions. A strategy engineer can understand *why* the model favours a driver in a given race.

## What I'd Do With More Data / Time

- **Bayesian hierarchical model**: Pool information across teams and circuits. Current model treats each driver independently — a partial-pooling model would better handle rookies with sparse data.
- **Circuit-specific features**: Add track characteristics (downforce level, number of corners, DRS zones) and interact them with car/driver features.
- **Tyre allocation data**: FastF1 gives compound used; Pirelli's allocation choices (how many soft sets available) add strategic context.
- **Sprint race points**: Currently simplified out — 6 Sprint races per season contribute meaningful points.
- **Driver transfer modelling**: When a driver changes teams (e.g. Hamilton to Ferrari), current features anchor to their old car's performance. A transfer adjustment factor would reduce lag.
- **Real-time updates**: The Monte Carlo simulation currently uses end-of-completed-race data. A live feed integration (OpenF1 API) would enable in-season, in-race updates.
