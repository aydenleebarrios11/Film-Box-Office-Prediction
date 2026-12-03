# Film Box Office Prediction Model

A machine learning pipeline that predicts worldwide box office gross using only information available before a film's theatrical release. The pipeline collects roughly 5,000 films from TMDB in descending order of revenue. The evaluation therefore describes this higher-grossing sample.

[View the saved forecast chart](Forecast_examples.ipynb) · [Open the demo in Colab](https://colab.research.google.com/github/aydenleebarrios11/Film-Box-Office-Prediction/blob/main/Forecast_examples.ipynb) · [Download the example data](examples/sample_predictions.csv)

The demo includes all eight example forecasts. You can view the chart immediately or rerun it without a TMDB key or local data folders.

---

## Goal

Predict total worldwide gross (inflation-adjusted to 2023 dollars) using pre-release signals only — budget, franchise membership, cast/director track record, genre, studio tier, MPAA rating, and release timing. Observed grosses provide the training targets and evaluation outcomes.

---

## Results

| Model    | RMSE (log) | MAE      | Within 2x |
|----------|------------|----------|-----------|
| Baseline | 1.24       | $156M    | 33.1%     |
| Ridge    | 0.87       | $253M    | 56.0%     |
| LightGBM | **0.82**   | **$112M**| **61.9%** |

**Prediction intervals (p05–p95):** 74.9% of test films fall within the model's prediction interval, with a median interval width of $262M.

The model outputs a range rather than a single number — e.g. *"Avatar: Fire and Ash is projected to gross $406M–$2.6B worldwide"* (actual: $1.49B ✓).

---

## Sample Predictions (Test Set: 2021+)

| Film | Actual | P05 | P50 | P95 | In Range |
|------|--------|-----|-----|-----|----------|
| Avatar: Fire and Ash | $1,490M | $406M | $1,402M | $2,631M | ✓ |
| Zootopia 2 | $1,868M | $182M | $603M | $1,166M | ✗ |
| Captain America: BNW | $415M | $258M | $658M | $1,010M | ✓ |
| Alien: Romulus | $340M | $59M | $146M | $481M | ✓ |
| Sing 2 | $459M | $104M | $456M | $1,161M | ✓ |
| Strange World | $77M | $152M | $328M | $915M | ✗ |
| Cocaine Bear | $88M | $32M | $109M | $243M | ✓ |
| The Fabelmans | $48M | $27M | $96M | $394M | ✓ |

---

## Key Findings (SHAP Analysis)

Feature importance ranked by impact on predictions:

1. **Budget** — the single strongest predictor by a wide margin. High-budget films push predictions up significantly; the effect is non-linear and dominates all other features.
2. **Franchise membership** — being part of a collection/series adds a consistent boost to predicted revenue.
3. **Runtime** — longer films tend to gross more; blockbusters average 2+ hours.
4. **Major studio backing** — films from the major studios consistently outperform independents.
5. **Budget known** — when budget data is missing and must be imputed, the model penalizes the prediction. Unknown-budget films are typically smaller productions.
6. **Animation genre** — animated films consistently outperform other genres relative to their budget.
7. **Romance / Drama genres** — both pull predicted revenue down.
8. **Director and actor star power** — positive effect, but smaller than expected. Franchise membership and budget dominate over individual talent.

---

## Where the Model Fails

- **Overprediction** — *Strange World* grossed $77M, below the model’s $152M lower bound. The forecast shows the size of the miss; it does not establish what caused it.
- **Breakout mega-sequels** — *Zootopia 2* grossed $1.87B, blowing past the $1.17B upper bound. Unprecedented demand for returning IP is hard to predict from training data.
- **Breakout originals** — films with no franchise history, unknown directors, and modest budgets that massively overperform.
- **Marketing swings** — viral campaigns or controversies that shift audience behavior in ways not captured by pre-release data.

---

## Setup

**1. Clone the repo and create a virtual environment:**
```bash
git clone https://github.com/aydenleebarrios11/Film-Box-Office-Prediction.git
cd Film-Box-Office-Prediction
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**2. Add your TMDB API key:**

Create a `.env` file in the project root:
```
TMDB_API_KEY=your_key_here
```
Free API key at [themoviedb.org](https://www.themoviedb.org/settings/api)

---

## Running the Pipeline

```bash
# 1. Pull ~5,000 top-grossing films from TMDB
python -m src.data_pull

# 2. Clean data and inflation-adjust to 2023 dollars
python -m src.clean

# 3. Engineer features (genre dummies, star power, studio tier, etc.)
python -m src.features

# 4. Train all models (baseline, ridge, LightGBM, quantile)
python -m src.train

# 5. Evaluate on held-out test set (2021+)
python -m src.evaluate

# 6. Generate SHAP explainability plots
python -m src.explain

# 7. (Optional) Run Optuna hyperparameter search
python -m src.tune
```

---

## Pipeline Architecture

```
data_pull.py  →  clean.py  →  features.py  →  train.py  →  evaluate.py
  TMDB API       Filter &      Genre dummies    Baseline     RMSE / MAE
  ~5,000 films   inflate to    Star power       Ridge        within-2x
                 2023 dollars  Studio tier      LightGBM     interval
                               MPAA encoding    Quantile     coverage
                                                models
```

---

## Leakage Discipline

Every feature is verified against: *"would I have this the day before release?"*

**Banned:** TMDB popularity scores, vote counts, review scores, any post-release signal.

**Allowed:** Budget, franchise history, cast/director track record from prior films only, genre, MPAA rating, studio, release timing.

The train/test split is **temporal only** — the evaluation trains on films released before 2021 and tests on releases from 2021 onward. Random splitting is never used.

---

## Stack

Python · pandas · scikit-learn · LightGBM · Optuna · SHAP · matplotlib · TMDB API
