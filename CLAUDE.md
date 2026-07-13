# Box Office Opening-Weekend Prediction

## Goal

Predict  Total Box Office Gross, using ONLY information available
the day before theatrical release. Frame as greenlight/marketing decision support.

## Target

- log1p-transform revenue (heavy right skew)
- Inflation-adjust to constant dollars before modeling

## NON-NEGOTIABLE: Leakage discipline

For EVERY feature, ask "would I have this the day before release?" If no, drop it.

**BANNED (post-release signals):**

- TMDB `popularity`, `vote_count`, `vote_average`
- IMDb/Metacritic scores, any review or rating measured post-release
- Total domestic run, worldwide gross, opening weekend itself

**ALLOWED (pre-release signals):**

- Budget, franchise membership (`belongs_to_collection`)
- Cast/director track record from PRIOR films only (no future leakage)
- Genre, runtime, MPAA rating
- Release window (month, season, holiday proximity)
- Wikipedia pageviews or Google Trends in weeks BEFORE release date
- Opening-weekend competition (other films releasing same weekend)
- Production company / studio tier

**When engineering star/director power indices:**

- Only use films released BEFORE the target film's release date
- Window: e.g., last 5 films or last 9 years — be explicit and consistent

## Validation

- **Split by TIME, never randomly.** Train on films before cutoff year, test after.
- Report: RMSE on log revenue, MAE in real $, and "within 2x of actual, % of time"
- A claim of >90% accuracy is a red flag — check for leakage before celebrating

## Modeling rungs (always keep a working version)

1. Baseline: predict mean log-revenue; then budget-only linear regression
2. Regularized linear regression on engineered features (interpretable floor)
3. LightGBM / XGBoost (the workhorse on tabular data)
4. Quantile LightGBM for prediction intervals (output a range, not a point)
5. SHAP for explainability — studios want the WHY, not just the number

## Output framing

- Present as a range: "opens $35–55M with 80% confidence"
- Name where the model fails: breakout originals, franchise fatigue, marketing swings
- This is decision support, not a crystal ball

## Stack

Python, pandas, scikit-learn, lightgbm, shap, matplotlib/seaborn.
Data from TMDB API (free key at themoviedb.org).

## Conventions

- Notebooks for EDA only; reusable logic goes in `src/` as importable modules
- Every feature function must include a comment: # LEAKAGE-SAFE: `<reason>`
- `data/raw/` and `data/processed/` are gitignored
- Temporal cutoff for train/test split is defined in `src/evaluate.py` as a constant
