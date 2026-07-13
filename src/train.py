import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import lightgbm as lgb

FEATURE_COLS = [
    "budget", "budget_known", "runtime", "belongs_to_collection",
    "is_major_studio", "actor_star_power", "director_star_power",
    "release_year", "release_month", "mpaa_encoded",
]

TARGET = "log_revenue"
QUANTILES = [0.05, 0.5, 0.95]

# Keep the following genres only 
def get_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    genre_cols = [c for c in df.columns if c in [
        "Action", "Adventure", "Animation", "Comedy", "Crime",
        "Documentary", "Drama", "Family", "Fantasy", "History",
        "Horror", "Music", "Mystery", "Romance", "Science Fiction",
        "Thriller", "War", "Western",
    ]]
    cols = FEATURE_COLS + genre_cols
    return df[cols].copy()

# Training Functions
def train_baseline(y_train: pd.Series) -> float:
    return y_train.mean()


def train_ridge(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=10.0)),
    ])
    model.fit(X_train, y_train)
    return model


def train_lgbm(X_train: pd.DataFrame, y_train: pd.Series) -> lgb.LGBMRegressor:
    model = lgb.LGBMRegressor(
        n_estimators=520,
        learning_rate=0.016402788861253938,
        num_leaves=37,
        min_child_samples=53,
        subsample=0.7236632825548196,
        colsample_bytree=0.8615667425745349,
        random_state=42,
    )
    model.fit(X_train, y_train)
    return model


def train_lgbm_quantile(
    X_train: pd.DataFrame, y_train: pd.Series, quantile: float
) -> lgb.LGBMRegressor:
    model = lgb.LGBMRegressor(
        objective="quantile",
        alpha=quantile,
        n_estimators=520,
        learning_rate=0.016402788861253938,
        num_leaves=37,
        min_child_samples=53,
        subsample=0.7236632825548196,
        colsample_bytree=0.8615667425745349,
        random_state=42,
    )
    model.fit(X_train, y_train)
    return model

# This runs all the training steps and returns the trained models and feature columns 
def run_training(train_df: pd.DataFrame) -> dict:
    X = get_feature_matrix(train_df)
    y = train_df[TARGET]

    baseline = train_baseline(y)
    ridge = train_ridge(X, y)
    lgbm = train_lgbm(X, y)
    quantile_models = {q: train_lgbm_quantile(X, y, q) for q in QUANTILES}

    return {
        "baseline": baseline,
        "ridge": ridge,
        "lgbm": lgbm,
        "quantile_models": quantile_models,
        "feature_cols": list(X.columns),
    }


if __name__ == "__main__":
    from src.clean import load_raw, clean
    from src.features import build_features
    from src.evaluate import temporal_split

    df = load_raw()
    df = clean(df)
    df = build_features(df)
    train_df, test_df = temporal_split(df)
    models = run_training(train_df)
    print("Models trained:", list(models.keys()))
    print("Feature count:", len(models["feature_cols"]))

