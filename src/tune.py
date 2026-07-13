import optuna
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit, cross_val_score

N_TRIALS = 50
N_CV_FOLDS = 5


def tune_lgbm(X_train: pd.DataFrame, y_train: pd.Series, n_trials: int = N_TRIALS) -> dict:
    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 1000),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 60),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "random_state": 42,
            "verbosity": -1,
        }
        model = lgb.LGBMRegressor(**params)
        tscv = TimeSeriesSplit(n_splits=N_CV_FOLDS)
        scores = cross_val_score(
            model, X_train, y_train, cv=tscv, scoring="neg_root_mean_squared_error"
        )
        return -scores.mean()

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"\nBest CV RMSE: {study.best_value:.4f}")
    print("Best params:")
    for k, v in study.best_params.items():
        print(f"  {k}: {v}")
    return study.best_params


if __name__ == "__main__":
    from src.clean import load_raw, clean
    from src.features import build_features
    from src.train import get_feature_matrix, TARGET
    from src.evaluate import temporal_split

    df = load_raw()
    df = clean(df)
    df = build_features(df)
    train_df, _ = temporal_split(df)
    X = get_feature_matrix(train_df)
    y = train_df[TARGET]

    best_params = tune_lgbm(X, y)
