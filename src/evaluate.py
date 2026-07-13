import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Films before this year are training data and films from this year onward are test data
TEST_CUTOFF_YEAR = 2021

# Splits the data into train/test sets
def temporal_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = df[df["release_year"] < TEST_CUTOFF_YEAR].copy()
    test = df[df["release_year"] >= TEST_CUTOFF_YEAR].copy() 
    print(f"Train set: {len(train)} films | Test: {len(test)} films")
    return train, test

def evaluate(models: dict, test_df: pd.DataFrame) -> pd.DataFrame:
    from src.train import get_feature_matrix, TARGET
    X_test = get_feature_matrix(test_df)
    y_test = test_df[TARGET]
    y_test_dollars = np.expm1(y_test)

    results = []

    for name, model in [("baseline", models["baseline"]),
                        ("ridge", models["ridge"]),
                        ("lgbm", models["lgbm"])]:
        
        if name == "baseline":
            preds_log = np.full(len(y_test), model)
        else:
            preds_log = model.predict(X_test)

        preds_dollars = np.expm1(preds_log)
        rmse_log = float(np.sqrt(mean_squared_error(y_test, preds_log)))
        mae_dollars = float(mean_absolute_error(y_test_dollars, preds_dollars))
        ratio = np.maximum(preds_dollars, y_test_dollars) / np.minimum(preds_dollars, y_test_dollars)
        within_2x = float((ratio <= 2.0).mean())

        results.append({
            "model": name,
            "rmse_log": round(rmse_log, 4),
            "mae_dollars": round(mae_dollars / 1e6, 2),
            "within_2x_pct": round(within_2x * 100, 1),
        })

    return pd.DataFrame(results)


def evaluate_intervals(models: dict, test_df: pd.DataFrame) -> None:
    from src.train import get_feature_matrix, TARGET
    X_test = get_feature_matrix(test_df)
    y_test_dollars = np.expm1(test_df[TARGET])

    p05 = np.expm1(models["quantile_models"][0.05].predict(X_test))
    p50 = np.expm1(models["quantile_models"][0.5].predict(X_test))
    p95 = np.expm1(models["quantile_models"][0.95].predict(X_test))

    # enforce monotonicity — independent quantile models can cross
    p05 = np.minimum(p05, p50)
    p95 = np.maximum(p95, p50)

    coverage = float(((y_test_dollars >= p05) & (y_test_dollars <= p95)).mean())
    median_width = float(np.median(p95 - p05))

    print(f"\nInterval evaluation (p05–p95):")
    print(f"  Coverage:      {coverage*100:.1f}%  (target: ~80%)")
    print(f"  Median width:  ${median_width/1e6:.0f}M")
    sample = test_df.sample(n=min(20, len(test_df))).reset_index(drop=True)
    X_sample = get_feature_matrix(sample)
    s_p05 = np.expm1(models["quantile_models"][0.05].predict(X_sample))
    s_p50 = np.expm1(models["quantile_models"][0.5].predict(X_sample))
    s_p95 = np.expm1(models["quantile_models"][0.95].predict(X_sample))
    s_p05 = np.minimum(s_p05, s_p50)
    s_p95 = np.maximum(s_p95, s_p50)
    s_actual = np.expm1(sample[TARGET].values)

    print(f"\nSample predictions (20 random test films):")
    print(f"  {'Title':<35}  {'Actual':>9}  {'P05':>9}  {'P50':>9}  {'P95':>9}  {'In range':>8}")
    for i in range(len(sample)):
        title = str(sample["title"].iloc[i])[:34]
        actual = s_actual[i]
        in_range = "yes" if s_p05[i] <= actual <= s_p95[i] else "no"
        print(f"  {title:<35}  ${actual/1e6:>7.1f}M  ${s_p05[i]/1e6:>7.1f}M  ${s_p50[i]/1e6:>7.1f}M  ${s_p95[i]/1e6:>7.1f}M  {in_range:>8}")


if __name__ == "__main__":
    from src.clean import load_raw, clean
    from src.features import build_features
    from src.train import run_training

    df = load_raw()
    df = clean(df)
    df = build_features(df)
    train_df, test_df = temporal_split(df)
    models = run_training(train_df)
    results = evaluate(models, test_df)
    print(results.to_string(index=False))
    evaluate_intervals(models, test_df)

        
       
