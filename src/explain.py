import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PLOTS_DIR = Path(__file__).parent.parent / "plots"


def compute_shap(models: dict, df: pd.DataFrame):
    from src.train import get_feature_matrix
    X = get_feature_matrix(df)
    explainer = shap.TreeExplainer(models["lgbm"])
    shap_values = explainer(X)
    return explainer, shap_values, X


def plot_summary(shap_values, max_display: int = 15):
    PLOTS_DIR.mkdir(exist_ok=True)
    plt.figure()
    shap.summary_plot(shap_values, max_display=max_display, show=False)
    plt.title("Feature impact on predicted log-revenue")
    plt.tight_layout()
    path = PLOTS_DIR / "shap_summary.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.show()


def plot_waterfall(shap_values, X: pd.DataFrame, idx: int, title: str = ""):
    PLOTS_DIR.mkdir(exist_ok=True)
    plt.figure()
    shap.plots.waterfall(shap_values[idx], max_display=12, show=False)
    if title:
        plt.title(title, fontsize=10)
    plt.tight_layout()
    safe_title = title.replace(" ", "_").replace("/", "-")[:40]
    path = PLOTS_DIR / f"shap_waterfall_{safe_title or idx}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.show()


if __name__ == "__main__":
    from src.clean import load_raw, clean
    from src.features import build_features
    from src.train import run_training, TARGET
    from src.evaluate import temporal_split

    df = load_raw()
    df = clean(df)
    df = build_features(df)
    train_df, test_df = temporal_split(df)
    models = run_training(train_df)

    print("Computing SHAP values on test set...")
    explainer, shap_values, X_test = compute_shap(models, test_df)

    plot_summary(shap_values)

    # Waterfall for the highest and lowest predicted films
    preds = models["lgbm"].predict(X_test)
    highest_idx = int(np.argmax(preds))
    lowest_idx = int(np.argmin(preds))

    test_df_reset = test_df.reset_index(drop=True)
    for idx, label in [(highest_idx, "highest"), (lowest_idx, "lowest")]:
        title = str(test_df_reset["title"].iloc[idx])
        print(f"\n{label.capitalize()} predicted film: {title}")
        print(f"  Predicted: ${np.expm1(preds[idx])/1e6:.0f}M")
        print(f"  Actual:    ${np.expm1(test_df_reset[TARGET].iloc[idx])/1e6:.0f}M")
        plot_waterfall(shap_values, X_test, idx, title=title)
