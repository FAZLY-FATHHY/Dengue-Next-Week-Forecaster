#!/usr/bin/env python3
"""MSc-style dengue regression assignment script (XGBoost + SHAP)."""

from __future__ import annotations

import argparse
import os
import random
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import sklearn
import xgboost
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor


EXPECTED_COLUMNS = ["year", "week", "start.date", "end.date", "district", "cases"]
ROLLING_FEATURES = [
    "rolling_mean_4",
    "rolling_mean_8",
    "rolling_std_4",
    "rolling_std_8",
    "rolling_max_4",
    "rolling_min_4",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict next-week dengue cases by district with XGBoost and SHAP."
    )
    parser.add_argument(
        "--csv-path",
        type=str,
        default="srilanka_dengue_weekly.csv",
        help="Path to CSV dataset (default: srilanka_dengue_weekly.csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs_dengue",
        help="Directory for plots and artifacts (default: outputs_dengue).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument(
        "--n-iter",
        type=int,
        default=25,
        help="RandomizedSearchCV iterations (default: 25).",
    )
    parser.add_argument(
        "--max-shap-samples",
        type=int,
        default=1000,
        help="Maximum test rows for SHAP global plots (default: 1000).",
    )
    return parser.parse_args()


def set_reproducibility(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def print_package_versions() -> None:
    print("Package versions:")
    print(f"  pandas:   {pd.__version__}")
    print(f"  numpy:    {np.__version__}")
    print(f"  sklearn:  {sklearn.__version__}")
    print(f"  xgboost:  {xgboost.__version__}")
    print(f"  shap:     {shap.__version__}")


def safe_mape(y_true: pd.Series | np.ndarray, y_pred: np.ndarray, epsilon: float = 1e-8) -> float:
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    denom = np.where(np.abs(y_true_arr) < epsilon, np.nan, np.abs(y_true_arr))
    mape = np.abs((y_true_arr - y_pred_arr) / denom)
    return float(np.nanmean(mape) * 100.0)


def regression_metrics(y_true: pd.Series | np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    mape = safe_mape(y_true, y_pred)
    return {"MAE": float(mae), "RMSE": float(rmse), "R2": float(r2), "MAPE": float(mape)}


def load_and_validate_data(csv_path: str) -> pd.DataFrame:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. "
            "Upload/place srilanka_dengue_weekly.csv in the runtime working directory."
        )

    df = pd.read_csv(path)
    if list(df.columns) != EXPECTED_COLUMNS:
        raise ValueError(
            f"Column mismatch. Expected exactly {EXPECTED_COLUMNS}, got {list(df.columns)}"
        )

    df["start.date"] = pd.to_datetime(df["start.date"], errors="coerce")
    df["end.date"] = pd.to_datetime(df["end.date"], errors="coerce")
    if df[["start.date", "end.date"]].isna().any().any():
        raise ValueError("Date parsing failed for start.date or end.date.")

    df = df.sort_values(["district", "start.date"]).reset_index(drop=True)

    print("\n=== Dataset: Data Loading & Validation ===")
    print("Shape:", df.shape)
    print("\nHead:")
    print(df.head())
    print("\nDtypes:")
    print(df.dtypes)
    print("\nMissing values summary:")
    print(df.isna().sum())
    return df


def build_regression_dataset(df: pd.DataFrame, output_dir: str) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    feature_df = df.copy()
    grp = feature_df.groupby("district", group_keys=False)

    # Target is next week cases per district.
    feature_df["target"] = grp["cases"].shift(-1)

    for lag in range(1, 9):
        feature_df[f"lag_{lag}"] = grp["cases"].shift(lag)

    # Leakage-safe rolling stats: shift(1) means only history up to t-1 is used.
    shifted_cases = grp["cases"].shift(1)
    feature_df["rolling_mean_4"] = (
        shifted_cases.groupby(feature_df["district"])
        .rolling(window=4, min_periods=4)
        .mean()
        .reset_index(level=0, drop=True)
    )
    feature_df["rolling_mean_8"] = (
        shifted_cases.groupby(feature_df["district"])
        .rolling(window=8, min_periods=8)
        .mean()
        .reset_index(level=0, drop=True)
    )
    feature_df["rolling_std_4"] = (
        shifted_cases.groupby(feature_df["district"])
        .rolling(window=4, min_periods=4)
        .std()
        .reset_index(level=0, drop=True)
    )
    feature_df["rolling_std_8"] = (
        shifted_cases.groupby(feature_df["district"])
        .rolling(window=8, min_periods=8)
        .std()
        .reset_index(level=0, drop=True)
    )
    feature_df["rolling_max_4"] = (
        shifted_cases.groupby(feature_df["district"])
        .rolling(window=4, min_periods=4)
        .max()
        .reset_index(level=0, drop=True)
    )
    feature_df["rolling_min_4"] = (
        shifted_cases.groupby(feature_df["district"])
        .rolling(window=4, min_periods=4)
        .min()
        .reset_index(level=0, drop=True)
    )

    feature_df["week_of_year"] = feature_df["start.date"].dt.isocalendar().week.astype(int)
    feature_df["month"] = feature_df["start.date"].dt.month
    feature_df["quarter"] = feature_df["start.date"].dt.quarter

    feature_df["week_sin"] = np.sin(2 * np.pi * feature_df["week_of_year"] / 52.0)
    feature_df["week_cos"] = np.cos(2 * np.pi * feature_df["week_of_year"] / 52.0)
    feature_df["month_sin"] = np.sin(2 * np.pi * feature_df["month"] / 12.0)
    feature_df["month_cos"] = np.cos(2 * np.pi * feature_df["month"] / 12.0)

    feature_df = feature_df.dropna().reset_index(drop=True)
    feature_df = feature_df.sort_values(["start.date", "year", "week", "district"]).reset_index(drop=True)

    labeled_df = feature_df.copy()
    encoded_df = pd.get_dummies(feature_df, columns=["district"], drop_first=False)

    encoded_df.to_csv(os.path.join(output_dir, "processed_dataset.csv"), index=False)

    exclude_cols = ["target", "start.date", "end.date"]
    feature_cols = [c for c in encoded_df.columns if c not in exclude_cols]

    print("\n=== Feature Engineering ===")
    print("Final feature count:", len(feature_cols))
    print("Final feature list:")
    print(feature_cols)
    print("\nLeakage check: rolling features use cases.shift(1), so only past data contributes.")

    return encoded_df, labeled_df, feature_cols


def split_time_aware(
    encoded_df: pd.DataFrame,
    labeled_df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame, pd.DataFrame]:
    unique_dates = np.array(sorted(encoded_df["start.date"].unique()))
    if len(unique_dates) < 5:
        raise ValueError("Not enough unique dates for robust 80/20 time split.")

    split_idx = int(len(unique_dates) * 0.8)
    split_idx = min(max(split_idx, 1), len(unique_dates) - 1)
    split_date = unique_dates[split_idx - 1]

    train_mask = encoded_df["start.date"] <= split_date
    test_mask = encoded_df["start.date"] > split_date

    train_df = encoded_df.loc[train_mask].reset_index(drop=True)
    test_df = encoded_df.loc[test_mask].reset_index(drop=True)
    train_meta = labeled_df.loc[train_mask].reset_index(drop=True)
    test_meta = labeled_df.loc[test_mask].reset_index(drop=True)

    x_train = train_df[feature_cols].copy()
    y_train = train_df["target"].copy()
    x_test = test_df[feature_cols].copy()
    y_test = test_df["target"].copy()

    print("\n=== Time-aware Split ===")
    print(f"Split boundary date: {pd.to_datetime(split_date).date()}")
    print("Train shape:", x_train.shape)
    print("Test shape:", x_test.shape)
    print("Train date range:", train_df["start.date"].min().date(), "->", train_df["start.date"].max().date())
    print("Test date range:", test_df["start.date"].min().date(), "->", test_df["start.date"].max().date())

    return x_train, x_test, y_train, y_test, train_meta, test_meta


def train_baselines(
    x_train: pd.DataFrame, y_train: pd.Series, x_test: pd.DataFrame, y_test: pd.Series, seed: int
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    results: dict[str, Any] = {}
    preds: dict[str, np.ndarray] = {}

    ridge_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=1.0)),
        ]
    )
    ridge_model.fit(x_train, y_train)
    y_pred_ridge = ridge_model.predict(x_test)
    results["Ridge"] = regression_metrics(y_test, y_pred_ridge)
    preds["Ridge"] = y_pred_ridge

    rf_model = RandomForestRegressor(
        n_estimators=300,
        random_state=seed,
        n_jobs=-1,
    )
    rf_model.fit(x_train, y_train)
    y_pred_rf = rf_model.predict(x_test)
    results["RandomForest"] = regression_metrics(y_test, y_pred_rf)
    preds["RandomForest"] = y_pred_rf

    return results, preds


def tune_and_train_xgboost(
    x_train: pd.DataFrame, y_train: pd.Series, seed: int, n_iter: int
) -> tuple[XGBRegressor, dict[str, Any]]:
    model = XGBRegressor(
        objective="reg:squarederror",
        random_state=seed,
        n_jobs=-1,
    )
    params = {
        "n_estimators": [200, 300, 400, 500, 700, 900],
        "max_depth": [3, 4, 5, 6, 8, 10],
        "learning_rate": [0.01, 0.03, 0.05, 0.08, 0.1, 0.15],
        "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
        "min_child_weight": [1, 2, 3, 5, 7, 10],
        "reg_alpha": [0.0, 0.01, 0.1, 1.0, 5.0],
        "reg_lambda": [0.5, 1.0, 2.0, 5.0, 10.0],
    }

    n_splits = min(5, max(2, len(x_train) // 50))
    if n_splits >= len(x_train):
        n_splits = max(2, len(x_train) - 1)
    tscv = TimeSeriesSplit(n_splits=n_splits)

    try:
        search = RandomizedSearchCV(
            estimator=model,
            param_distributions=params,
            n_iter=n_iter,
            scoring="neg_root_mean_squared_error",
            cv=tscv,
            random_state=seed,
            n_jobs=-1,
            verbose=1,
        )
        search.fit(x_train, y_train)
        best_model: XGBRegressor = search.best_estimator_
        best_params = search.best_params_
    except Exception as exc:
        print(f"Tuning failed ({exc}). Falling back to default XGBoost model.")
        best_model = model.fit(x_train, y_train)
        best_params = best_model.get_params()

    return best_model, best_params


def run_ablation_no_rolling(
    base_model: XGBRegressor,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    feature_cols: list[str],
    seed: int,
) -> tuple[dict[str, float], np.ndarray]:
    cols = [c for c in feature_cols if c not in ROLLING_FEATURES]
    x_train_no_roll = train_df[cols]
    x_test_no_roll = test_df[cols]

    model = XGBRegressor(
        objective="reg:squarederror",
        random_state=seed,
        n_jobs=-1,
        n_estimators=base_model.get_params().get("n_estimators", 400),
        max_depth=base_model.get_params().get("max_depth", 5),
        learning_rate=base_model.get_params().get("learning_rate", 0.05),
        subsample=base_model.get_params().get("subsample", 0.8),
        colsample_bytree=base_model.get_params().get("colsample_bytree", 0.8),
        min_child_weight=base_model.get_params().get("min_child_weight", 1),
        reg_alpha=base_model.get_params().get("reg_alpha", 0.0),
        reg_lambda=base_model.get_params().get("reg_lambda", 1.0),
    )
    model.fit(x_train_no_roll, y_train)
    pred = model.predict(x_test_no_roll)
    return regression_metrics(y_test, pred), pred


def plot_evaluation(test_meta: pd.DataFrame, y_pred_xgb: np.ndarray, output_dir: str) -> None:
    plot_df = test_meta[["start.date", "district", "target"]].copy()
    plot_df["pred_xgb"] = y_pred_xgb
    plot_df = plot_df.sort_values(["district", "start.date"]).reset_index(drop=True)

    district_choice = (
        plot_df.groupby("district")["target"].sum().sort_values(ascending=False).index[0]
    )
    district_df = plot_df[plot_df["district"] == district_choice].sort_values("start.date")
    n_weeks = min(40, len(district_df))
    district_df = district_df.tail(n_weeks)

    residuals = plot_df["target"] - plot_df["pred_xgb"]

    fig, axes = plt.subplots(1, 3, figsize=(20, 5))

    axes[0].plot(district_df["start.date"], district_df["target"], label="Actual", linewidth=2)
    axes[0].plot(district_df["start.date"], district_df["pred_xgb"], label="Predicted", linewidth=2)
    axes[0].set_title(f"Actual vs Predicted (Last {n_weeks} Weeks) - {district_choice}")
    axes[0].set_xlabel("Week Start Date")
    axes[0].set_ylabel("Next-week Cases")
    axes[0].tick_params(axis="x", rotation=45)
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].hist(residuals, bins=30, edgecolor="black")
    axes[1].set_title("Residual Histogram (XGBoost)")
    axes[1].set_xlabel("Residual")
    axes[1].set_ylabel("Frequency")
    axes[1].grid(alpha=0.3)

    axes[2].scatter(plot_df["pred_xgb"], residuals, alpha=0.6)
    axes[2].axhline(0, color="red", linestyle="--")
    axes[2].set_title("Residuals vs Predicted")
    axes[2].set_xlabel("Predicted")
    axes[2].set_ylabel("Residual")
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(output_dir, "evaluation_plots.png")
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"Saved evaluation plots: {out_path}")


def plot_correlation_heatmap(train_df: pd.DataFrame, feature_cols: list[str], output_dir: str) -> None:
    num_cols = [c for c in feature_cols if np.issubdtype(train_df[c].dtype, np.number)]
    corr_df = train_df[num_cols + ["target"]].copy()
    corr_with_target = corr_df.corr(numeric_only=True)["target"].abs().sort_values(ascending=False)
    top_features = corr_with_target.head(20).index.tolist()
    corr_top = corr_df[top_features].corr(numeric_only=True)

    plt.figure(figsize=(10, 8))
    plt.imshow(corr_top.values, aspect="auto")
    plt.title("Correlation Heatmap (Top 20 Features)")
    plt.colorbar(label="Correlation")
    plt.xticks(range(len(top_features)), top_features, rotation=90)
    plt.yticks(range(len(top_features)), top_features)
    plt.tight_layout()
    out_path = os.path.join(output_dir, "feature_correlation_heatmap.png")
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"Saved correlation heatmap: {out_path}")


def run_shap_analysis(
    model: XGBRegressor,
    x_test: pd.DataFrame,
    y_pred_xgb: np.ndarray,
    output_dir: str,
    seed: int,
    max_shap_samples: int,
) -> pd.DataFrame:
    sample_size = min(max_shap_samples, len(x_test))
    if sample_size < 1:
        raise ValueError("No test rows available for SHAP analysis.")

    rng = np.random.default_rng(seed)
    sample_idx = rng.choice(len(x_test), size=sample_size, replace=False)
    x_shap = x_test.iloc[sample_idx].copy()

    explainer = shap.TreeExplainer(model)
    shap_values_raw = explainer.shap_values(x_shap)
    shap_values = np.array(shap_values_raw)
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 0]

    plt.figure()
    shap.summary_plot(shap_values, x_shap, show=False)
    summary_path = os.path.join(output_dir, "shap_summary_beeswarm.png")
    plt.tight_layout()
    plt.savefig(summary_path, dpi=180, bbox_inches="tight")
    plt.close()

    try:
        plt.figure()
        shap.bar_plot(
            np.abs(shap_values).mean(axis=0),
            feature_names=x_shap.columns.tolist(),
            max_display=20,
            show=False,
        )
        plt.tight_layout()
    except Exception:
        plt.figure()
        shap.summary_plot(shap_values, x_shap, plot_type="bar", show=False)
        plt.tight_layout()
    bar_path = os.path.join(output_dir, "shap_bar_mean_abs.png")
    plt.savefig(bar_path, dpi=180, bbox_inches="tight")
    plt.close()

    local_idx = int(np.argmax(y_pred_xgb))
    x_local = x_test.iloc[local_idx : local_idx + 1]
    shap_local_raw = explainer.shap_values(x_local)
    shap_local = np.array(shap_local_raw).reshape(-1)
    expected_value = explainer.expected_value
    if isinstance(expected_value, (list, np.ndarray)):
        expected_value = float(np.array(expected_value).reshape(-1)[0])
    else:
        expected_value = float(expected_value)

    local_explanation = shap.Explanation(
        values=shap_local,
        base_values=expected_value,
        data=x_local.values.reshape(-1),
        feature_names=x_test.columns.tolist(),
    )
    shap.waterfall_plot(local_explanation, max_display=15)
    waterfall_path = os.path.join(output_dir, "shap_waterfall_highest_pred.png")
    plt.tight_layout()
    plt.savefig(waterfall_path, dpi=180, bbox_inches="tight")
    plt.close()

    importance_df = pd.DataFrame(
        {
            "feature": x_shap.columns,
            "mean_abs_shap": np.abs(shap_values).mean(axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False)

    explanation_lines = [
        "SHAP Dengue Interpretation (Top Drivers)",
        "=" * 40,
    ]
    for _, row in importance_df.head(10).iterrows():
        explanation_lines.append(f"- {row['feature']}: mean(|SHAP|)={row['mean_abs_shap']:.6f}")
    explanation_lines.extend(
        [
            "",
            "Interpretation:",
            "- Strong lag/rolling features indicate temporal persistence in dengue dynamics.",
            "- Seasonal encodings capture within-year transmission cycles.",
            "- District dummy variables capture persistent geographic heterogeneity.",
        ]
    )

    interpretation_path = os.path.join(output_dir, "shap_interpretation.txt")
    with open(interpretation_path, "w", encoding="utf-8") as f:
        f.write("\n".join(explanation_lines))

    print(f"Saved SHAP summary plot: {summary_path}")
    print(f"Saved SHAP bar plot: {bar_path}")
    print(f"Saved SHAP waterfall plot: {waterfall_path}")
    print(f"Saved SHAP interpretation: {interpretation_path}")

    return importance_df


def print_conclusion(results_df: pd.DataFrame, top_features: list[str]) -> None:
    print("\n=== Conclusion + Future Work ===")
    print("- Tuned XGBoost was benchmarked against Ridge and RandomForest on strict time split.")
    print("- Leakage-safe lag/rolling design was used (rolling computed on shift(1)).")
    print("- SHAP provided global and local explanation of predictions.")
    print("- Top SHAP features:", ", ".join(top_features[:5]))
    print("- Future work: add climate covariates, rolling-origin backtests, uncertainty intervals.")
    print("\nModel comparison table:")
    print(results_df.to_string(index=False))


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    set_reproducibility(args.seed)
    print_package_versions()

    try:
        df = load_and_validate_data(args.csv_path)
        encoded_df, labeled_df, feature_cols = build_regression_dataset(df, args.output_dir)

        x_train, x_test, y_train, y_test, train_meta, test_meta = split_time_aware(
            encoded_df, labeled_df, feature_cols
        )

        train_mask = encoded_df["start.date"] <= encoded_df.loc[len(x_train) - 1, "start.date"]
        train_df_for_ablation = encoded_df.loc[train_mask].reset_index(drop=True)
        test_df_for_ablation = encoded_df.loc[~train_mask].reset_index(drop=True)

        print("\n=== Baselines ===")
        results, predictions = train_baselines(x_train, y_train, x_test, y_test, args.seed)

        print("\n=== XGBoost Tuning (TimeSeriesSplit) ===")
        best_xgb_model, best_params = tune_and_train_xgboost(
            x_train, y_train, args.seed, args.n_iter
        )
        y_pred_xgb = best_xgb_model.predict(x_test)
        results["XGBoost_Tuned"] = regression_metrics(y_test, y_pred_xgb)
        predictions["XGBoost_Tuned"] = y_pred_xgb
        print("Best parameters:")
        print(best_params)

        print("\n=== Ablation: XGBoost Without Rolling Features ===")
        ablation_metrics, _ = run_ablation_no_rolling(
            best_xgb_model,
            train_df_for_ablation,
            test_df_for_ablation,
            y_train,
            y_test,
            feature_cols,
            args.seed,
        )
        results["XGBoost_NoRolling"] = ablation_metrics
        print("Metric difference (NoRolling - Tuned):")
        for k in ["MAE", "RMSE", "R2", "MAPE"]:
            print(f"  {k}: {results['XGBoost_NoRolling'][k] - results['XGBoost_Tuned'][k]:.6f}")

        comparison_df = pd.DataFrame(results).T.reset_index().rename(columns={"index": "Model"})
        comparison_df = comparison_df[["Model", "MAE", "RMSE", "R2", "MAPE"]].sort_values("RMSE")
        comparison_path = os.path.join(args.output_dir, "model_comparison.csv")
        comparison_df.to_csv(comparison_path, index=False)

        print("\n=== Evaluation ===")
        print(comparison_df.to_string(index=False))
        print(f"Saved comparison table: {comparison_path}")

        plot_evaluation(test_meta, y_pred_xgb, args.output_dir)
        plot_correlation_heatmap(train_df_for_ablation, feature_cols, args.output_dir)

        print("\n=== SHAP Explainability ===")
        importance_df = run_shap_analysis(
            best_xgb_model,
            x_test,
            y_pred_xgb,
            args.output_dir,
            args.seed,
            args.max_shap_samples,
        )

        model_path = os.path.join(args.output_dir, "model.joblib")
        joblib.dump(best_xgb_model, model_path)
        print(f"Saved trained model: {model_path}")

        print_conclusion(comparison_df, importance_df["feature"].head(10).tolist())
    except Exception as exc:
        print(f"Pipeline failed: {exc}")
        raise


if __name__ == "__main__":
    main()
