#!/usr/bin/env python3
"""Streamlit web app for dengue next-week case prediction."""

from __future__ import annotations

import json
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from dengue_xgboost_shap_assignment import (
    build_regression_dataset,
    load_and_validate_data,
    set_reproducibility,
    split_time_aware,
    tune_and_train_xgboost,
)

DEFAULT_CSV_PATH = "srilanka_dengue_weekly.csv"
DEFAULT_OUTPUT_DIR = "outputs_dengue_web"
DEFAULT_SEED = 42
DEFAULT_N_ITER = 15
FEATURE_COLS_JSON = "web_feature_cols.json"
MODEL_FILE = "web_model.joblib"


def prepare_and_train(csv_path: str, output_dir: str, seed: int, n_iter: int):
    set_reproducibility(seed)
    os.makedirs(output_dir, exist_ok=True)

    raw_df = load_and_validate_data(csv_path)
    encoded_df, labeled_df, feature_cols = build_regression_dataset(raw_df, output_dir)
    x_train, x_test, y_train, _y_test, _train_meta, _test_meta = split_time_aware(
        encoded_df, labeled_df, feature_cols
    )

    model_path = os.path.join(output_dir, MODEL_FILE)
    feature_path = os.path.join(output_dir, FEATURE_COLS_JSON)

    model = None
    if os.path.exists(model_path) and os.path.exists(feature_path):
        try:
            with open(feature_path, "r", encoding="utf-8") as f:
                saved_feature_cols = json.load(f)
            if saved_feature_cols == feature_cols:
                loaded_model = joblib.load(model_path)
                # Validate loaded model against current feature schema.
                _ = loaded_model.predict(x_test.head(1))
                model = loaded_model
        except Exception:
            model = None

    if model is None:
        model, _best_params = tune_and_train_xgboost(x_train, y_train, seed, n_iter)
        joblib.dump(model, model_path)
        with open(feature_path, "w", encoding="utf-8") as f:
            json.dump(feature_cols, f)

    return {
        "raw_df": raw_df,
        "feature_cols": feature_cols,
        "model": model,
        "model_path": model_path,
    }


def compute_rolling_from_lags(lags: list[float]) -> dict[str, float]:
    arr = np.asarray(lags, dtype=float)
    last4 = arr[:4]
    return {
        "rolling_mean_4": float(np.mean(last4)),
        "rolling_mean_8": float(np.mean(arr)),
        "rolling_std_4": float(np.std(last4, ddof=1)) if len(last4) > 1 else 0.0,
        "rolling_std_8": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "rolling_max_4": float(np.max(last4)),
        "rolling_min_4": float(np.min(last4)),
    }


def build_single_input_row(
    feature_cols: list[str],
    district: str,
    reference_date: pd.Timestamp,
    current_cases: float,
    lags: list[float],
) -> pd.DataFrame:
    # Build a full 1 x N row aligned to training feature columns.
    row = pd.DataFrame(np.zeros((1, len(feature_cols))), columns=feature_cols, dtype=float)
    start_date = pd.to_datetime(reference_date, errors="coerce")
    if pd.isna(start_date):
        start_date = pd.Timestamp.today()

    month = int(start_date.month)
    quarter = int((month - 1) // 3 + 1)
    iso = start_date.isocalendar()
    week_of_year = int(iso.week)
    iso_year = int(iso.year)

    rolling = compute_rolling_from_lags(lags)

    values = {
        "year": float(iso_year),
        "week": float(week_of_year),
        "cases": float(current_cases),
        "week_of_year": float(week_of_year),
        "month": float(month),
        "quarter": float(quarter),
        "week_sin": float(np.sin(2 * np.pi * week_of_year / 52.0)),
        "week_cos": float(np.cos(2 * np.pi * week_of_year / 52.0)),
        "month_sin": float(np.sin(2 * np.pi * month / 12.0)),
        "month_cos": float(np.cos(2 * np.pi * month / 12.0)),
        **rolling,
    }
    for i, lag_val in enumerate(lags, start=1):
        values[f"lag_{i}"] = float(lag_val)

    for col, val in values.items():
        if col in row.columns:
            row.at[0, col] = val

    district_col = f"district_{district}"
    if district_col in row.columns:
        row.at[0, district_col] = 1.0

    return row


@st.cache_resource(show_spinner=False)
def get_backend_artifacts(csv_path: str, output_dir: str, seed: int, n_iter: int):
    return prepare_and_train(csv_path=csv_path, output_dir=output_dir, seed=seed, n_iter=n_iter)


def main() -> None:
    st.set_page_config(page_title="Sri Lanka Dengue Predictor", layout="centered")
    st.title("Sri Lanka Dengue Case Forecast")
    st.write("Fill in the details below to estimate dengue cases for next week.")

    with st.spinner("Preparing backend model..."):
        try:
            artifacts = get_backend_artifacts(
                csv_path=DEFAULT_CSV_PATH,
                output_dir=DEFAULT_OUTPUT_DIR,
                seed=DEFAULT_SEED,
                n_iter=DEFAULT_N_ITER,
            )
        except Exception as exc:
            st.error(
                f"Backend setup failed: {exc}. Ensure `{DEFAULT_CSV_PATH}` exists with expected columns."
            )
            return

    st.success("Prediction model is ready.")

    st.subheader("Prediction Form")

    if not artifacts:
        return

    raw_df = artifacts["raw_df"]
    feature_cols = artifacts["feature_cols"]
    model = artifacts["model"]

    districts = sorted(raw_df["district"].astype(str).unique().tolist())
    district = st.selectbox("Select district", districts)

    district_df = raw_df[raw_df["district"] == district].sort_values("start.date")
    if len(district_df) < 9:
        st.warning("Selected district has fewer than 9 rows. Prediction form requires enough history.")
        return

    recent_cases = district_df["cases"].tail(9).to_list()
    default_current = float(recent_cases[-1])
    default_lags = [
        float(recent_cases[-2]),
        float(recent_cases[-3]),
        float(recent_cases[-4]),
        float(recent_cases[-5]),
        float(recent_cases[-6]),
        float(recent_cases[-7]),
        float(recent_cases[-8]),
        float(recent_cases[-9]),
    ]
    latest_date = pd.to_datetime(district_df["start.date"].max())
    default_reference_date = latest_date.date()

    st.caption("Tip: values are pre-filled from recent records for the selected district.")

    c1, c2 = st.columns(2)
    with c1:
        reference_date = st.date_input(
            "Current week date",
            value=default_reference_date,
            help="Pick any date from the current reporting week.",
        )
    with c2:
        current_cases = st.number_input(
            "Cases this week",
            min_value=0.0,
            value=default_current,
            step=1.0,
            help="Total reported dengue cases in the current week.",
        )

    st.write("Past weekly cases")
    st.caption("Enter case counts from previous weeks (1 week ago to 8 weeks ago).")
    lag_inputs = []
    lag_cols = st.columns(4)
    lag_labels = [
        "Cases 1 week ago",
        "Cases 2 weeks ago",
        "Cases 3 weeks ago",
        "Cases 4 weeks ago",
        "Cases 5 weeks ago",
        "Cases 6 weeks ago",
        "Cases 7 weeks ago",
        "Cases 8 weeks ago",
    ]
    for i in range(8):
        with lag_cols[i % 4]:
            lag_val = st.number_input(
                lag_labels[i],
                min_value=0.0,
                value=default_lags[i],
                step=1.0,
                key=f"lag_{i+1}_input",
            )
            lag_inputs.append(float(lag_val))

    if st.button("Get Next-Week Prediction"):
        try:
            row = build_single_input_row(
                feature_cols=feature_cols,
                district=district,
                reference_date=pd.to_datetime(reference_date),
                current_cases=float(current_cases),
                lags=lag_inputs,
            )
            pred = float(model.predict(row)[0])
            st.metric("Estimated dengue cases next week", f"{pred:.2f}")
            st.caption("Note: this is a model estimate, not an exact count.")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")


if __name__ == "__main__":
    main()
