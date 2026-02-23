# Sri Lanka Dengue Forecast (XGBoost + SHAP)

Prediction of next-week dengue cases using a time-aware regression pipeline with XGBoost and SHAP explainability.

## Files

- `dengue_xgboost_shap_assignment.py`: full ML pipeline (feature engineering, training, evaluation, SHAP, artifacts)
- `dengue_web_app.py`: Streamlit web app for end-user next-week prediction
- `requirements.txt`: Python dependencies
- `srilanka_dengue_weekly.csv`: dataset used by backend and scripts

## Dataset Schema

CSV columns must be exactly:

`year, week, start.date, end.date, district, cases`

## Step-by-Step Setup & Run

### 1. Open project folder

```bash
cd /path/to/your/project
```

### 2. (Optional) Create and activate virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install requirements

```bash
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

### 4. Ensure dataset file exists

Place the dataset in the project root with this exact name:

`srilanka_dengue_weekly.csv`

### 5. Run training/evaluation pipeline (CLI)

```bash
python3 dengue_xgboost_shap_assignment.py \
  --csv-path srilanka_dengue_weekly.csv \
  --output-dir outputs_dengue
```

### 6. Run web app (user prediction UI)

```bash
streamlit run dengue_web_app.py
```

If `streamlit` command is not found:

```bash
python3 -m streamlit run dengue_web_app.py
```

## Generated Outputs

After CLI run, files are saved in `outputs_dengue/`, including:

- `evaluation_plots.png`
- `feature_correlation_heatmap.png`
- `shap_summary_beeswarm.png`
- `shap_bar_mean_abs.png`
- `shap_waterfall_highest_pred.png`
- `model_comparison.csv`
- `processed_dataset.csv`
- `model.joblib`
