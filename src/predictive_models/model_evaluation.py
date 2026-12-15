"""Evaluation of the saved predictive models on the test set: loading the test set and the models, the predictions
on it and the error measures. Used by pipeline/2_predictive_models/2b_evaluate_models.py (until 2026-11-27 the setup
cell of the notebook 2_MAE_residual_visualisation.ipynb), pipeline/4_simulation/4d_simulator_vs_ground_truth.py
and experiments/fully_simulated_bpi12/compare_bpi12_vs_bpi12sim.py.

The case studies are addressed by their name in the thesis (config.THESIS_NAMES: "BPIC2012" -> BPI12, ...).
"""
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from common import config, paths
from common.config import end_date_name as END_DATE_NAME, start_date_name as START_DATE_NAME
from predictive_models.predictive_models_functions import prepare_df_for_ml
from preprocessing.get_features import get_features
from preprocessing.pre_processing_functions import convert_dtypes_bpi12

DATASETS = config.THESIS_NAMES
TIME_MODEL = "catboost_model_remaining_time.joblib"
OUTCOME_MODEL = "catboost_model_label.joblib"


def case_study_of(dataset_key: str) -> str:
    return DATASETS[dataset_key]


def preprocessing_file(dataset_key, filename) -> Path:
    """A file of step 1 (train_data.csv, test_data.csv, ...) of the dataset."""
    return paths.preprocessing_dir(case_study_of(dataset_key)) / filename


# ---------------------------------------------------------------------
# Feature preprocessing for the saved models
# ---------------------------------------------------------------------
def coerce_categorical_features_for_model(X, model, categorical_columns):
    """Coerce categorical columns to the dtype expected by the model's OneHotEncoder."""
    try:
        transformation_step = model.named_steps["transformation"]
    except Exception:
        return X
    if not hasattr(transformation_step, "named_transformers_"):
        return X
    cat_transformer = transformation_step.named_transformers_.get("cat")
    if cat_transformer is None:
        return X
    onehot = cat_transformer.named_steps.get("onehot") if hasattr(cat_transformer, "named_steps") else None
    if onehot is None or not hasattr(onehot, "categories_"):
        return X

    for idx, col_name in enumerate(categorical_columns):
        if col_name not in X.columns:
            continue
        known = onehot.categories_[idx] if idx < len(onehot.categories_) else None
        if known is None or len(known) == 0:
            continue
        sample = X[col_name]
        first = next((v for v in known if pd.notna(v)), None)
        if first is None:
            continue
        try:
            if isinstance(first, (str, np.str_)):
                X[col_name] = sample.fillna("").astype(str)
            elif isinstance(first, (int, np.integer)):
                X[col_name] = pd.to_numeric(sample, errors="coerce").astype("Int64")
            elif isinstance(first, (float, np.floating, bool, np.bool_)):
                X[col_name] = pd.to_numeric(sample, errors="coerce")
            else:
                X[col_name] = sample.fillna("").astype(str)
        except Exception:
            X[col_name] = sample.fillna("").astype(str)
    return X


def align_and_coerce(X, model, categorical_features):
    """Reorder columns according to `feature_names_in_` and coerce the categoricals."""
    if hasattr(model, "feature_names_in_"):
        expected = list(model.feature_names_in_)
        if list(X.columns) != expected:
            X = X.reindex(columns=expected)
    return coerce_categorical_features_for_model(
        X, model, [c for c in categorical_features if c in X.columns]
    )


# ---------------------------------------------------------------------
# Loading test data and models (with cache)
# ---------------------------------------------------------------------
_CONTEXT_CACHE = {}


def load_test_context(dataset_key):
    """Load test_data.csv and extract X_test, y_label and the remaining time (seconds). Result is cached."""
    if dataset_key in _CONTEXT_CACHE:
        return _CONTEXT_CACHE[dataset_key]

    case_study = case_study_of(dataset_key)
    case_id_name, _, _, _, categorical_features, columns_to_remove = get_features(case_study)
    test_df = pd.read_csv(
        preprocessing_file(dataset_key, "test_data.csv"),
        parse_dates=[END_DATE_NAME, START_DATE_NAME],
    )
    if case_study == "BPI12":
        test_df = convert_dtypes_bpi12(test_df, "experiment")
    X_test, y_label, _ = prepare_df_for_ml(
        test_df, case_id_name=case_id_name, columns_to_remove=columns_to_remove
    )
    ctx = SimpleNamespace(
        dataset_key=dataset_key,
        case_study=case_study,
        case_id_name=case_id_name,
        categorical_features=categorical_features,
        test_df=test_df,
        X_test=X_test,
        y_label=np.asarray(y_label, dtype=float),
        y_seconds=test_df["remaining_time"].to_numpy(dtype=float),
    )
    _CONTEXT_CACHE[dataset_key] = ctx
    return ctx


def load_model(dataset_key, filename):
    """Load a .joblib model of the dataset (outputs/2_predictive_models/<case_study>/)."""
    return joblib.load(paths.model_dir(case_study_of(dataset_key)) / filename)


def predict_seconds(model, ctx):
    """Point prediction of the time model in SECONDS (plain predict(): full tree sequence; log spaces:
    truncated log-normal mean), with features aligned to the model."""
    X = align_and_coerce(ctx.X_test.copy(), model, ctx.categorical_features)
    return np.asarray(model.predict(X), dtype=float)


def predict_positive_proba(model, ctx):
    """Positive-class probability of a classifier; falls back to predict()."""
    X = align_and_coerce(ctx.X_test.copy(), model, ctx.categorical_features)
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X)[:, 1], dtype=float)
    return np.asarray(model.predict(X), dtype=float)


def predict_uncertainty(model, ctx):
    """Run the time model through its pipeline and return the dict of UncertaintyRegressor.predict_uncertainty:
    virtual-ensemble mean and recalibrated total std in seconds ("mean", "std") and the same in the model
    space ("mean_model", "std_model"), plus the model-space transform ("transform")."""
    X = align_and_coerce(ctx.X_test.copy(), model, ctx.categorical_features)
    steps = model.named_steps
    pred_step = steps["prediction"]
    out = pred_step.predict_uncertainty(steps["transformation"].transform(X))
    out = {k: np.asarray(v, dtype=float) for k, v in out.items()}
    out["transform"] = pred_step.target_transform
    return out


# ---------------------------------------------------------------------
# Result computation
# ---------------------------------------------------------------------
def make_result(y_true, y_pred):
    """Common result structure: y_true, y_pred, residuals, MAE, RMSE."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "residuals": y_true - y_pred,
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


def mae_table(results, reference=None, reference_name="DIEM"):
    """Summary DataFrame of MAE (and RMSE), with an optional comparison of the MAE to a baseline."""
    rows = []
    for name, info in results.items():
        row = {"dataset": name, "MAE": round(info["mae"], 4), "RMSE": round(info["rmse"], 4),
               "median |residual|": round(float(np.median(np.abs(info["residuals"]))), 4)}
        if reference is not None and name in reference:
            row[f"MAE_{reference_name}"] = reference[name]
            row["delta"] = round(info["mae"] - reference[name], 4)
        rows.append(row)
    return pd.DataFrame(rows).set_index("dataset")


# ---------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------
def save_tables(tables: dict, out_dir: Path, report_name: str, title: str) -> Path:
    """Write every table to out_dir/<name>.csv and all of them, formatted, to out_dir/<report_name>.txt."""
    out_dir = paths.ensure_dir(out_dir)
    lines = ["=" * 100, title, "=" * 100, ""]
    for name, table in tables.items():
        table.to_csv(out_dir / f"{name}.csv")
        lines += [f"--- {name} ---", table.to_string(), ""]
    report = out_dir / f"{report_name}.txt"
    report.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"Saved {report} and the tables as .csv in {out_dir}")
    return report
