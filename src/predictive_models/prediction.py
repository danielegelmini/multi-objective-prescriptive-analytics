"""Predictions of the two predictive models (step 2) on given rows: point predictions, predictive intervals and the
virtual-ensemble members, plus the alignment of a query instance with a model's input columns.

Used by the recommender (step 3), by the evaluation tables (step 5) and by the evaluation of the models (step 2).
"""
import numpy as np
import pandas as pd

_UNCERTAINTY_WARNED = False
_CALIBRATION_WARNED = False

def predict_time_and_uncertainty(predictive_time_model, rows_df):
    """
    Run the time model on rows_df and return (mean, uncertainty), both 1-D
    numpy arrays.

    `mean` is the predicted remaining time in SECONDS (virtual-ensemble average;
    with a log-space model the log-normal mean, see UncertaintyRegressor). `uncertainty`
    is the recalibrated TOTAL predictive standard deviation of that prediction
    (aleatoric + epistemic), in seconds.

    Works whether predictive_time_model is a bare estimator or an sklearn
    Pipeline whose final "prediction" step is an UncertaintyRegressor. If the
    model has no uncertainty support (an older RMSE/MAE model), `uncertainty`
    comes back as all zeros and a one-time warning is printed, so the rest of
    the pipeline still runs with the third objective effectively disabled.
    """
    global _UNCERTAINTY_WARNED

    predictor = predictive_time_model
    predictor_input = rows_df
    if hasattr(predictive_time_model, "named_steps"):
        steps = predictive_time_model.named_steps
        predictor = steps.get("prediction", predictive_time_model)
        if "transformation" in steps:
            predictor_input = steps["transformation"].transform(rows_df)

    if hasattr(predictor, "predict_uncertainty"):
        out = predictor.predict_uncertainty(predictor_input)
        return np.asarray(out["mean"], dtype=float), np.asarray(out["std"], dtype=float)

    mean = np.asarray(predictive_time_model.predict(rows_df), dtype=float)
    if not _UNCERTAINTY_WARNED:
        print(
            "[prediction] time model exposes no uncertainty; the "
            "third Pareto objective is disabled (all zeros). Retrain the time "
            "model with loss_function='RMSEWithUncertainty'."
        )
        _UNCERTAINTY_WARNED = True
    return mean, np.zeros_like(mean)


def predict_time_interval(predictive_time_model, rows_df, level=0.95):
    """
    Run the time model on rows_df and return (mean, lower, upper), 1-D numpy
    arrays in SECONDS: `mean` is the same point prediction predict_time_and_uncertainty
    returns, [lower, upper] the equal-tailed `level` predictive interval of the
    recalibrated total (aleatoric + epistemic) predictive distribution
    (UncertaintyRegressor.predictive_interval). For a model with no uncertainty
    support lower and upper are NaN.
    """
    predictor = predictive_time_model
    predictor_input = rows_df
    if hasattr(predictive_time_model, "named_steps"):
        steps = predictive_time_model.named_steps
        predictor = steps.get("prediction", predictive_time_model)
        if "transformation" in steps:
            predictor_input = steps["transformation"].transform(rows_df)

    if hasattr(predictor, "predict_uncertainty") and hasattr(predictor, "predictive_interval"):
        out = predictor.predict_uncertainty(predictor_input)
        lower, upper = predictor.predictive_interval(out["mean_model"], out["std_model"], level)
        return np.asarray(out["mean"], dtype=float), np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)

    mean, _ = predict_time_and_uncertainty(predictive_time_model, rows_df)
    nan = np.full_like(mean, np.nan)
    return mean, nan, nan.copy()

def predict_outcome_proba(predictive_outcome_model, rows_df):
    """
    Return P(y = positive class) for rows_df as a 1-D numpy array, using the
    temperature-calibrated probability when the outcome model supports it.

    Objective #1 of the Pareto front is "maximise the outcome probability". The
    classifier is trained with posterior_sampling=True and its UncertaintyClassifier
    wrapper carries a temperature-scaling scalar T (Guo et al. 2017) fitted on a
    held-out slice: p_cal = sigmoid(logit(p) / T). predict_proba() stays raw, so
    this is the single deliberate place where the recommendation pipeline switches
    to the calibrated probability. T-scaling is monotone -> it does not reorder
    candidates by probability, but it does change the magnitudes that feed the
    min-max normalisation and the p-dispersion distances used to pick the k
    diverse pairs, so the front is built on honest (better-calibrated) probabilities.

    Falls back to the raw predict_proba()[:, 1] (with a one-time warning) for an
    older outcome model without uncertainty support.
    """
    global _CALIBRATION_WARNED

    predictor = predictive_outcome_model
    predictor_input = rows_df
    if hasattr(predictive_outcome_model, "named_steps"):
        steps = predictive_outcome_model.named_steps
        predictor = steps.get("prediction", predictive_outcome_model)
        if "transformation" in steps:
            predictor_input = steps["transformation"].transform(rows_df)

    if hasattr(predictor, "predict_uncertainty"):
        out = predictor.predict_uncertainty(predictor_input)
        return np.asarray(out["proba_calibrated"], dtype=float)

    if not _CALIBRATION_WARNED:
        print(
            "[prediction] outcome model exposes no temperature "
            "calibration; objective #1 uses the raw predict_proba. Retrain the "
            "outcome model with posterior_sampling=True to calibrate it."
        )
        _CALIBRATION_WARNED = True
    return np.asarray(predictive_outcome_model.predict_proba(rows_df), dtype=float)[:, 1]


def predict_time_members(predictive_time_model, rows_df):
    """
    Return the per-virtual-ensemble-member predicted mean time for rows_df,
    as a 2-D numpy array of shape (n_rows, ve_count) -- see
    UncertaintyRegressor.predict_members(). Used by
    _compute_confidence_probabilities() to compare a baseline row and a
    candidate row member-by-member.

    Falls back to a single-column array of the raw point prediction (a
    "1-member ensemble") for an older time model without uncertainty
    support, reusing the same one-time warning as predict_time_and_uncertainty.
    """
    global _UNCERTAINTY_WARNED

    predictor = predictive_time_model
    predictor_input = rows_df
    if hasattr(predictive_time_model, "named_steps"):
        steps = predictive_time_model.named_steps
        predictor = steps.get("prediction", predictive_time_model)
        if "transformation" in steps:
            predictor_input = steps["transformation"].transform(rows_df)

    if hasattr(predictor, "predict_members"):
        return np.asarray(predictor.predict_members(predictor_input), dtype=float)

    if not _UNCERTAINTY_WARNED:
        print(
            "[prediction] time model exposes no uncertainty; the "
            "confidence-as-KPI filter degrades to a single-member ensemble "
            "(point prediction only). Retrain the time model with "
            "loss_function='RMSEWithUncertainty'."
        )
        _UNCERTAINTY_WARNED = True
    mean = np.asarray(predictive_time_model.predict(rows_df), dtype=float)
    return mean.reshape(-1, 1)


def predict_time_members_var(predictive_time_model, rows_df):
    """
    Return each virtual-ensemble member's own (aleatoric) variance for
    rows_df, as a 2-D numpy array of shape (n_rows, ve_count) -- see
    UncertaintyRegressor.predict_members_var(). Paired with
    predict_time_members()'s per-member means so
    _paired_gaussian_prob_greater() can compare on the FULL predictive
    variance (aleatoric + epistemic) instead of only the across-member
    (epistemic) spread. These are RAW variances: the sigma-scaling
    calibration factor is applied afterwards (see time_sigma_scale).

    Falls back to zeros (no aleatoric variance to report) for an older time
    model without uncertainty support; predict_time_members(), always
    called alongside this one, already prints the one-time warning for
    that case.
    """
    predictor = predictive_time_model
    predictor_input = rows_df
    if hasattr(predictive_time_model, "named_steps"):
        steps = predictive_time_model.named_steps
        predictor = steps.get("prediction", predictive_time_model)
        if "transformation" in steps:
            predictor_input = steps["transformation"].transform(rows_df)

    if hasattr(predictor, "predict_members_var"):
        return np.asarray(predictor.predict_members_var(predictor_input), dtype=float)

    return np.zeros((len(rows_df), 1))


def time_sigma_scale(predictive_time_model):
    """The time model's post-hoc sigma-scaling calibration factor s
    (UncertaintyRegressor.sigma_scale), or 1.0 for a model without one."""
    predictor = predictive_time_model
    if hasattr(predictive_time_model, "named_steps"):
        predictor = predictive_time_model.named_steps.get("prediction", predictive_time_model)
    return float(getattr(predictor, "sigma_scale", 1.0))


def predict_outcome_members_logit(predictive_outcome_model, rows_df):
    """
    Return the per-virtual-ensemble-member CALIBRATED logit (pre-sigmoid) for
    rows_df, as a 2-D numpy array of shape (n_rows, ve_count) -- see
    UncertaintyClassifier.predict_members_logit(). Used by
    _compute_confidence_probabilities(), which models the baseline/candidate
    comparison as two correlated Gaussians: a probability is bounded to
    [0, 1] and a poor fit for that, while the logit is unbounded.

    Falls back to the raw predict_proba-derived logit (a "1-member
    ensemble") for an older outcome model without uncertainty support,
    reusing the same one-time warning as predict_outcome_proba.
    """
    global _CALIBRATION_WARNED

    predictor = predictive_outcome_model
    predictor_input = rows_df
    if hasattr(predictive_outcome_model, "named_steps"):
        steps = predictive_outcome_model.named_steps
        predictor = steps.get("prediction", predictive_outcome_model)
        if "transformation" in steps:
            predictor_input = steps["transformation"].transform(rows_df)

    if hasattr(predictor, "predict_members_logit"):
        return np.asarray(predictor.predict_members_logit(predictor_input), dtype=float)

    if not _CALIBRATION_WARNED:
        print(
            "[prediction] outcome model exposes no temperature "
            "calibration; the confidence-as-KPI filter degrades to a "
            "single-member ensemble (raw predict_proba only). Retrain the "
            "outcome model with posterior_sampling=True to calibrate it."
        )
        _CALIBRATION_WARNED = True
    proba = np.asarray(predictive_outcome_model.predict_proba(rows_df), dtype=float)[:, 1]
    p = np.clip(proba, 1e-7, 1.0 - 1e-7)
    logit = np.log(p / (1.0 - p))
    return logit.reshape(-1, 1)

def _to_row_df(x):
    """
    Converts the input query instance into a single-row pandas DataFrame.
    
    Args:
        x (pandas.DataFrame, pandas.Series, or dict): The query instance data to format.
        
    Returns:
        pandas.DataFrame: A DataFrame containing exactly one row representing the query instance.
        
    Raises:
        TypeError: If the input is not a DataFrame, Series, or dictionary.
    """
    if isinstance(x, pd.DataFrame):
        return x.iloc[[0]] if len(x) > 1 else x
    if isinstance(x, pd.Series):
        return x.to_frame().T
    if isinstance(x, dict):
        return pd.DataFrame([x])
    raise TypeError(f"Unsupported query_instance type: {type(x)}")

def align_query_instance_with_model(query_instance, model):
    """
    Ensures the query instance has all necessary columns expected by the predictive model's transformation steps. 
    Fills missing numerical columns with 0 and categorical columns with an empty string.

    Args:
        query_instance (pandas.DataFrame, pandas.Series, or dict): The raw feature data for a specific case.
        model (sklearn.pipeline.Pipeline): The trained predictive pipeline, expected to have a "transformation" step.

    Returns:
        pandas.DataFrame: A single-row DataFrame perfectly aligned with the model's required input schema.
    """
    query_df = _to_row_df(query_instance).copy()
    if not hasattr(model, "named_steps") or "transformation" not in model.named_steps:
        return query_df

    transformation = model.named_steps["transformation"]
    numeric_cols = []
    categorical_cols = []
    for name, _, cols in transformation.transformers:
        if name == "num":
            if isinstance(cols, (list, tuple)):
                numeric_cols.extend(cols)
            else:
                numeric_cols.append(cols)
        elif name == "cat":
            if isinstance(cols, (list, tuple)):
                categorical_cols.extend(cols)
            else:
                categorical_cols.append(cols)

    required_cols = list(dict.fromkeys(numeric_cols + categorical_cols))
    missing_cols = [c for c in required_cols if c not in query_df.columns]
    for col in missing_cols:
        query_df[col] = 0 if col in numeric_cols else ""

    return query_df
