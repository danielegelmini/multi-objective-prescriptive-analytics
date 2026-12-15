from typing import Tuple, List
import pandas as pd
import joblib

from common import config, paths


def load_case_study(case_study):
    data_dir = paths.preprocessing_dir(case_study)
    train_data = pd.read_csv(data_dir / "train_data.csv") # Training data
    test_data = pd.read_csv(data_dir / "test_log_with_last_act.csv") # Only contains query instances (last event) at split time
    test_log = pd.read_csv(data_dir / "test_log.csv") # All prefixes in test data
    return train_data, test_data, test_log

def get_case_study_features(case_study):
    # Loading predictive model
    predictive_outcome_model = joblib.load(paths.model_dir(case_study) / "catboost_model_label.joblib")
    # remaining time in days (catboost_model_sigmoid_mm.joblib before 2026-10-12)
    predictive_time_model = joblib.load(paths.model_dir(case_study) / "catboost_model_remaining_time.joblib")
    # Loading features
    case_id_name, activity_column_name, resource_column_name, continuous_features, categorical_features, columns_to_remove = get_features(case_study)
    return predictive_outcome_model, predictive_time_model, case_id_name, activity_column_name, resource_column_name, continuous_features, categorical_features, columns_to_remove

def get_features(case_study: str) -> Tuple[str, str, str, List[str], List[str], List[str]]:
    """
        Return the feature configuration for a given case study (common/config.py, FEATURES).
    """
    if case_study not in config.FEATURES:
        raise ValueError(f"Unknown case_study: {case_study!r}")

    cfg = config.FEATURES[case_study]
    return (
        config.case_id_name,
        config.activity_column_name,
        config.resource_column_name,
        list(cfg["continuous"]),
        list(cfg["categorical"]),
        list(config.COLUMNS_TO_REMOVE),
    )
