"""Configuration shared by every step of the pipeline.

Everything that used to be repeated or scattered across the scripts lives here: the case studies, the event-log
column names, the recommendation method, the activities that must never be recommended, the features of each case
study (step 2 onwards) and the training settings of step 2.
"""

# ---------------------------------------------------------------------------------------------------------------------
# Case studies
# ---------------------------------------------------------------------------------------------------------------------
# The four case studies of the thesis (default of every multi-case-study script). BPI12_sim (the fully simulated
# training set of experiments/fully_simulated_bpi12/) is a case study too, but only run on request.
DEFAULT_CASE_STUDIES = ["BAC", "BPI12", "bpi17_before", "bpi17_after"]
ALL_CASE_STUDIES = DEFAULT_CASE_STUDIES + ["BPI12_sim"]

# Case studies whose CSVs need convert_dtypes_bpi12 after loading (preprocessing/pre_processing_functions.py)
BPI12_DTYPES_CASE_STUDIES = {"BPI12", "BPI12_sim"}

# ---------------------------------------------------------------------------------------------------------------------
# Event-log columns
# ---------------------------------------------------------------------------------------------------------------------
case_id_name = "case:concept:name"
activity_column_name = "concept:name"
resource_column_name = "org:resource"
start_date_name = "start:timestamp"
end_date_name = "time:timestamp"

# ---------------------------------------------------------------------------------------------------------------------
# Recommendation (step 3)
# ---------------------------------------------------------------------------------------------------------------------
# The only search method (the exhaustive Pareto search). Kept as a name because it is part of the file names of
# steps 3-5 (recommendations_<cs>_exhaustive_top<r>of<k>.csv, 4_simulation/<cs>/exhaustive/<r>/, ...).
METHOD = "exhaustive"

# Activities that are never recommended
FORBIDDEN_ACTIVITIES = {
    "bpi17_before": ["O_Accepted"],
    "bpi17_after": ["O_Accepted"],
    "BPI12": ["O_ACCEPTED"],
    "BPI12_sim": ["O_ACCEPTED"],
    "BAC": ["Network Adjustment Requested", "Back-Office Adjustment Requested"],
}

# Activity whose presence makes a case positive (status 1) when the simulated logs are evaluated
# (evaluation/simulation_results.status_encoding). BAC has none: a BAC case is positive when it contains none of its
# forbidden activities.
OUTCOME_ACTIVITY = {
    "BPI12": "O_ACCEPTED",
    "BPI12_sim": "O_ACCEPTED",
    "bpi17_after": "O_Accepted",
    "bpi17_before": "O_Accepted",
}

# Names of the case studies in the figures and tables of the thesis (Evaluation chapter), in its order
THESIS_NAMES = {
    "BAC": "BAC",
    "BPIC2012": "BPI12",
    "bpi17-before": "bpi17_before",
    "bpi17-after": "bpi17_after",
}

# MAE of the combined utility reported by DIEM (normalised time scale): baseline of 2b_evaluate_models.py
DIEM_MAE = {
    "BAC": 0.10,
    "BPIC2012": 0.25,
    "bpi17-before": 0.26,
    "bpi17-after": 0.26,
}

# ---------------------------------------------------------------------------------------------------------------------
# Features of the predictive models (read through preprocessing/get_features.py)
# ---------------------------------------------------------------------------------------------------------------------
# Same for all case studies
COLUMNS_TO_REMOVE = [case_id_name, start_date_name, end_date_name, "total_time", "label", "sigmoid_mm", "remaining_time"]

_BPI17_ACTIVITY_COUNTERS = [
    "# ACTIVITY=A_Cancelled", "# ACTIVITY=O_Returned",
    "# ACTIVITY=A_Denied", "# ACTIVITY=A_Submitted",
    "# ACTIVITY=O_Cancelled", "# ACTIVITY=O_Refused",
    "# ACTIVITY=W_Validate application",
    "# ACTIVITY=W_Assess potential fraud",
    "# ACTIVITY=W_Complete application", "# ACTIVITY=A_Complete",
    "# ACTIVITY=W_Call after offers", "# ACTIVITY=O_Sent (online only)",
    "# ACTIVITY=O_Created", "# ACTIVITY=O_Sent (mail and online)",
    "# ACTIVITY=A_Validating", "# ACTIVITY=O_Accepted",
    "# ACTIVITY=W_Call incomplete files", "# ACTIVITY=A_Accepted",
    "# ACTIVITY=A_Create Application", "# ACTIVITY=A_Concept",
    "# ACTIVITY=W_Handle leads", "# ACTIVITY=A_Pending",
    "# ACTIVITY=A_Incomplete", "# ACTIVITY=O_Create Offer",
]
_TIME_FEATURES = ["time_from_start", "time_from_previous_event(start)", "event_duration"]

FEATURES = {
    # --- BPI 2017 (before variant: unprefixed columns) ---
    "bpi17_before": {
        "continuous": ["RequestedAmount"] + _BPI17_ACTIVITY_COUNTERS + _TIME_FEATURES,
        "categorical": [
            activity_column_name, resource_column_name, "NEXT_ACTIVITY",
            "NEXT_RESOURCE", "weekday", "Action", "EventOrigin",
            "LoanGoal", "ApplicationType",
        ],
    },
    # --- BPI 2017 (after variant: prefixed columns) ---
    "bpi17_after": {
        "continuous": ["case:RequestedAmount"] + _BPI17_ACTIVITY_COUNTERS + _TIME_FEATURES,
        "categorical": [
            activity_column_name, resource_column_name, "NEXT_ACTIVITY",
            "NEXT_RESOURCE", "weekday", "Action", "EventOrigin",
            "case:LoanGoal", "case:ApplicationType",
        ],
    },
    # --- BPI 2012 (since 2026-10-12 without W_ activities, 0a_filter_W_activities.py, so no W_ counters) ---
    "BPI12": {
        "continuous": [
            "AMOUNT_REQ",
            "# ACTIVITY=A_REGISTERED", "# ACTIVITY=O_CREATED",
            "# ACTIVITY=A_ACTIVATED", "# ACTIVITY=A_PREACCEPTED",
            "# ACTIVITY=O_ACCEPTED", "# ACTIVITY=O_CANCELLED",
            "# ACTIVITY=O_DECLINED", "# ACTIVITY=A_FINALIZED",
            "# ACTIVITY=A_APPROVED", "# ACTIVITY=A_SUBMITTED", "# ACTIVITY=O_SENT",
            "# ACTIVITY=A_DECLINED", "# ACTIVITY=A_PARTLYSUBMITTED",
            "# ACTIVITY=A_ACCEPTED", "# ACTIVITY=O_SENT_BACK",
            "# ACTIVITY=A_CANCELLED", "# ACTIVITY=O_SELECTED",
        ] + _TIME_FEATURES,
        "categorical": [
            activity_column_name, resource_column_name, "NEXT_ACTIVITY", "NEXT_RESOURCE", "weekday",
        ],
    },
    # --- BAC ---
    "BAC": {
        "continuous": [
            "# ACTIVITY=Pending Request for Reservation Closure",
            "# ACTIVITY=Pending Request for Network Information",
            "# ACTIVITY=Evaluating Request (NO registered letter)",
            "# ACTIVITY=Pending Request for acquittance of heirs",
            "# ACTIVITY=Service closure Request with BO responsibility",
            "# ACTIVITY=Authorization Requested",
            "# ACTIVITY=Evaluating Request (WITH registered letter)",
            "# ACTIVITY=Back-Office Adjustment Requested",
            "# ACTIVITY=Service closure Request with network responsibility",
            "# ACTIVITY=Request completed with customer recovery",
            "# ACTIVITY=Request deleted", "# ACTIVITY=Request created",
            "# ACTIVITY=Pending Liquidation Request",
            "# ACTIVITY=Request completed with account closure",
            "# ACTIVITY=Network Adjustment Requested",
        ] + _TIME_FEATURES,
        "categorical": [
            activity_column_name, resource_column_name, "NEXT_ACTIVITY",
            "NEXT_RESOURCE", "weekday", "CLOSURE_TYPE", "CLOSURE_REASON", "org:role",
        ],
    },
}
# BPI12_sim (fully simulated training set of BPI12) has the features of BPI12
FEATURES["BPI12_sim"] = FEATURES["BPI12"]

# ---------------------------------------------------------------------------------------------------------------------
# Training of the predictive models (step 2, also used by experiments/time_target_comparison/)
# ---------------------------------------------------------------------------------------------------------------------
TRAINING_PARAMS = {
    "case_study": ["BAC", "BPI12", "BPI12_sim", "bpi17_before", "bpi17_after"],
    "optuna_trials": 80,
    "optuna_timeout": None,  # None/0 -> no wall-clock cap, run all optuna_trials
    "early_stopping_rounds": 50,
    # Time target: remaining time in seconds (sigmoid_mm removed on 2026-10-12); errors reported in days.
    # Model space of the regressor (predictions always transformed back to seconds):
    #   "none" = seconds as they are | "log1p_seconds" = log(1 + seconds) | "log1p_days" = log(1 + seconds/86400)
    # chosen with experiments/time_target_comparison/ on 2026-10-13: log1p_days, with the predictive log-normal
    # truncated at the maximum remaining time of the training set (UncertaintyRegressor.max_seconds, set automatically)
    "time_target_transform": "log1p_days",

    "search_spaces": {
        "label": {
            "learning_rate": {"type": "float", "min": 0.02, "max": 0.3, "log": True},
            "depth": {"type": "int", "min": 3, "max": 12},
            "l2_leaf_reg": {"type": "float", "min": 1.0, "max": 50.0, "log": True},
            "colsample_bylevel": {"type": "float", "min": 0.6, "max": 1.0},
            "bootstrap_type": {"type": "categorical", "choices": ["Bayesian", "Bernoulli", "MVS"]},
            "grow_policy": {"type": "categorical", "choices": ["SymmetricTree", "Depthwise"]},
        },

        "remaining_time": {
            "learning_rate": {"type": "float", "min": 0.02, "max": 0.3, "log": True},
            "depth": {"type": "int", "min": 3, "max": 12},
            "l2_leaf_reg": {"type": "float", "min": 1.0, "max": 50.0, "log": True},
            "colsample_bylevel": {"type": "float", "min": 0.5, "max": 1.0},
            "bootstrap_type": {"type": "categorical", "choices": ["Bayesian", "Bernoulli", "MVS"]},
            "grow_policy": {"type": "categorical", "choices": ["SymmetricTree", "Depthwise"]},
        },
    },
}
