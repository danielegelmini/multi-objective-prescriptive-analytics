#!/usr/bin/env python3
"""
Step 2b: evaluation of the saved CatBoost predictive models of each case study on its test set
(until 2026-11-27 sections 1-2 of the notebook 2_MAE_residual_visualisation.ipynb).

Since 2026-10-12 the time target is the remaining time in seconds (remaining_time); sigmoid_mm is no longer used.
The regressor learns it as X = log(1 + days) (time_target_transform = "log1p_days") and returns seconds through the
log-normal mean truncated at the longest remaining time of the training set (UncertaintyRegressor,
catboost_model_remaining_time.joblib). Errors are shown in days.

1. Remaining-time regressor (real time, days): the prediction of catboost_model_remaining_time.joblib against the
   true remaining_time of the test set.
   1a - point accuracy: MAE, RMSE, median absolute residual and the residual distribution (true - predicted;
        positive = the case lasted longer than predicted). RMSE squares the errors, so it is dominated by the few
        very long cases (on BAC the 1% largest errors make 83% of the squared error); MAE and the median absolute
        residual describe the typical error. The model's plain predict() (full tree sequence), as the step-2 report.
   1b - predictive uncertainty: the regressor is trained with loss_function="RMSEWithUncertainty" and
        posterior_sampling=True on X = log(1 + days): for every prefix it predicts a Gaussian N(mu, sigma^2) in that
        space. UncertaintyRegressor.predict_uncertainty returns the total uncertainty of the virtual ensemble,
        aleatoric plus epistemic (the epistemic part is negligible on every dataset), multiplied by the
        recalibration factor sigma_scale fitted at training time on a held-out slice. Calibration is measured in
        the model space, where the distribution is Gaussian (a mu +/- k sigma interval there is the same quantile
        interval in days): RMSE in days, mean predicted std in days (truncated log-normal std) and in the model
        space, ENCE and c_v of Levi et al. (2022), empirical coverage of the +/- 1 sigma / 2 sigma intervals (ideal
        ~ 0.68 / 0.95), and a per-dataset RMSE-vs-RMV reliability diagram. This uncertainty is the one used by the
        time confidence filter of the recommender.
2. Comparison with DIEM -- combined utility U = lambda (1 - CO) + (1 - lambda) RT, lambda = 0.5, of the regressor on
   the remaining time and the classifier on the completion outcome (label). DIEM's utility uses the remaining time
   on the normalised scale sigmoid_mm (z-normalisation -> sigmoid -> min-max, fitted on the training set); only for
   this comparison both the true and the predicted remaining time (seconds) are mapped to it with the scalers
   refitted on train_data.csv (predictive_models/data_normalization.py). The predicted outcome is the
   classifier's positive-class probability. The resulting MAE is compared with the values reported by DIEM.

Writes, in outputs/2_predictive_models/model_evaluation/: model_evaluation.txt (all the tables), one .csv per table,
and the figures (.pdf): residuals_remaining_time, calibration_reliability, mae_vs_diem, residuals_combined_utility.

Usage (from the repository root):
    python pipeline/2_predictive_models/2b_evaluate_models.py
    python pipeline/2_predictive_models/2b_evaluate_models.py --no_figures
"""
import argparse
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from common import config, paths
from predictive_models.data_normalization import fit_remaining_time_scalers, remaining_time_to_sigmoid_mm
from predictive_models.model_evaluation import (
    DATASETS, OUTCOME_MODEL, TIME_MODEL, load_model, load_test_context, mae_table, make_result,
    predict_positive_proba, predict_seconds, predict_uncertainty, preprocessing_file, save_tables,
)
from predictive_models.predictive_models_functions import (
    SECONDS_PER_DAY, _regression_calibration_metrics, time_target_from_seconds,
)

warnings.filterwarnings("ignore")

OUT_DIR = paths.PREDICTIVE_MODELS / "model_evaluation"
LAMBDA = 0.5
DIEM_MAE = config.DIEM_MAE


def uncertainty_table(unc_results):
    """Summary DataFrame of the regressor's predictive uncertainty per dataset. Calibration in the MODEL space
    (log(1 + days)), where the predictive distribution is Gaussian: ENCE and c_v of Levi et al. (2022) on the
    recalibrated std and the coverage of the mean +/- 1 sigma / 2 sigma intervals (well calibrated ->
    ~0.68 / ~0.95; a +/- k sigma interval there is the same quantile interval in days). Same definitions as
    the sigma_scale / ENCE / c_v block of training_results.txt. Mean std also in days.
    """
    rows = []
    for name, info in unc_results.items():
        abs_err = np.abs(info["residuals"])
        std = info["std"]
        calib = _regression_calibration_metrics(info["residuals"], std)
        rows.append({
            "dataset": name,
            "RMSE (d)": round(info["rmse"], 2),
            "mean std (d)": round(float(np.mean(info["std_days"])), 2),
            "mean std (model)": round(float(np.mean(std)), 3),
            "ENCE": round(calib["ence"], 4),
            "c_v": round(calib["cv"], 3),
            "coverage_1sigma": round(float(np.mean(abs_err <= std)), 3),
            "coverage_2sigma": round(float(np.mean(abs_err <= 2.0 * std)), 3),
        })
    return pd.DataFrame(rows).set_index("dataset")


def plot_residual_distributions(
    results,
    out_path,
    *,
    suptitle="Residual distributions",
    value_label="Residual",
    xlim=(-1.0, 1.0),
    ylim=(0.0, 10.0),
    binwidth=0.1,
    bins=None,
    mae_fmt="{:.3f}",
    mae_suffix="",
    color="steelblue",
):
    """One residual histogram (with KDE) per dataset, with the MAE annotated. With xlim set, only the
    residuals inside it are drawn (the MAE is on all of them)."""
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.5), squeeze=False)
    for ax, (name, info) in zip(axes[0], results.items()):
        residuals = np.asarray(info["residuals"], dtype=float)
        shown = residuals if xlim is None else residuals[(residuals >= xlim[0]) & (residuals <= xlim[1])]
        hist_kwargs = dict(kde=True, ax=ax, color=color, stat="density", alpha=0.5)
        hist_kwargs.update({"bins": bins} if bins is not None else {"binwidth": binwidth})
        sns.histplot(shown, **hist_kwargs)

        ax.axvline(0, color="gray", linestyle="--", linewidth=1, label="Perfect prediction")
        median_res = float(np.median(residuals))
        ax.axvline(median_res, color="red", linestyle=":", linewidth=1.5,
                   label=f"Median: {median_res:.2f}")
        ax.text(0.05, 0.92, f"MAE = {mae_fmt.format(info['mae'])}{mae_suffix}",
                transform=ax.transAxes, fontsize=12, va="top",
                bbox=dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.85, edgecolor="gray"))
        ax.set_title(name, fontsize=13, fontweight="bold")
        ax.set_xlabel(value_label, fontsize=11)
        ax.set_ylabel("Density", fontsize=11)
        if xlim is not None:
            ax.set_xlim(*xlim)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper right", fontsize=9)

    fig.suptitle(suptitle, fontsize=16, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_mae_comparison(results, reference, out_path, *, mine_label="This work",
                        reference_label="DIEM", suptitle="MAE comparison"):
    """Grouped bar chart: MAE of this work's models vs a baseline."""
    names = list(results)
    mine = [results[n]["mae"] for n in names]
    other = [reference.get(n, np.nan) for n in names]
    x = np.arange(len(names))
    width = 0.38

    fig, ax = plt.subplots(figsize=(2.0 * len(names) + 2, 4.5))
    bars_mine = ax.bar(x - width / 2, mine, width, label=mine_label, color="steelblue")
    bars_other = ax.bar(x + width / 2, other, width, label=reference_label, color="indianred")
    ax.bar_label(bars_mine, fmt="%.2f", fontsize=9)
    ax.bar_label(bars_other, fmt="%.2f", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("MAE")
    ax.set_title(suptitle, fontsize=14, fontweight="bold")
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_calibration_reliability(unc_results, out_path, *, n_bins=15,
                                 suptitle="Regression reliability diagram (RMSE vs RMV, model space)"):
    """One RMSE-vs-RMV plot per dataset (Levi et al. 2022, Fig. 2), in the model space log(1 + days).
    Examples are sorted by predicted std and split into n_bins equal-count bins; a calibrated model sits on
    the diagonal. Uses the recalibrated std, as training_results.txt.
    """
    n = len(unc_results)
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4.4), squeeze=False)
    for ax, (name, info) in zip(axes[0], unc_results.items()):
        calib = _regression_calibration_metrics(info["residuals"], info["std"], n_bins=n_bins)
        rmv = np.asarray(calib["rmv_bins"])
        rmse = np.asarray(calib["rmse_bins"])
        hi = float(max(rmv.max(), rmse.max())) * 1.05
        ax.plot([0.0, hi], [0.0, hi], "--", color="gray", lw=1, label="perfect calibration")
        ax.plot(rmv, rmse, "o-", color="steelblue", lw=1.6, ms=5)
        ax.set_title(f"{name}\nENCE = {calib['ence'] * 100:.1f}%    $c_v$ = {calib['cv']:.2f}",
                     fontsize=11, fontweight="bold")
        ax.set_xlabel("RMV  (predicted error size)", fontsize=10)
        ax.set_ylabel("RMSE  (observed error size)", fontsize=10)
        ax.set_xlim(0.0, hi)
        ax.set_ylim(0.0, hi)
        ax.set_aspect("equal")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper left", fontsize=8)
    fig.suptitle(suptitle, fontsize=15, fontweight="bold", y=1.04)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluation of the predictive models on the test sets (step 2b).")
    parser.add_argument("--no_figures", action="store_true", help="Only the tables, no figures.")
    args = parser.parse_args()
    paths.ensure_dir(OUT_DIR)

    # 1a. point accuracy of the remaining-time regressor, days
    results_time = {}
    for name in DATASETS:
        ctx = load_test_context(name)
        model_time = load_model(name, TIME_MODEL)
        y_pred_days = predict_seconds(model_time, ctx) / SECONDS_PER_DAY
        results_time[name] = make_result(ctx.y_seconds / SECONDS_PER_DAY, y_pred_days)
        print(f"{name:<18s} MAE = {results_time[name]['mae']:.2f} d   RMSE = {results_time[name]['rmse']:.2f} d")

    # 1b. predictive uncertainty, model space
    unc_results = {}
    for name in DATASETS:
        ctx = load_test_context(name)
        model_time = load_model(name, TIME_MODEL)
        unc = predict_uncertainty(model_time, ctx)
        y_model = time_target_from_seconds(ctx.y_seconds, unc["transform"])
        unc_results[name] = {
            "residuals": y_model - unc["mean_model"],   # model space, vs the virtual-ensemble mean
            "std": unc["std_model"],                    # recalibrated total std, model space
            "std_days": unc["std"] / SECONDS_PER_DAY,   # truncated log-normal std, days
            "rmse": results_time[name]["rmse"],
        }
        print(f"{name:<18s} ({unc['transform']}) mean std = {np.mean(unc['std_model']):.3f} (model space), "
              f"{np.mean(unc['std']) / SECONDS_PER_DAY:.2f} d")

    # 2. combined utility vs DIEM
    results_combined = {}
    for name in DATASETS:
        ctx = load_test_context(name)
        model_time = load_model(name, TIME_MODEL)
        model_lab = load_model(name, OUTCOME_MODEL)
        std_sc, mm_sc = fit_remaining_time_scalers(pd.read_csv(preprocessing_file(name, "train_data.csv"),
                                                               usecols=["remaining_time"]))

        true_rt = remaining_time_to_sigmoid_mm(ctx.y_seconds, std_sc, mm_sc)
        pred_rt = remaining_time_to_sigmoid_mm(predict_seconds(model_time, ctx), std_sc, mm_sc)
        pred_co = predict_positive_proba(model_lab, ctx)

        # Combined utility:  U = lambda * (1 - CO) + (1 - lambda) * RT
        y_true_comb = LAMBDA * (1.0 - ctx.y_label) + (1.0 - LAMBDA) * true_rt
        y_pred_comb = LAMBDA * (1.0 - pred_co) + (1.0 - LAMBDA) * pred_rt

        results_combined[name] = make_result(y_true_comb, y_pred_comb)
        print(f"{name:<18s} combined MAE = {results_combined[name]['mae']:.4f}")

    save_tables({
        "mae_remaining_time": mae_table(results_time),
        "uncertainty": uncertainty_table(unc_results),
        "mae_combined_utility_vs_diem": mae_table(results_combined, reference=DIEM_MAE),
    }, OUT_DIR, "model_evaluation", "EVALUATION OF THE PREDICTIVE MODELS ON THE TEST SETS (step 2b)")

    if args.no_figures:
        return
    plot_residual_distributions(
        results_time, OUT_DIR / "residuals_remaining_time.pdf",
        suptitle="Residual distribution - remaining time (days), true - predicted",
        value_label="Residual (days)",
        xlim=(-30.0, 30.0),
        ylim=None,
        binwidth=1.0,
        mae_fmt="{:.2f}",
        mae_suffix=" d",
    )
    plot_calibration_reliability(unc_results, OUT_DIR / "calibration_reliability.pdf")
    plot_mae_comparison(
        results_combined,
        DIEM_MAE,
        OUT_DIR / "mae_vs_diem.pdf",
        mine_label=f"This work (weighted sum, λ={LAMBDA})",
        reference_label="DIEM",
        suptitle="Combined-utility MAE comparison: this work vs DIEM",
    )
    plot_residual_distributions(
        results_combined, OUT_DIR / "residuals_combined_utility.pdf",
        suptitle=f"Residual distribution - combined utility (λ={LAMBDA})",
        value_label="Residual (combined utility)",
        color="purple",
    )


if __name__ == "__main__":
    main()
