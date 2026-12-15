#!/usr/bin/env python3
"""
How often what the predictive models promise for a recommended action (step 3) also happens in the
simulation (step 4), for every recommended point (case, rank) of the evaluation tables built by
5a_build_evaluation_tables.py: outputs/5_evaluation/<cs>/exhaustive_all_ranks.csv (one row per point,
predictions and simulated means) and exhaustive_runs.csv (the single simulation runs, rank 0 = baseline).

Every comparison is against the "no recommendation" baseline, on its own side: the prediction with the
recommendation against the prediction without it, the simulated runs with the recommendation against
the simulated baseline runs.

Changes of the two KPIs:
  - outcome: absolute change of the probability of a positive outcome, in percentage points
    (predicted probability; share of positive runs in the simulation);
  - remaining time: relative change, in % of the baseline remaining time (negative = shorter).
"Improves" means a strictly better value (outcome higher, time shorter), except that in the simulation
an outcome with all runs positive both with and without the recommendation counts as improved: it
cannot do better.

Reported, for each case study, first as detailed tables (sections 1-3, on all the recommended points),
then as a compact SUMMARY:
  1. per KPI: of the points whose prediction improves the KPI, how many improve it in the simulation too
     (2x2 table predicted improves yes/no x simulated improves yes/no), against the reference of the points
     whose prediction does NOT improve it but the simulation does anyway: if the model's yes/no carried no
     information the two shares would be equal, so their difference (yes - no) measures how informative it is;
  2. the same for the points improving BOTH KPIs and for the points improving AT LEAST ONE of them (the union:
     improving the outcome + improving the time - improving both);
  3. the same for the "good" points: a point is good when it improves one KPI by at least --x (pp for the
     outcome, % for the time) and worsens the other by at most --y; judged with the same rule on the
     predicted and on the simulated changes. (x = 0, y = 0 gives back "improves both"; x = 0 with no limit
     on y "improves at least one".)
  4. expected value with the recommendation, E_p { E_r [ (sum_i S_i) / n_sim ] } (averaged over the ranks of
     a prefix, then over the prefixes), on the points of each table of sections 1-3 that the PREDICTION says
     improve (the RQ2 table of the thesis), whatever the simulation says, so that the false positives are
     averaged in too: the outcome, the time, both KPIs, at least one KPI, and the good points, with the share
     of prefixes left with at least one -- simulated and predicted for each quantity, where (sum_i S_i) / n_sim is:
       outcome, simulated: the share of positive runs (S_i = 1 if run i is positive);
       outcome, predicted: the predicted probability of a positive outcome;
       time, simulated:    the mean remaining time over the runs (S_i = remaining time of run i);
       time, predicted:    the predicted remaining time;
     all with the recommendation, times in days; how much the recommendation shortens the time, the same
     average of the baseline remaining time minus the one with the recommendation, in days (positive = shorter;
     simulated: means over the runs, predicted: the predicted remaining times); and how often it shortens it:
       time won, simulated: the share of the n_sim x n_sim (run with the recommendation, baseline run) pairs
                            in which the run with the recommendation is shorter (ties 1/2), sim_time_win_share;
       time won, predicted: the confidence filter's probability that the time with the recommendation is
                            shorter than without it, prob_time_better;
     0.5 = no effect, above 0.5 = the recommendation shortens the time.
  5. precision and recall per prefix instead of per point (the RQ1 table of the thesis), for the outcome, the
     time, both KPIs and at least one KPI: a prefix is predicted yes when at least one of its points is,
     simulated yes when at least one of its points is, and confirmed when at least one point is yes on both
     sides, so that the recommendation expected to improve is also one that does;
     precision = confirmed / predicted yes, recall = confirmed / simulated yes. Every prefix weighs the same
     however many points it has; the prefixes without any recommendation have no points and are left out.
(Step 3's rank numbers are only the order of the candidate list, not a preference: no rank is analysed apart.)

Writes outputs/5_evaluation/agreement.txt (the report) and .csv (the numbers, one row per case study,
selection and quantity), and the per-point values and flags in
outputs/5_evaluation/<cs>/exhaustive_agreement_points.csv.

Usage (from the repository root):
    python pipeline/5_evaluation/5b_agreement.py --x 5 --y 10
    python pipeline/5_evaluation/5b_agreement.py --case_studies "BPI12,BPI12_sim" --x 5 --y 10
"""
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from common import config, paths
from common.config import case_id_name
from evaluation.agreement import agreement, build_points, load_tables, prefix_agreement
from predictive_models.predictive_models_functions import SECONDS_PER_DAY

DEFAULT_CASE_STUDIES = ",".join(config.DEFAULT_CASE_STUDIES)
OUT_STEM = "agreement"
# section 4 selections: the points that the prediction says improve the outcome, the time, both, at least one KPI,
# and the predicted good points (pred_improves_<key>, pred_good); the values are their titles in the report
SELECTIONS = {"outcome": "predicted to improve the outcome", "time": "predicted to improve the time",
              "both": "predicted to improve both KPIs", "any": "predicted to improve at least one KPI",
              "good": "predicted good points"}


def prefix_lines(prefix: dict) -> list[str]:
    """Report lines of section 5.

    Args:
        prefix: one dict returned by prefix_agreement per KPI, keyed "outcome", "time", "both", "any".

    Returns:
        The lines of section 5, ending with an empty line.
    """
    lines = ["5. Per prefix (a prefix counts once; confirmed = at least one point predicted AND simulated yes)",
             "                 predicted yes    simulated yes    confirmed   precision   recall"]
    for kpi, a in prefix.items():
        lines.append(f"   {kpi:13s} {a['prefix_pred_yes']:5d} / {a['n_prefixes']:<6d} {a['prefix_sim_yes']:5d} / "
                     f"{a['n_prefixes']:<6d} {a['prefix_confirmed']:9d}   {a['prefix_precision_pct']:8.1f}%"
                     f"   {a['prefix_recall_pct']:5.1f}%")
    return lines + [""]


def expected_over_prefixes(p: pd.DataFrame, column: str) -> float:
    """E_p { E_r [column] }: mean over the ranks of each prefix, then over the prefixes.

    Args:
        p: the points (one row per (case, rank)).
        column: the per-point value to average.

    Returns:
        The mean, a float; every prefix weighs the same however many ranks it has.
    """
    # groupby(...).mean(): one value per prefix (mean over its ranks); the last .mean(): over the prefixes
    return float(p.groupby(case_id_name)[column].mean().mean())


def format_agreement(title: str, a: dict, what: str = "improves") -> list[str]:
    """Report lines of one 2x2 table.

    Args:
        title: heading of the table, e.g. "remaining time".
        a: the dict returned by agreement.
        what: the word used in the lines ("improves" or "good").

    Returns:
        The lines: counts and shares, the reference, the 2x2 table, an empty line.
    """
    lines = [f"  {title}",
             f"    predicted {what} : {a['pred_yes']:5d} of {a['n_points']} points ({a['pred_yes_pct']:.1f}%)",
             f"    of these, simulated {what} too: {a['pred_yes_sim_yes']:5d} ({a['sim_yes_given_pred_yes_pct']:.1f}%)"
             f"  -- {a['pred_yes_sim_yes_of_all_pct']:.1f}% of all points"]
    lines.append(f"    reference -- predicted NOT {what} ({a['pred_no']} points), simulated {what} anyway: "
                 f"{a['pred_no_sim_yes']:5d} ({a['sim_yes_given_pred_no_pct']:.1f}%)  "
                 f"=> yes - no = {a['yes_minus_no_pp']:+.1f} pp (0 = the model's yes/no says nothing)")
    lines += ["                              simulated yes   simulated no",
              f"    predicted yes          {a['pred_yes_sim_yes']:15d} {a['pred_yes_sim_no']:14d}",
              f"    predicted no           {a['pred_no_sim_yes']:15d} {a['pred_no_sim_no']:14d}", ""]
    return lines


def detailed_tables(p: pd.DataFrame, x: float, y: float):
    """Sections 1-3 on all the points: the 2x2 tables, with the reference shares.

    Args:
        p: the points from build_points (changes and flags).
        x, y: the thresholds of a good point, only written in the section 3 title.

    Returns:
        lines: the report lines of sections 1-3.
        rows: one CSV row (dict) per table, with the agreement values.
        summary: the agreement dict of each table, keyed "outcome", "time", "both", "any", "good" (for the SUMMARY).
    """
    lines, rows = [], []
    summary = {}

    def add(section, a):  # one CSV row for the table of a section
        rows.append({"selection": "all", "section": section, **a})

    lines.append("1. Per KPI")
    for kpi, label in (("outcome", "outcome (probability of a positive outcome)"), ("time", "remaining time")):
        a = agreement(p[f"pred_improves_{kpi}"], p[f"sim_improves_{kpi}"])
        lines += format_agreement(label, a)
        add(f"1_{kpi}", a)
        summary[kpi] = a

    lines.append("2. Both KPIs, at least one KPI")
    for kpi, label in (("both", "improves outcome AND remaining time"),
                       ("any", "improves outcome OR remaining time (at least one)")):
        a = agreement(p[f"pred_improves_{kpi}"], p[f"sim_improves_{kpi}"])
        lines += format_agreement(label, a)
        add(f"2_{kpi}", a)
        summary[kpi] = a

    lines.append(f"3. Good points (one KPI improved by >= {x:g} -- pp / % -- the other worsened by <= {y:g})")
    a = agreement(p["pred_good"], p["sim_good"])
    lines += format_agreement("good", a, what="good")
    add("3_good", a)
    summary["good"] = a
    return lines, rows, summary


def expected_values(p: pd.DataFrame) -> dict:
    """Section 4, E_p{ E_r[...] } on the points p (mean over the ranks of a prefix, then over the prefixes),
    with the recommendation, simulated and predicted --
    outcome: share of positive runs (predicted: probability of a positive outcome);
    time: mean remaining time over the runs (predicted: the predicted remaining time), in days;
    time reduction: baseline remaining time minus remaining time with the recommendation, in days (positive =
    shorter; simulated: means over the runs, predicted: the predicted remaining times);
    time won: share of the (run with the recommendation, baseline run) pairs in which the recommendation is
    shorter (predicted: the confidence filter's probability that the time with the recommendation is shorter).

    Args:
        p: the points to average over (all of them, or the good ones only).

    Returns:
        A dict: out_sim, out_pred (between 0 and 1), out_gain_sim, out_gain_pred (between -1 and 1), time_sim_days, time_pred_days, time_red_sim_days,
        time_red_pred_days, time_win_sim, time_win_pred (between 0 and 1, 0.5 = no effect).
    """
    e = lambda c: expected_over_prefixes(p, c)  # shorthand: E_p{E_r[column c]}
    # each quantity simulated and predicted, side by side
    return {"out_sim": e("sim_status_method_mean"),
            "out_pred": e("pred_status_with_rec"),
            # outcome gain: with - without the recommendation (0.05 = 5 percentage points; 0 at the ceiling)
            "out_gain_sim": e("sim_d_outcome_pp") / 100.0,
            "out_gain_pred": e("pred_d_outcome_pp") / 100.0,
            "time_sim_days": e("sim_remaining_time_method_mean") / SECONDS_PER_DAY,
            "time_pred_days": e("pred_remaining_time_with_rec") / SECONDS_PER_DAY,
            "time_red_sim_days": e("sim_time_reduction") / SECONDS_PER_DAY,
            "time_red_pred_days": e("pred_time_reduction") / SECONDS_PER_DAY,
            "time_win_sim": e("sim_time_win_share"),
            "time_win_pred": e("prob_time_better"),
            }


def formula_lines(expected: dict, coverage: dict, n_prefixes: int) -> list[str]:
    """Section 4 in detail: the expected values of each selection, simulated vs predicted.

    Args:
        expected: one dict returned by expected_values per selection, keyed as SELECTIONS.
        coverage: number of prefixes with at least one point of the selection, keyed as SELECTIONS.
        n_prefixes: number of prefixes of the case study.

    Returns:
        The report lines of section 4, ending with an empty line.
    """
    lines = ["4. E_p{ E_r[ (sum_i S_i) / n_sim ] } with the recommendation -- simulation vs prediction,",
             "   on the points that the PREDICTION says improve / are good (the predicted yes of sections 1-3)"]
    for selection, title in SELECTIONS.items():
        v = expected[selection]
        lines.append(f"  {title} ({coverage[selection]} of {n_prefixes} prefixes)")
        for label, sim_key, pred_key in (
                ("outcome: share of positive runs / predicted probability", "out_sim", "out_pred"),
                ("outcome gain: with - without recommendation", "out_gain_sim", "out_gain_pred"),
                ("remaining time, days: mean over the runs / predicted", "time_sim_days", "time_pred_days"),
                ("time reduction, days: baseline - with recommendation", "time_red_sim_days", "time_red_pred_days"),
                ("time won: share of run pairs shorter / P(shorter)", "time_win_sim", "time_win_pred")):
            lines.append(f"    {label:58s} simulated {v[sim_key]:8.3f}   predicted {v[pred_key]:8.3f}   "
                         f"difference {v[sim_key] - v[pred_key]:+.3f}")
    return lines + [""]


def summary_block(summary: dict, expected: dict, coverage: dict, n_prefixes: int, x: float, y: float) -> list[str]:
    """The compact summary of a case study.

    Args:
        summary: the agreement dicts from detailed_tables ("outcome", "time", "both", "any", "good").
        expected, coverage, n_prefixes: as in formula_lines.
        x, y: the thresholds of a good point, only written in the text.

    Returns:
        The SUMMARY lines, ending with an empty line.
    """
    lines = ["SUMMARY",
             "1-2. Is the predicted improvement seen in the simulation too? (all points)",
             "                 predicted        confirmed   if predicted NO,      discrimination",
             "                 improves         by sim      sim improves anyway   (yes - no)"]
    for kpi in ("outcome", "time", "both", "any"):
        a = summary[kpi]
        # fields padded to start under the header's columns (17, 34, 46, 68)
        lines.append(f"   {kpi:13s} " + f"{a['pred_yes']:5d} ({a['pred_yes_pct']:3.0f}%)".ljust(17)
                     + f"{a['sim_yes_given_pred_yes_pct']:3.0f}%".ljust(12)
                     + f"{a['sim_yes_given_pred_no_pct']:3.0f}%".ljust(22)
                     + f"{a['yes_minus_no_pp']:+4.0f}")
    g = summary["good"]
    lines += ["",
              f"3. Good points (x = {x:g}, y = {y:g})",
              f"   {g['pred_yes']} good points ({g['pred_yes_pct']:.0f}%), in {coverage['good']} of {n_prefixes} prefixes "
              f"({100.0 * coverage['good'] / n_prefixes:.0f}%); good in the simulation too: {g['sim_yes_given_pred_yes_pct']:.0f}%",
              "",
              "4. Expected value with the recommendation (formula E_p{E_r[...]})",
              "   outcome: share of positive runs / predicted probability; outcome gain: with - without;",
              "   time: remaining time in days;",
              "   time reduction: baseline - with recommendation, days (positive = shorter);",
              "   time won: share of the (recommendation, baseline) run pairs with the recommendation shorter /",
              "   predicted P(time with < without) -- 0.5 = no effect",
              "   columns: the points that the prediction says improve the outcome / the time / both /",
              "   at least one KPI, and the predicted good points",
              " " * 28 + "".join(f"{s:>10s}" for s in SELECTIONS)]
    for kpi, sim_key, pred_key, fmt in (("outcome", "out_sim", "out_pred", ".3f"),
                                        ("outcome gain", "out_gain_sim", "out_gain_pred", ".3f"),
                                        ("time, days", "time_sim_days", "time_pred_days", ".2f"),
                                        ("reduction", "time_red_sim_days", "time_red_pred_days", ".2f"),
                                        ("time won", "time_win_sim", "time_win_pred", ".3f")):
        for side, key in (("simulated", sim_key), ("predicted", pred_key)):
            name = kpi if side == "simulated" else ""
            lines.append(f"   {name:12s} {side:12s}" + "".join(f"{expected[s][key]:10{fmt}}" for s in SELECTIONS))
    # share of the prefixes with at least one point of the selection
    lines.append(f"   {'prefixes covered':25s}" + "".join(f"{100.0 * coverage[s] / n_prefixes:9.0f}%" for s in SELECTIONS))
    return lines + [""]


def analyse_case_study(case_study: str, p: pd.DataFrame, x: float, y: float):
    """Report lines (detailed tables, then the summary) and CSV rows of one case study.

    Args:
        case_study: case study name, written in the report and in the CSV rows.
        p: the points from build_points.
        x, y: the thresholds of a good point.

    Returns:
        lines: the report lines of the case study (sections 1-4, then the SUMMARY).
        rows: the CSV rows (dicts), each with the case_study field.
    """
    n_prefixes = p[case_id_name].nunique()  # distinct cases = prefixes
    lines = [f"{case_study}  ({len(p)} recommended points, {n_prefixes} prefixes)", ""]
    detail_lines, rows, summary = detailed_tables(p, x, y)
    # the points of each table that the prediction says improve / are good, whatever the simulation says: the
    # expected values then measure what following such a recommendation brings in the simulation, the false
    # positives included (whether the direction is right is in sections 1-3 and 5)
    selected = {s: p[p["pred_good" if s == "good" else f"pred_improves_{s}"]] for s in SELECTIONS}
    coverage = {s: q[case_id_name].nunique() for s, q in selected.items()}
    # an empty selection: all the section 4 values NaN, with the same keys
    no_points = {k: np.nan for k in expected_values(p)}
    expected = {s: expected_values(q) if not q.empty else no_points for s, q in selected.items()}
    for selection, values in expected.items():  # one CSV row per selection for section 4
        rows.append({"selection": selection, "section": "4_expected_values", "n_points": len(selected[selection]),
                     "prefixes": coverage[selection], "prefixes_total": n_prefixes, **values})
    # section 5: precision and recall per prefix, one CSV row per KPI
    prefix = {kpi: prefix_agreement(p, p[f"pred_improves_{kpi}"], p[f"sim_improves_{kpi}"])
              for kpi in ("outcome", "time", "both", "any")}
    for kpi, a in prefix.items():
        rows.append({"selection": "all", "section": f"5_prefix_{kpi}", **a})
    lines += (detail_lines + formula_lines(expected, coverage, n_prefixes) + prefix_lines(prefix)
              + summary_block(summary, expected, coverage, n_prefixes, x, y))
    return lines, [{"case_study": case_study, **r} for r in rows]


def main():
    """Parse the command line, analyse every case study, write the report (.txt), the numbers (.csv) and the
    per-point tables."""
    parser = argparse.ArgumentParser(description="Agreement between the predicted and the simulated effect of "
                                                 "the recommended actions (see the module docstring).")
    parser.add_argument("--case_studies", type=str, default=DEFAULT_CASE_STUDIES,
                        help=f'Comma-separated case studies (default: "{DEFAULT_CASE_STUDIES}")')
    parser.add_argument("--x", type=float, default=5.0,
                        help="Good point: minimum improvement of one KPI (pp for the outcome, %% for the time)")
    parser.add_argument("--y", type=float, default=5.0,
                        help="Good point: maximum worsening of the other KPI (pp for the outcome, %% for the time)")
    args = parser.parse_args()

    # the report, one string per line, joined and written at the end
    lines = ["=" * 110,
             "PREDICTED vs SIMULATED EFFECT OF THE RECOMMENDED ACTIONS",
             f"Written by 5b_agreement.py - {datetime.now():%Y-%m-%d %H:%M:%S} | "
             f"method {config.METHOD} | good points x = {args.x:g}, y = {args.y:g}",
             "=" * 110,
             "Changes against the no-recommendation baseline, each on its own side. Outcome: percentage points of the",
             "probability of a positive outcome; time: % of the baseline remaining time. Simulation: means over the runs;",
             "an outcome positive in every run both with and without the recommendation counts as improved.",
             ""]
    rows = []  # the rows of the .csv, one dict per (case study, selection, section)
    for cs in [c.strip() for c in args.case_studies.split(",") if c.strip()]:
        try:
            points, runs = load_tables(cs)
        except (FileNotFoundError, ValueError) as e:  # missing tables: skip this case study, go on with the others
            print(f"[SKIPPED] {cs}: {e}")
            lines += [f"{cs}: skipped ({e})", ""]
            continue
        p = build_points(points, runs, args.x, args.y)
        cs_lines, cs_rows = analyse_case_study(cs, p, args.x, args.y)
        lines += cs_lines + ["-" * 110, ""]
        rows += cs_rows
        # per-point values and flags, next to the evaluation tables
        points_path = paths.evaluation_dir(cs) / f"{config.METHOD}_agreement_points.csv"
        p.to_csv(points_path, index=False)
        print(f"[OK] {cs}: {len(p)} points -> {points_path}")

    out_dir = paths.ensure_dir(paths.EVALUATION)
    (out_dir / f"{OUT_STEM}.txt").write_text("\n".join(lines), encoding="utf-8")
    pd.DataFrame(rows).to_csv(out_dir / f"{OUT_STEM}.csv", index=False)
    print("\n".join(lines))
    print(f"Saved {out_dir / (OUT_STEM + '.txt')} and {out_dir / (OUT_STEM + '.csv')}")


if __name__ == "__main__":
    main()
