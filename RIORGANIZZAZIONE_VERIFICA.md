# Verifica: codice originale vs nuova struttura

150 OK, 0 DIFF su 150 confronti

## 3b summary: 1/1 OK
- [OK] recommendations_summary.csv -- 20 rows x 7 cols

## 5a tables: 35/35 OK
- [OK] BAC/exhaustive_all_ranks.csv -- 2293 rows x 23 cols
- [OK] BAC/exhaustive_runs.csv -- 41690 rows x 8 cols
- [OK] BAC/exhaustive/rank_1_of_5.csv -- 1871 rows x 23 cols
- [OK] BAC/exhaustive/rank_2_of_5.csv -- 381 rows x 23 cols
- [OK] BAC/exhaustive/rank_3_of_5.csv -- 41 rows x 23 cols
- [OK] BAC/exhaustive/rank_4_of_5.csv -- 0 rows x 0 cols
- [OK] BAC/exhaustive/rank_5_of_5.csv -- 0 rows x 0 cols
- [OK] BPI12/exhaustive_all_ranks.csv -- 978 rows x 23 cols
- [OK] BPI12/exhaustive_runs.csv -- 16010 rows x 8 cols
- [OK] BPI12/exhaustive/rank_1_of_5.csv -- 601 rows x 23 cols
- [OK] BPI12/exhaustive/rank_2_of_5.csv -- 215 rows x 23 cols
- [OK] BPI12/exhaustive/rank_3_of_5.csv -- 149 rows x 23 cols
- [OK] BPI12/exhaustive/rank_4_of_5.csv -- 13 rows x 23 cols
- [OK] BPI12/exhaustive/rank_5_of_5.csv -- 0 rows x 0 cols
- [OK] bpi17_before/exhaustive_all_ranks.csv -- 1436 rows x 23 cols
- [OK] bpi17_before/exhaustive_runs.csv -- 26540 rows x 8 cols
- [OK] bpi17_before/exhaustive/rank_1_of_5.csv -- 1168 rows x 23 cols
- [OK] bpi17_before/exhaustive/rank_2_of_5.csv -- 228 rows x 23 cols
- [OK] bpi17_before/exhaustive/rank_3_of_5.csv -- 34 rows x 23 cols
- [OK] bpi17_before/exhaustive/rank_4_of_5.csv -- 6 rows x 23 cols
- [OK] bpi17_before/exhaustive/rank_5_of_5.csv -- 0 rows x 0 cols
- [OK] bpi17_after/exhaustive_all_ranks.csv -- 2345 rows x 23 cols
- [OK] bpi17_after/exhaustive_runs.csv -- 41850 rows x 8 cols
- [OK] bpi17_after/exhaustive/rank_1_of_5.csv -- 1799 rows x 23 cols
- [OK] bpi17_after/exhaustive/rank_2_of_5.csv -- 490 rows x 23 cols
- [OK] bpi17_after/exhaustive/rank_3_of_5.csv -- 56 rows x 23 cols
- [OK] bpi17_after/exhaustive/rank_4_of_5.csv -- 0 rows x 0 cols
- [OK] bpi17_after/exhaustive/rank_5_of_5.csv -- 0 rows x 0 cols
- [OK] BPI12_sim/exhaustive_all_ranks.csv -- 924 rows x 23 cols
- [OK] BPI12_sim/exhaustive_runs.csv -- 15470 rows x 8 cols
- [OK] BPI12_sim/exhaustive/rank_1_of_5.csv -- 623 rows x 23 cols
- [OK] BPI12_sim/exhaustive/rank_2_of_5.csv -- 210 rows x 23 cols
- [OK] BPI12_sim/exhaustive/rank_3_of_5.csv -- 74 rows x 23 cols
- [OK] BPI12_sim/exhaustive/rank_4_of_5.csv -- 15 rows x 23 cols
- [OK] BPI12_sim/exhaustive/rank_5_of_5.csv -- 2 rows x 23 cols

## 5b agreement: 6/6 OK
- [OK] agreement.txt -- 487 lines
- [OK] agreement.csv -- 56 rows x 33 cols
- [OK] BAC/exhaustive_agreement_points.csv -- 2293 rows x 40 cols
- [OK] BPI12/exhaustive_agreement_points.csv -- 978 rows x 40 cols
- [OK] bpi17_before/exhaustive_agreement_points.csv -- 1436 rows x 40 cols
- [OK] bpi17_after/exhaustive_agreement_points.csv -- 2345 rows x 40 cols

## 5c default vs new: 2/2 OK
- [OK] default_vs_new.txt -- 124 lines
- [OK] default_vs_new.csv -- 48 rows x 13 cols

## 4c validation: 2/2 OK
- [OK] baseline_vs_real_validation.csv (old columns minus sim_full_*) -- 4 rows x 36 cols
- [OK] simulated_log_vs_real.csv (= sim_full_* rows of the old table) -- 1 rows x 11 cols

## 4b summary: 7/7 OK
- [OK] BAC/simulation_summary.txt (--summary_only, full results; vs committed) -- 24 lines
- [OK] BPI12/simulation_summary.txt (--summary_only, full results; vs committed) -- 24 lines
- [OK] bpi17_before/simulation_summary.txt (--summary_only, full results; vs committed) -- 24 lines
- [OK] bpi17_after/simulation_summary.txt (--summary_only, full results; vs committed) -- 24 lines
- [OK] BPI12_sim/simulation_summary.txt (--summary_only, full results; vs committed) -- 24 lines
- [OK] BAC/simulation_summary.txt (seeded test run, 2 runs) -- 24 lines
- [OK] BPI12/simulation_summary.txt (seeded test run, 2 runs) -- 24 lines

## checks --validate: 4/4 OK
- [OK] BAC (exit code 0 vs 0) -- 9 lines compared
- [OK] BPI12 (exit code 0 vs 0) -- 9 lines compared
- [OK] bpi17_before (exit code 0 vs 0) -- 9 lines compared
- [OK] bpi17_after (exit code 0 vs 0) -- 9 lines compared

## checks inspect: 4/4 OK
- [OK] BAC_exhaustive_rank1_20191003726_comparison.csv -- 2 rows x 13 cols
- [OK] BAC_exhaustive_rank1_20191011498_comparison.csv -- 6 rows x 13 cols
- [OK] BAC_exhaustive_rank1_20191012856_comparison.csv -- 2 rows x 13 cols
- [OK] BAC_exhaustive_rank1_recommendation_check.csv -- 30 rows x 7 cols

## 6b --list_candidates: 4/4 OK
- [OK] BAC -- 24 lines compared
- [OK] BPI12 -- 23 lines compared
- [OK] bpi17_before -- 31 lines compared
- [OK] bpi17_after -- 31 lines compared

## 6b figures: 11/11 OK
- [OK] BAC/BAC_20191002825_exhaustive_predicted_vs_simulated.png -- pixels differing: 0.000%
- [OK] BAC/BAC_20191007560_exhaustive_predicted_vs_simulated.png -- pixels differing: 0.000%
- [OK] BAC/BAC_20191007587_exhaustive_predicted_vs_simulated.png -- pixels differing: 0.000%
- [OK] BAC/BAC_20191008566_exhaustive_predicted_vs_simulated.png -- pixels differing: 0.000%
- [OK] BAC/BAC_20191012606_exhaustive_predicted_vs_simulated.png -- pixels differing: 0.000%
- [OK] BPI12/BPI12_199014_exhaustive_predicted_vs_simulated.png -- pixels differing: 0.000%
- [OK] BPI12/BPI12_206147_exhaustive_predicted_vs_simulated.png -- pixels differing: 0.000%
- [OK] BPI12/BPI12_207266_exhaustive_predicted_vs_simulated.png -- pixels differing: 0.000%
- [OK] BPI12/BPI12_207440_exhaustive_predicted_vs_simulated.png -- pixels differing: 0.000%
- [OK] BPI12/BPI12_207674_exhaustive_predicted_vs_simulated.png -- pixels differing: 0.000%
- [OK] BPI12/BPI12_209087_exhaustive_predicted_vs_simulated.png -- pixels differing: 0.000%

## 8e figures: 1/1 OK
- [OK] BPI12_206645_exhaustive_real_vs_sim_approach.png -- pixels differing: 0.000%

## 8e --list_candidates: 1/1 OK
- [OK] plot_real_vs_sim_approach -- 12 lines compared

## 6a figures: 8/8 OK
- [OK] BAC: selected case -- ['pareto_BAC_20191011319_exhaustive.jpg'] vs ['pareto_BAC_20191011319_exhaustive.jpg']
- [OK] BAC: image (the title has the run time) -- pixels differing: 0.009%, all in rows 85-127 of 2850 (title band)
- [OK] BPI12: selected case -- ['pareto_BPI12_207128_exhaustive.jpg'] vs ['pareto_BPI12_207128_exhaustive.jpg']
- [OK] BPI12: image (the title has the run time) -- pixels differing: 0.013%, all in rows 86-127 of 2850 (title band)
- [OK] bpi17_before: selected case -- ['pareto_bpi17_before_Application_1229707182_exhaustive.jpg'] vs ['pareto_bpi17_before_Application_1229707182_exhaustive.jpg']
- [OK] bpi17_before: image (the title has the run time) -- pixels differing: 0.008%, all in rows 82-135 of 2850 (title band)
- [OK] bpi17_after: selected case -- ['pareto_bpi17_after_Application_216754029_exhaustive.jpg'] vs ['pareto_bpi17_after_Application_216754029_exhaustive.jpg']
- [OK] bpi17_after: image (the title has the run time) -- pixels differing: 0.007%, all in rows 84-127 of 2850 (title band)

## notebook -> .py: 8/8 OK
- [OK] cell5_0 -> mae_remaining_time.csv -- 4 rows x 4 cols
- [OK] cell9_0 -> uncertainty.csv -- 4 rows x 8 cols
- [OK] cell13_0 -> mae_combined_utility_vs_diem.csv -- 4 rows x 6 cols
- [OK] cell17_0 -> simulation_residuals.csv -- 4 rows x 8 cols
- [OK] cell19_0 -> case_durations.csv -- 8 rows x 6 cols
- [OK] cell21_0 -> training_logs.csv -- 2 rows x 8 cols
- [OK] cell21_1 -> activity_presence.csv -- 17 rows x 4 cols
- [OK] cell22_0 -> models_on_real_test.csv -- 2 rows x 9 cols

## experiments: 4/4 OK
- [OK] time_target_comparison.txt (--truncation_only) -- 62 lines
- [OK] time_target_comparison.csv (--truncation_only) -- 20 rows x 39 cols
- [OK] sweep.csv (--max_cases 50) -- 8 rows x 25 cols
- [OK] sweep.txt (--max_cases 50) -- 69 lines

## 1 preprocessing (BAC): 5/5 OK
- [OK] preprocessed_data_vt.csv -- 205756 rows x 32 cols
- [OK] train_data_vt.csv -- 164257 rows x 32 cols
- [OK] test_data_vt.csv -- 14147 rows x 32 cols
- [OK] test_log_vt.csv -- 6237 rows x 32 cols
- [OK] test_log_with_last_act_vt.csv -- 1876 rows x 32 cols

## 0a filter W_: 3/3 OK
- [OK] BPI12 .xes (identical except the order of the <extension> header lines) -- 448861 lines, 19801473 bytes
- [OK] bpi17_before .xes (identical except the order of the <extension> header lines) -- 1868388 lines, 88434703 bytes
- [OK] bpi17_after .xes (identical except the order of the <extension> header lines) -- 1626188 lines, 74475397 bytes

## 0b Petri net: 5/5 OK
- [OK] BAC -- 58 transitions, 15 places, 116 arcs
- [OK] BPI12 -- 29 transitions, 19 places, 58 arcs
- [OK] bpi17_before -- 86 transitions, 20 places, 172 arcs
- [OK] bpi17_after -- 87 transitions, 20 places, 174 arcs
- [OK] petri_net_quality.csv (fitness1 rows) -- 5 rows x 15 cols

## 3a recommend (BPI12, all cases, PYTHONHASHSEED=0): 5/5 OK
- [OK] recommendations_BPI12_exhaustive_top1of5.csv -- 623 rows x 3 cols
- [OK] recommendations_BPI12_exhaustive_top2of5.csv -- 623 rows x 3 cols
- [OK] recommendations_BPI12_exhaustive_top3of5.csv -- 623 rows x 3 cols
- [OK] recommendations_BPI12_exhaustive_top4of5.csv -- 623 rows x 3 cols
- [OK] recommendations_BPI12_exhaustive_top5of5.csv -- 623 rows x 3 cols

## 4b seeded simulation (PYTHONHASHSEED=0): 34/34 OK
- [OK] BAC/baseline/sim_1.csv -- 40 rows x 18 cols
- [OK] BAC/baseline/sim_2.csv -- 41 rows x 18 cols
- [OK] BAC/exhaustive/1/excluded_no_recommendation.csv -- 5 rows x 1 cols
- [OK] BAC/exhaustive/1/sim_1.csv -- 40 rows x 18 cols
- [OK] BAC/exhaustive/1/sim_2.csv -- 42 rows x 18 cols
- [OK] BAC/exhaustive/2/excluded_no_recommendation.csv -- 1495 rows x 1 cols
- [OK] BAC/exhaustive/2/sim_1.csv -- 24 rows x 18 cols
- [OK] BAC/exhaustive/2/sim_2.csv -- 24 rows x 18 cols
- [OK] BAC/exhaustive/3/excluded_no_recommendation.csv -- 1835 rows x 1 cols
- [OK] BAC/exhaustive/3/sim_1.csv -- 16 rows x 5 cols
- [OK] BAC/exhaustive/3/sim_2.csv -- 16 rows x 5 cols
- [OK] BAC/exhaustive/4/excluded_no_recommendation.csv -- 1876 rows x 1 cols
- [OK] BAC/exhaustive/4/sim_1.csv -- 16 rows x 5 cols
- [OK] BAC/exhaustive/4/sim_2.csv -- 16 rows x 5 cols
- [OK] BAC/exhaustive/5/excluded_no_recommendation.csv -- 1876 rows x 1 cols
- [OK] BAC/exhaustive/5/sim_1.csv -- 16 rows x 5 cols
- [OK] BAC/exhaustive/5/sim_2.csv -- 16 rows x 5 cols
- [OK] BPI12/baseline/sim_1.csv -- 73 rows x 310 cols
- [OK] BPI12/baseline/sim_2.csv -- 62 rows x 310 cols
- [OK] BPI12/exhaustive/1/excluded_no_recommendation.csv -- 22 rows x 1 cols
- [OK] BPI12/exhaustive/1/sim_1.csv -- 69 rows x 310 cols
- [OK] BPI12/exhaustive/1/sim_2.csv -- 77 rows x 310 cols
- [OK] BPI12/exhaustive/2/excluded_no_recommendation.csv -- 408 rows x 1 cols
- [OK] BPI12/exhaustive/2/sim_1.csv -- 51 rows x 310 cols
- [OK] BPI12/exhaustive/2/sim_2.csv -- 51 rows x 310 cols
- [OK] BPI12/exhaustive/3/excluded_no_recommendation.csv -- 474 rows x 1 cols
- [OK] BPI12/exhaustive/3/sim_1.csv -- 51 rows x 310 cols
- [OK] BPI12/exhaustive/3/sim_2.csv -- 51 rows x 310 cols
- [OK] BPI12/exhaustive/4/excluded_no_recommendation.csv -- 610 rows x 1 cols
- [OK] BPI12/exhaustive/4/sim_1.csv -- 45 rows x 5 cols
- [OK] BPI12/exhaustive/4/sim_2.csv -- 45 rows x 5 cols
- [OK] BPI12/exhaustive/5/excluded_no_recommendation.csv -- 623 rows x 1 cols
- [OK] BPI12/exhaustive/5/sim_1.csv -- 45 rows x 5 cols
- [OK] BPI12/exhaustive/5/sim_2.csv -- 45 rows x 5 cols
