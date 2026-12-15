# Riorganizzazione del repository

Piano per passare dalla struttura attuale (`multi_obj/` con script numerati e `case_studies/<cs>/` che mescola
input e output) a una struttura con codice, input e output separati.

## Stato (27/11/2026)

Applicato sul branch `riorganizzazione` (worktree `tesi magistrale/Code_riorganizzazione`), fasi 0-5 e parte della 6.
Differenze rispetto al piano:
- **Dati e output restano tracciati** (spostati con `git mv`): se il branch smettesse di tracciarli, il merge li
  cancellerebbe dalla cartella `Code/`. Smettere di tracciarli è un passo successivo, su `main` dopo il merge:
  `git rm -r --cached data outputs` + `.gitignore` (i file restano sul disco).
- **Modelli risalvati**: i `.joblib` dei modelli CatBoost erano pickle che citavano `utils.predictive_models_functions`;
  sono stati caricati con un alias del vecchio nome e risalvati, e le predizioni (predict, probabilità, incertezze) dei
  22 modelli sul test set sono identiche bit per bit prima e dopo.
- **Due divisioni in più**: le funzioni di predizione da `recommendation_functions.py` a
  `predictive_models/prediction.py`; quelle che leggono i risultati simulati da `simulation_functions.py` a
  `evaluation/simulation_results.py`. Eliminate due funzioni morte (`to_be_named`, `preparing_data_for_simulation`).
- **`load_split_time`** in `preprocessing/train_test_split.py`; **`OUTCOME_ACTIVITY`, `THESIS_NAMES`, `DIEM_MAE`** in
  `config.py`.
- **Script del test senza filtro** (`TEMP_files/test_no_confidence_filter/*.py`): lavorano su una copia del vecchio
  layout, quindi sono rimasti nell'archivio; nel repo ci sono solo i loro risultati
  (`outputs/experiments/confidence_filter/no_filter_test/results/`).
- **`checks/inspect_simulated_traces.py`**: `--method baseline|exhaustive` diventa `--scenario baseline|recommendation`.
- **Fase 6, aggiornamento del 15/12/2026**: merge in `main`; file `tesi_src.pth` creato nei due env; branch vecchi
  cancellati (in locale e su GitHub); i sorgenti LaTeX (`zzz_latex/`) sono usciti dal repo e stanno in
  `tesi magistrale/Tesi/latex/`, fuori da git. I 24 percorsi `multi_obj/...` della vecchia `presentation.tex` non sono
  stati aggiornati (la presentazione della discussione, `presentation_defense.tex`, non ne usa).
- Archivio di quanto tolto dal repo: `tesi magistrale/archivio_code/`.

**Verifica** (dettaglio in `RIORGANIZZAZIONE_VERIFICA.md`): gli stessi comandi, con gli stessi argomenti, lanciati sul
codice originale (worktree temporaneo fermo su `main`) e sulla nuova struttura: **150 confronti su 150 identici**
(tabelle degli step 3b, 4b, 4c, 5a, 5b, 5c; controlli `--validate`; liste dei casi candidati; figure 6a/6b/8e; tabelle
del notebook contro gli script nuovi; esperimenti; preprocessing di BAC; filtro W_; reti fitness1; 3a su BPI12;
simulazioni con seme fisso di BAC e BPI12). Due avvertenze emerse:
- **l'ordine dei rank dello step 3 dipende da `PYTHONHASHSEED`** (ordine di iterazione di un `set`): due esecuzioni del
  codice originale danno gli stessi insiemi di coppie raccomandate per ogni caso, ma a volte con i rank scambiati. Con
  `PYTHONHASHSEED=0` codice vecchio e nuovo coincidono esattamente (raccomandazioni e simulazioni). Anche l'ordine delle
  righe `<extension>` dei `.xes` scritti da pm4py dipende da questo.
- il report e le tabelle committati dello step 5b sono stati prodotti con `--y 5`, non con `--y 10` come indicava
  `CODICI DA RUNNARE.txt`.

Segnaposto: `<cs>` = case study (BAC, BPI12, bpi17_before, bpi17_after, BPI12_sim), `<m>` = metodo
(exhaustive), `<r>` = rank. I percorsi "attuali" sono relativi a `multi_obj/`.

Indice
1. Struttura di arrivo
2. Ordine di esecuzione nella nuova struttura (futuro README)
3. Mappa file attuale → nuova posizione
4. Interventi sul codice
5. Fasi della migrazione
6. Verifica finale
7. Punti aperti

---

## 1. Struttura di arrivo

```
Code/
├── README.md                       ex multi_obj/CODICI DA RUNNARE.txt (sezione 2 di questo file)
├── .gitignore                      + data/ e outputs/
├── src/                            libreria: solo pacchetti, uno per step della pipeline (3.2)
│   │                               (nel path di Python tramite un file .pth, 4.9)
│   ├── common/                     paths.py, config.py                         ← usati da tutti gli step
│   ├── log_preparation/            discovery.py                                ← step 0
│   ├── preprocessing/              pre_processing_functions.py, get_features.py, train_test_split.py ← step 1
│   ├── predictive_models/          predictive_models_functions.py, model_evaluation.py,
│   │                               data_normalization.py                       ← step 2
│   ├── recommender/                recommendation_functions.py, transition_system.py, setup_cache.py ← step 3
│   ├── simulation/                 simulation_functions.py, simulator_discovery.py, validation.py ← step 4
│   ├── evaluation/                 agreement.py                                ← step 5
│   ├── figures/                    case_selection.py                           ← step 6
│   ├── prosit/                     ex multi_obj/prosit/ (invariato)            ← simulatore esterno
│   └── start_time_estimator/       ex multi_obj/start_time_estimator/ (invariato) ← metodo di Vinci et al.
├── pipeline/
│   ├── 0_log_preparation/          0a_filter_W_activities.py, 0b_discover_petri_net.py, 0c_estimate_start_times.py
│   ├── 1_preprocessing/            1_preprocessing.py
│   ├── 2_predictive_models/        2a_train_models.py, 2b_evaluate_models.py
│   ├── 3_recommendations/          3a_recommend.py, 3b_summarise_recommendations.py
│   ├── 4_simulation/               4a_discover_simulator.py, 4b_simulate.py, 4c_validate_baseline.py,
│   │                               4d_simulator_vs_ground_truth.py
│   ├── 5_evaluation/               5a_build_evaluation_tables.py, 5b_agreement.py, 5c_default_vs_new.py
│   └── 6_figures/                  6a_plot_pareto_front.py, 6b_plot_case_comparison.py
├── experiments/
│   ├── time_target_comparison/     compare_time_target.py
│   ├── confidence_filter/          sweep.py, no_filter_test/
│   ├── fully_simulated_bpi12/      generate_simulated_training_set.py, plot_real_vs_sim_approach.py,
│   │                               validate_simulated_log.py, compare_bpi12_vs_bpi12sim.py
│   └── split_miner_discovery/      discover_split_miner.py
├── checks/                         inspect_simulated_traces.py
├── data/raw/<cs>/                  log originali, sola lettura
├── outputs/
│   ├── 0_log_preparation/<cs>/ … 6_figures/      un livello per step, poi per case study
│   └── experiments/<nome>/
└── thesis/                         ex zzz_latex/
```

Regole:
- **Solo file `.py`**, niente notebook.
- Gli script in `pipeline/`, `experiments/` e `checks/` **non si importano tra loro**: ciò che serve a più script sta
  in `src/`. Si lanciano sempre dalla radice `Code/`.
- `src/` contiene **solo pacchetti** (cartelle con `__init__.py`), nessun file `.py` sciolto. Ogni pacchetto
  corrisponde a uno step di `pipeline/`, tranne `common/` (trasversale) e i due metodi esterni `prosit/` e
  `start_time_estimator/`. Una funzione usata da più step sta nel pacchetto dello step che la "possiede" (es.
  `convert_dtypes_bpi12` in `preprocessing/`, anche se la usano 2-5).
- Gli import sono sempre `from <pacchetto>.<modulo> import ...` (es. `from recommender.recommendation_functions
  import ...`, `from common.paths import ...`). `utils/` non esiste più: gli import da `utils.` vanno riscritti (4.10).
- Nessuno script può chiamarsi come un pacchetto di `src/` (`common.py`, `preprocessing.py`, `simulation.py`,
  `evaluation.py`, `figures.py`, ...): la cartella dello script viene prima nel path di Python e lo coprirebbe.
- Uno script scrive solo dentro `outputs/<il suo step>/` (o `outputs/experiments/<nome>/`) e legge da `data/raw/`
  e dagli output degli step precedenti, sempre tramite `paths.py`.

---

## 2. Ordine di esecuzione nella nuova struttura (futuro README)

Due rami indipendenti, il predittivo (1-3) e il simulatore (0b, 4a), che si uniscono allo step 4b.

```
# --- 0. Preparazione dei log (solo BPI12, bpi17_before, bpi17_after per 0a e 0c)
python pipeline/0_log_preparation/0a_filter_W_activities.py
python pipeline/0_log_preparation/0b_discover_petri_net.py                       # tutti i case study, anche BAC
C:\Users\Utente\.conda\envs\prosimos_env\python.exe -s pipeline/0_log_preparation/0c_estimate_start_times.py

# --- 1. Preprocessing
python pipeline/1_preprocessing/1_preprocessing.py --case_study BAC              # idem per BPI12, bpi17_*

# --- 2. Modelli predittivi
python pipeline/2_predictive_models/2a_train_models.py
python pipeline/2_predictive_models/2b_evaluate_models.py                       # MAE, incertezza, DIEM

# --- 3. Raccomandazioni
python pipeline/3_recommendations/3a_recommend.py --case_study BAC --window_size 5 --k 5 --gamma_cls 0.5 --gamma_reg 0.5 --rebuild-cache
python pipeline/3_recommendations/3b_summarise_recommendations.py

# --- 4. Simulatore e simulazioni
python pipeline/4_simulation/4a_discover_simulator.py --case_study BAC           # rete 0b + log finale
python pipeline/4_simulation/4b_simulate.py --case_study BAC --n_sim 10 --k 5
python pipeline/4_simulation/4c_validate_baseline.py
python pipeline/4_simulation/4d_simulator_vs_ground_truth.py

# --- 5. Valutazione
python pipeline/5_evaluation/5a_build_evaluation_tables.py --case_studies "BAC,BPI12,bpi17_before,bpi17_after"
python pipeline/5_evaluation/5b_agreement.py --x 5 --y 10
python pipeline/5_evaluation/5c_default_vs_new.py

# --- 6. Figure
python pipeline/6_figures/6a_plot_pareto_front.py --k 5 --gamma_cls 0.5 --gamma_reg 0.5
python pipeline/6_figures/6b_plot_case_comparison.py --case_study BAC --list_candidates 8     # ex 8c
python pipeline/6_figures/6b_plot_case_comparison.py --case_study BAC --case_ids ...
```

Esperimento BPI12_sim (dopo 1 e 4a di BPI12):
```
python experiments/fully_simulated_bpi12/generate_simulated_training_set.py --source_case_study BPI12 --target_case_study BPI12_sim --max_depth_tree 3 --force_rediscover
# poi 0b, 2a, 3a, 4a, 4b, 5a, 5b con --case_studies BPI12_sim
python experiments/fully_simulated_bpi12/validate_simulated_log.py
python experiments/fully_simulated_bpi12/compare_bpi12_vs_bpi12sim.py
python experiments/fully_simulated_bpi12/plot_real_vs_sim_approach.py --case_study BPI12 --sim_case_study BPI12_sim
```

Le opzioni attuali (`--decision_at_split`, `--complete_running_activities`, `--min_next_share`, `--summary_only`,
`--keep_old`, ...) restano invariate e vanno riportate nel README con le stesse spiegazioni di
`CODICI DA RUNNARE.txt`.

---

## 3. Mappa file attuale → nuova posizione

### 3.1 Script della pipeline

| Attuale | Nuova posizione | Note |
|---|---|---|
| `0_filtering_W_activities.py` | `pipeline/0_log_preparation/0a_filter_W_activities.py` | |
| `discovery/petri_net_discovery_fitness1.py` | `pipeline/0_log_preparation/0b_discover_petri_net.py` | anticipato: 0c usa la sua rete; indipendente dalla discovery Split Miner (4.3) |
| `0_estimate_start_times_vinci.py` | `pipeline/0_log_preparation/0c_estimate_start_times.py` | gira in `prosimos_env` |
| `1_data_preprocessing.py` | `pipeline/1_preprocessing/1_preprocessing.py` | |
| `2_training_predictive_model.py` | `pipeline/2_predictive_models/2a_train_models.py` | il dizionario `params` va in `config.py` |
| `2_MAE_residual_visualisation.ipynb`, sezioni 1-2 | `pipeline/2_predictive_models/2b_evaluate_models.py` | conversione in .py (4.4) |
| `3_run_experiment.py` | `pipeline/3_recommendations/3a_recommend.py` | `_default_forbidden_map` va in `config.py` |
| `3_sumup_recommendations.py` | `pipeline/3_recommendations/3b_summarise_recommendations.py` | |
| `4_run_recommendation_simulation.py`, parte di discovery dei parametri | `pipeline/4_simulation/4a_discover_simulator.py` | nuovo file (4.5) |
| `4_run_recommendation_simulation.py`, resto | `pipeline/4_simulation/4b_simulate.py` | |
| `6_baseline_vs_real_validation.py`, parte baseline | `pipeline/4_simulation/4c_validate_baseline.py` | |
| `2_MAE_residual_visualisation.ipynb`, sezione 3 | `pipeline/4_simulation/4d_simulator_vs_ground_truth.py` | conversione in .py (4.4) |
| `5_result_computation.py` | `pipeline/5_evaluation/5a_build_evaluation_tables.py` | |
| `9_prediction_vs_simulation_agreement.py` | `pipeline/5_evaluation/5b_agreement.py` | |
| `9b_recommendations_vs_default_step.py` | `pipeline/5_evaluation/5c_default_vs_new.py` | non importa più 9 (4.2) |
| `3_plot_pareto.py` | `pipeline/6_figures/6a_plot_pareto_front.py` | |
| `8_plot_case_comparison.py` + `8c_find_full_data_cases.py` | `pipeline/6_figures/6b_plot_case_comparison.py` | 8c diventa `--list_candidates N` |

### 3.2 Libreria `src/`

| Attuale | Nuova posizione | Note |
|---|---|---|
Moduli esistenti:

| Attuale | Nuova posizione | Note |
|---|---|---|
| `utils/pre_processing_functions.py` | `src/preprocessing/pre_processing_functions.py` | |
| `utils/get_features.py` | `src/preprocessing/get_features.py` | il dizionario `CONFIG` va in `common/config.py`; restano le funzioni `load_case_study`, `get_case_study_features`, `get_features` |
| `utils/train_test_split.py` | `src/preprocessing/train_test_split.py` | |
| `utils/predictive_models_functions.py` | `src/predictive_models/predictive_models_functions.py` | |
| `utils/data_normalization.py` | `src/predictive_models/data_normalization.py` | serve solo al confronto con DIEM (2b) |
| `utils/recommendation_functions.py` | `src/recommender/recommendation_functions.py` | senza NSGA-II (4.8) |
| `utils/transition_system.py` | `src/recommender/transition_system.py` | |
| `utils/setup_cache.py` | `src/recommender/setup_cache.py` | |
| `utils/simulation_functions.py` | `src/simulation/simulation_functions.py` | |
| `utils/pareto_fronts_paths.py` | `src/common/paths.py` | assorbito (`clear_old_figures` compresa) |
| `utils/resources_functions.py` | **eliminato** | non importato da nessuno |
| `utils/__init__.py` | **eliminato** | `utils/` sparisce |
| `prosit/` | `src/prosit/` | invariato: usa solo import interni (`from prosit.utils...`) |
| `start_time_estimator/` | `src/start_time_estimator/` | invariato |

Moduli nuovi (codice oggi dentro gli script o duplicato):

| Da | Nuova posizione | Note |
|---|---|---|
| percorsi scritti a mano in 27 file | `src/common/paths.py` | 4.1 |
| `CONFIG` di `get_features.py`, forbidden map di 3, `params` di 2, `DEFAULT_CASE_STUDIES`, nomi delle colonne, `METHOD`, `DATASETS`/`DIEM_MAE` del notebook | `src/common/config.py` | 4.1 |
| `load_event_log`, `save_petri_net_image`, `_clean_graphviz_body`, `save_quality_row`, `_silent_tqdm_init` di `discovery/petri_net_discovery.py` | `src/log_preparation/discovery.py` | 4.3 |
| `load_split_time` di 4 (ricava t_split da `train_data.csv`) | `src/preprocessing/train_test_split.py` | accanto a `compute_split_time` |
| cella di setup del notebook (`dataset_file`, `align_and_coerce`, `coerce_categorical_features_for_model`, `load_test_context`, `load_model`, `predict_seconds`, `predict_positive_proba`, `predict_uncertainty`, `make_result`) | `src/predictive_models/model_evaluation.py` | 4.4 |
| discovery dei parametri del simulatore dentro 4 (e la copia in 1b, con `max_depth_tree`) | `src/simulation/simulator_discovery.py` | 4.5 |
| funzioni comuni di 6 (lettura delle simulazioni, tasso di esito, durate) | `src/simulation/validation.py` | 4.6 |
| funzioni di 9 usate da 9b | `src/evaluation/agreement.py` | 4.2 |
| spread score (in 8c e copiato in 8e) | `src/figures/case_selection.py` | oggi è duplicato |

Ogni pacchetto ha un `__init__.py` vuoto.

### 3.3 Esperimenti e controlli

| Attuale | Nuova posizione |
|---|---|
| `2b_compare_time_target.py` | `experiments/time_target_comparison/compare_time_target.py` |
| `3_confidence_filter_sweep.py` | `experiments/confidence_filter/sweep.py` |
| `Code/TEMP_files/test_no_confidence_filter/*.py` (`3_test_no_confidence_filter.py`, `analyse_filtered_points.py`, `analyse_front_sizes.py`) | `experiments/confidence_filter/no_filter_test/` |
| `1b_generate_simulated_training_set.py` | `experiments/fully_simulated_bpi12/generate_simulated_training_set.py` |
| `8e_plot_real_vs_sim_approach.py` | `experiments/fully_simulated_bpi12/plot_real_vs_sim_approach.py` |
| `6_baseline_vs_real_validation.py`, parte `sim_full` | `experiments/fully_simulated_bpi12/validate_simulated_log.py` |
| `2_MAE_residual_visualisation.ipynb`, sezione 4 | `experiments/fully_simulated_bpi12/compare_bpi12_vs_bpi12sim.py` |
| `discovery/petri_net_discovery.py` | `experiments/split_miner_discovery/discover_split_miner.py` |
| `7_inspect_baseline_traces.py` | `checks/inspect_simulated_traces.py` |
| `CODICI DA RUNNARE.txt` | `Code/README.md` |

### 3.4 Dati e output per case study

| Attuale (`case_studies/<cs>/…`) | Nuova posizione |
|---|---|
| `log_<cs>_no_start.xes` (BPI12, bpi17_*); `log_BAC.xes` | `data/raw/<cs>/` |
| `log_<cs>_no_start_W_filtered.xes` | `outputs/0_log_preparation/<cs>/` |
| `discovery_output/petri_net_fitness1_<cs>.pnml` / `.jpg` | `outputs/0_log_preparation/<cs>/` |
| `start_time_estimator/*` (senza `AO/`) | `outputs/0_log_preparation/<cs>/start_time_estimation/` |
| `log_<cs>.xes` (BPI12, bpi17_*); `log_bpi12.xes` diventa `log_BPI12.xes` | `outputs/0_log_preparation/<cs>/` |
| `discovery/petri_net_quality.csv`, righe `fitness1` | `outputs/0_log_preparation/petri_net_quality.csv` |
| `discovery/petri_net_quality.csv`, righe `bestfscore` | `outputs/experiments/split_miner_discovery/petri_net_quality.csv` |
| `preprocessed_data.csv`, `train_data.csv`, `test_data.csv`, `test_log.csv`, `test_log_with_last_act.csv` | `outputs/1_preprocessing/<cs>/` |
| `model/catboost_model_*.joblib`, `model/best_hyperparams_*.json`, `model/params.csv` | `outputs/2_predictive_models/<cs>/` |
| `model/time_target_test/` | `outputs/experiments/time_target_comparison/<cs>/` |
| `recommendations/*.csv` | `outputs/3_recommendations/<cs>/` |
| `cache/transition_ws5.joblib` | `outputs/3_recommendations/<cs>/cache/` |
| `discovery_output/simulator_params_<cs>_petri_net_fitness1_<cs>*.json` / `*_time_first.joblib` (anche `_depth3`) | `outputs/4_simulation/<cs>/simulator/` |
| `prosit_simulation_results/baseline/` | `outputs/4_simulation/<cs>/baseline/` |
| `prosit_simulation_results/<m>/<r>/` | `outputs/4_simulation/<cs>/<m>/<r>/` |
| `evaluation_tables/<m>/rank_*_of_*.csv`, `<m>_all_ranks.csv`, `<m>_runs.csv`, `<m>_agreement_points.csv` | `outputs/5_evaluation/<cs>/` |
| `discovery_output/*bestfscore*` (rete, jpg, parametri) | `outputs/experiments/split_miner_discovery/<cs>/` |
| `BPI12_sim/log_BPI12_sim.xes`, `BPI12_sim/simulated_event_log.csv` | `outputs/0_log_preparation/BPI12_sim/` |

BPI12_sim resta un case study a tutti gli effetti: le sue cartelle stanno in ogni step da 1 a 5. Solo lo script
che lo genera sta in `experiments/`.

### 3.5 Report e figure (oggi nella radice di `multi_obj/`)

| Attuale | Nuova posizione |
|---|---|
| `2_training_results.txt`, `2_training_results_labels.txt` | `outputs/2_predictive_models/` |
| `2b_time_target_comparison.txt` / `.csv` | `outputs/experiments/time_target_comparison/` |
| `3_recommendations_summary.csv` | `outputs/3_recommendations/recommendations_summary.csv` |
| `3_confidence_filter_sweep.txt` / `.csv`, `3_no_confidence_filter_test.txt` | `outputs/experiments/confidence_filter/` |
| `TEMP_files/test_no_confidence_filter/{logs,results,with_filter,with_filter_recommendations,work}` | `outputs/experiments/confidence_filter/no_filter_test/` |
| `4_simulation_summary_<cs>.txt` | `outputs/4_simulation/<cs>/simulation_summary.txt` |
| `6_baseline_vs_real_validation.csv` | `outputs/4_simulation/baseline_vs_real_validation.csv` |
| `9_prediction_vs_simulation_agreement.txt` / `.csv` | `outputs/5_evaluation/agreement.txt` / `.csv` |
| `9b_recommendations_vs_default_step.txt` / `.csv` | `outputs/5_evaluation/default_vs_new.txt` / `.csv` |
| `pareto_fronts/pareto_fronts_dataset_predicted/<cs>/` | `outputs/6_figures/pareto_front/<cs>/` |
| `pareto_fronts/pareto_fronts_predicted_vs_simulated/<cs>/` | `outputs/6_figures/predicted_vs_simulated/<cs>/` |
| `pareto_fronts/pareto_front_size_examples/` | `outputs/6_figures/front_size_examples/` (nessuno script lo genera: punto aperto 7) |
| `pareto_fronts/pareto_fronts_bpi12_vs_bpi12sim/` | `outputs/experiments/fully_simulated_bpi12/figures/` |

### 3.6 Archivio (fuori dal repo) o da eliminare

| Attuale | Destinazione |
|---|---|
| `case_studies/BPI12_not_reordered/` (940 MB) | archivio |
| `case_studies/BPI12_sim_backup_13_10/` (234 MB) | archivio |
| `case_studies/BPI12/other/` | archivio |
| `case_studies/<cs>/start_time_estimator/AO/` (BPI12, bpi17_*) | archivio: nessuno script li scrive più |
| `9_prediction_vs_simulation_agreement_before_resource_threshold.txt` | archivio |
| `Code/TEMP_files/` (2.3 GB, 166 file tracciati), tranne ciò che va in 3.3 e 3.5 | archivio |
| `Code/humanizer-main/` | fuori dal repo (è una skill di scrittura) |
| `__pycache__/` ovunque | eliminare |
| `discovery/` e `case_studies/` (ormai vuote) | eliminare |

"Archivio" = una cartella fuori da `Code/` (es. `tesi magistrale/archivio_code/`), non tracciata.

---

## 4. Interventi sul codice

### 4.1 `common/paths.py` e `common/config.py`

(Nel resto del piano `paths.py` e `config.py` indicano questi due file.)

Oggi 27 file costruiscono i percorsi a mano (`base_dir / "case_studies" / cs / ...`):

- script: `0_estimate_start_times_vinci`, `0_filtering_W_activities`, `1_data_preprocessing`, `1b_...`, `2_...`,
  `2b_...`, `3_confidence_filter_sweep`, `3_run_experiment`, `3_sumup_recommendations`, `4_...` (12 punti),
  `5_...`, `6_...`, `7_...`, `8_...`, `8c_...`, `8e_...`, `9_...`, `9b_...`;
- discovery: `discovery/petri_net_discovery.py` (11 punti), `discovery/petri_net_discovery_fitness1.py`;
- utils: `data_normalization`, `get_features`, `pre_processing_functions`, `predictive_models_functions`,
  `setup_cache`, `simulation_functions`, `train_test_split`.

`paths.py` espone una funzione per ogni tipo di file. Gli script non scrivono mai una stringa di percorso.
```python
ROOT = Path(os.environ.get("THESIS_ROOT", <radice del repo>))
OUTPUTS = Path(os.environ.get("THESIS_OUTPUTS", ROOT / "outputs"))   # per gli smoke test in una cartella temporanea

def raw_log(cs)                     # data/raw/<cs>/log_<cs>_no_start.xes, oppure log_BAC.xes
def w_filtered_log(cs)
def final_log(cs)                   # log con gli start stimati; per BAC = raw_log("BAC")
def discovery_log(cs)               # log usato da 0b: w_filtered_log se esiste, altrimenti final_log
def petri_net(cs, kind="fitness1")  # kind="bestfscore" -> outputs/experiments/split_miner_discovery/<cs>/
def preprocessing_dir(cs); def model_dir(cs); def recommendations_dir(cs); def transition_cache(cs, ws)
def simulator_params(cs, net, depth=0); def simulation_dir(cs, rank=None)  # None -> baseline; metodo fisso config.METHOD (4.8)
def evaluation_dir(cs); def figures_dir(kind, cs=None); def experiment_dir(name)
def clear_old_figures(folder, pattern)   # da pareto_fronts_paths.py
```
Le funzioni vanno usate anche nelle docstring e nei messaggi stampati, in modo che i riferimenti restino giusti.

`config.py` raccoglie la configurazione oggi dispersa:
- l'elenco dei case study di default (oggi ripetuto in più script: `DEFAULT_CASE_STUDIES`);
- le colonne del log (`case:concept:name`, ...);
- la forbidden map dello step 3;
- il `CONFIG` delle feature di `get_features.py`;
- il dizionario `params` dello step 2 (search space, trial Optuna, `time_target_transform`).

Durante la migrazione si eliminano le voci morte: `BPI12_not_reordered` e `BPI12_not_reordered_sim`.

### 4.2 Eliminare gli import tra script (`importlib`)

| Oggi | Dopo |
|---|---|
| `2b_compare_time_target.py` importa `2_training_predictive_model` (per `params`) | entrambi leggono `config.py` |
| `6_baseline_vs_real_validation.py` importa `load_split_time` da 4 | `src/preprocessing/train_test_split.py` |
| `9b_...` carica `9_prediction_vs_simulation_agreement.py` con `spec_from_file_location` | le funzioni di 9 usate da 9b vanno in `src/evaluation/agreement.py`, e 5b e 5c le importano da lì |
| `petri_net_discovery_fitness1.py` carica `petri_net_discovery.py` con `spec_from_file_location` | 4.3 |

Alla fine `grep -rn "importlib\|spec_from_file_location" pipeline experiments checks` non deve trovare nulla.

### 4.3 Discovery: fitness1 e Split Miner indipendenti

Oggi `petri_net_discovery_fitness1.py` non funziona senza `petri_net_discovery.py`, da cui prende `load_event_log`,
`save_petri_net_image` (con `_clean_graphviz_body`), `save_quality_row`, `QUALITY_CSV_PATH` e
`resolve_base_dir`.

Dopo:
- **`src/log_preparation/discovery.py`** contiene le funzioni comuni: `load_event_log`, `save_petri_net_image`,
  `_clean_graphviz_body`, `save_quality_row`, e il monkey-patch silenzioso di tqdm (`_silent_tqdm_init`).
- **`pipeline/0_log_preparation/0b_discover_petri_net.py`** importa solo da `src/` (`log_preparation.discovery`,
  `common.paths`, `common.config`, `preprocessing.pre_processing_functions` per `remove_short_cases`). Il CSV di
  qualità diventa `outputs/0_log_preparation/petri_net_quality.csv`.
- **`experiments/split_miner_discovery/discover_split_miner.py`** tiene solo ciò che è specifico di Split Miner
  (`discover_petri_net`, `evaluate_petri_net`, `optimize_hyperparameters`, `process_log_file`, `main`), importa il
  resto da `src/log_preparation/discovery.py` e scrive in `outputs/experiments/split_miner_discovery/`.
- Si eliminano `resolve_base_dir` e `FALLBACK_BASE_DIR`, che punta ancora a
  `C:/Users/Utente/Desktop/tesi magistrale/Code/2-gelmini-multi`: la radice la dà `paths.py`.
- `4b_simulate.py --petri_net bestfscore` resta, e legge la rete tramite `paths.petri_net(cs, "bestfscore")`.

Nessuno dei due script importa l'altro. Ognuno funziona da solo, purché `src/` sia nel path (4.9).

Verifica: in una copia del repo senza `experiments/split_miner_discovery/`, lo script 0b deve girare e riprodurre
`petri_net_fitness1_<cs>.pnml` identico (stesso hash) e le stesse righe di qualità.

### 4.4 Notebook → tre script `.py`

Il notebook `2_MAE_residual_visualisation.ipynb` (23 celle) oggi **non salva nessuna figura**, e i PDF della tesi
in `zzz_latex/thesis/evaluation/` (`residuals_remaining_time.pdf`, `duration_log_vs_sim.pdf`,
`duration_bpi12_vs_sim.pdf`) non hanno uno script che li produca. Con la conversione ogni grafico diventa un file.

| Celle | Script | Contenuto | Output |
|---|---|---|---|
| 0-2 (testo + setup) | `src/predictive_models/model_evaluation.py` (funzioni comuni); `DATASETS` e `DIEM_MAE` in `config.py` | caricamento test set e modelli, predizioni, `make_result` | — |
| 3-10 (sez. 1: MAE, residui, incertezza, calibrazione) | `pipeline/2_predictive_models/2b_evaluate_models.py` | `mae_table`, `uncertainty_table`, `plot_residual_distributions`, `plot_calibration_reliability` | `outputs/2_predictive_models/model_evaluation.txt`/`.csv`, `figures/residuals_remaining_time.pdf`, `figures/calibration_reliability.pdf` |
| 11-15 (sez. 2: confronto DIEM) | stesso script, seconda sezione | `plot_mae_comparison`; usa `predictive_models/data_normalization.py` (unico utilizzatore) | `figures/mae_vs_diem.pdf`, `figures/residuals_combined_utility.pdf`, tabella nel txt |
| 16-19 (sez. 3: simulatore vs ground truth) | `pipeline/4_simulation/4d_simulator_vs_ground_truth.py` | `load_simulation_residuals_days`, `simulation_residuals_table`, `plot_simulation_residuals_days`, `load_case_durations_log_vs_baseline`, `case_durations_table`, `plot_case_durations_log_vs_baseline`, `_clip_range`, `_shared_bottom_legend` | `outputs/4_simulation/simulator_vs_ground_truth.txt`, `figures/simulation_residuals.pdf`, `figures/duration_log_vs_sim.pdf` |
| 20-22 (sez. 4: BPI12 vs BPI12_sim) | `experiments/fully_simulated_bpi12/compare_bpi12_vs_bpi12sim.py` | `read_bpi12_csv`, `case_level`, `ece` | `outputs/experiments/fully_simulated_bpi12/bpi12_vs_bpi12sim.txt`, `figures/duration_bpi12_vs_sim.pdf` |

Criteri di conversione:
- Il testo markdown delle celle diventa la docstring dello script e i commenti delle sezioni.
- Le tabelle che il notebook mostra con `display(...)` vengono scritte nel `.txt` (formattate) e nel `.csv`.
- I grafici si salvano in PDF (per la tesi) con `plt.close()`, senza `plt.show()`.
- Si aggiungono le opzioni `--case_studies` e `--no_figures`.
- Il formato e l'impaginazione delle figure restano identici a quelli del notebook.

Verifica: i numeri scritti nei `.txt` devono coincidere con gli output salvati nel notebook (celle 4, 5, 8, 9, 12,
13, 17, 19, 21, 22). Va confrontato prima di cancellare il notebook. Alla fine il notebook va in archivio.

### 4.5 Step 4 diviso in 4a (costruisci il simulatore) e 4b (simula)

- La logica di discovery dei parametri (oggi nella funzione che carica la rete e costruisce `SimulatorEngine`, con la
  cache JSON + `_time_first.joblib`) va in `src/simulation/simulator_discovery.py`, con parametri `case_study`,
  `petri_net` e `max_depth_tree`.
- `4a_discover_simulator.py` la chiama e scrive la cache in `outputs/4_simulation/<cs>/simulator/`. Accetta
  `--petri_net` e `--max_depth_tree`.
- `4b_simulate.py` **legge solo la cache**. Se manca, si ferma con il messaggio "esegui prima 4a". L'opzione
  `--force_rediscover` passa a 4a.
- `generate_simulated_training_set.py` (ex 1b), che oggi ha una sua copia della discovery con `max_depth_tree`,
  usa la stessa funzione.
- Si elimina la doppia implementazione di `_find_xes_log` (in 1b e in 4): il log lo dà `paths.final_log(cs)`.

### 4.6 Step 6 diviso

- `4c_validate_baseline.py`: baseline contro le tracce reali degli stessi casi di test, più le colonne `real_*` del
  log intero.
- `experiments/fully_simulated_bpi12/validate_simulated_log.py`: il blocco `sim_full_*` (cerca `<cs>_sim`).
- Le funzioni comuni (lettura delle simulazioni, tasso di esito, durate) vanno in `src/simulation/validation.py`.

### 4.7 Altre modifiche negli script spostati

- `8c` dentro `6b`: l'opzione `--list_candidates N` (con `--min_ranks` e `--top_n` di 8c) stampa i casi
  candidati invece di disegnare. Lo spread score sta in `src/figures/case_selection.py`, usato anche da
  `plot_real_vs_sim_approach.py`.
- `7` in `checks/`: si tengono sia l'ispezione per caso sia `--validate`. Valutare se lanciare `--validate`
  automaticamente alla fine di 4b (punto aperto 7).
- Codice morto da togliere (NSGA-II è trattato a parte, in 4.8):
  - `sys.path.append("./src")` in `3_run_experiment.py`;
  - le voci `BPI12_not_reordered*`.
- `log_bpi12.xes` diventa `log_BPI12.xes`, e i fallback sulle maiuscole/minuscole si eliminano.

### 4.8 Rimozione dell'algoritmo genetico (NSGA-II): resta solo la ricerca esaustiva

NSGA-II è "parked" da tempo e non produce nessun risultato della tesi. Va eliminato tutto ciò che lo riguarda:
codice, opzioni, documentazione e dipendenza.

| File attuale | Cosa togliere |
|---|---|
| `utils/recommendation_functions.py` → `recommender/recommendation_functions.py` | gli import di `pymoo` (righe 8-15); la sezione "NSGA-II (pymoo)": `_ActivityResourceProblem` e `nsga2_pareto_search`; in `_front_objective_matrix` il ramo delle 5-tuple con l'incertezza come terzo obiettivo (resta solo quello a 7 elementi, outcome max e tempo min); in `select_top_k_pareto_actions` i riferimenti alle 5-tuple; in `compute_recommendations_top_k` il ramo `if method == "nsga2"`, i parametri `pop_size`, `n_generations`, `crossover_rate`, `mutation_rate` e le parti della docstring su NSGA-II. `_minmax_columns` resta: la usa la selezione p-dispersion. |
| `3_run_experiment.py` → `3a_recommend.py` | i parametri `pop_size`, `n_generations`, `crossover_rate`, `mutation_rate`; il controllo `method in {"exhaustive", "nsga2"}`; il caso `method=None` che esegue tutti i metodi; la stampa di pop_size/n_generations; la docstring su NSGA-II |
| `3_plot_pareto.py` → `6a_plot_pareto_front.py` | l'import di `nsga2_pareto_search` e di `Axes3D`; la sezione "method=nsga2 plotting": `_draw_2d`, `_draw_3d`, `_run_and_plot_nsga2`; il ramo che la chiama in `main`; il paragrafo della docstring su nsga2 |
| `4_run_recommendation_simulation.py` → `4b_simulate.py` | "nsga2" nella docstring, nella descrizione di argparse ("Baseline, Exhaustive, NSGA2") e nei commenti; il ciclo commentato `#for method in ["exhaustive", "nsga2"]` |
| `5_result_computation.py` → `5a_...` | `METHODS = ["exhaustive", "nsga2"]` e i riferimenti nella docstring e nell'help |
| `8_plot_case_comparison.py` → `6b_...` | `METHODS = [...]`, l'help e la docstring |
| `8e_plot_real_vs_sim_approach.py` → `plot_real_vs_sim_approach.py` | `METHODS = [...]` |
| `prosit/simulator.py` | solo i due commenti che citano nsga2 (righe ~715 e ~967) |
| env `fbk_thesis_env` | `pymoo` si può disinstallare quando nessun import lo cita più |

**Il concetto di "metodo"**: con un solo metodo, l'opzione `--method` e le liste `METHODS` non servono più.
- Si eliminano `--method` da tutti gli script e i cicli sui metodi.
- Si lascia in `config.py` una costante `METHOD = "exhaustive"`, usata da `paths.py` nei nomi dei file. Così
  `recommendations_<cs>_exhaustive_top<r>of<k>.csv`, `prosit_simulation_results/exhaustive/<r>/` ed
  `exhaustive_all_ranks.csv` restano uguali, e la verifica contro lo snapshot è diretta.
- Togliere anche `exhaustive` dai nomi e dalle cartelle (es. `outputs/4_simulation/<cs>/<r>/`) è un passo
  successivo e facoltativo: è solo un rename in `paths.py` più una riga in `tools/migrate_layout.py`.
- Nei comandi del README (sezione 2) `--method exhaustive` sparisce.

Verifica: `grep -rniE "nsga|pymoo|pop_size|n_generations|crossover|mutation" src pipeline experiments checks` non
trova nulla, e le raccomandazioni rigenerate (smoke test di 3a) sono identiche a quelle attuali sugli stessi casi.

### 4.9 Rendere `src/` importabile (file `.pth`)

Niente pacchetto da installare e niente `pyproject.toml`. In ciascuno dei due env si aggiunge un file di testo
`tesi_src.pth`, che contiene una sola riga con il percorso assoluto di `src/`:
```
C:\Users\Utente\Desktop\tesi magistrale\Code\src
```
Il file va nella cartella `site-packages` dell'env, che si trova con
`<python dell'env> -c "import site; print(site.getsitepackages())"`:
- `fbk_thesis_env`: tutto tranne 0c;
- `prosimos_env`: per 0c (`start_time_estimator`, `common`).

Il flag `-s` con cui si lancia 0c resta: disattiva solo i site-packages dell'utente, non quelli dell'env, quindi il
`.pth` viene letto lo stesso.

Così ogni script, da qualunque sottocartella di `pipeline/`, `experiments/` o `checks/`, importa i pacchetti di
`src/` (`from common.paths import ...`, `from recommender.recommendation_functions import ...`). Se il repo cambia
posizione, basta aggiornare la riga nei due `.pth`.

Per VS Code (Pylance) aggiungere a `.vscode/settings.json` `"python.analysis.extraPaths": ["src"]`: senza, gli
import da `src/` vengono sottolineati come non risolti, anche se a runtime funzionano.

Verifica: dalla radice `Code/` e da `pipeline/1_preprocessing/`,
`<python dell'env> -c "import common.paths, preprocessing.get_features, prosit.simulator"` non dà errori, in
entrambi gli env.

### 4.10 Riscrittura degli import (`utils.` → pacchetti per step)

Oggi ci sono 57 righe `from utils.<modulo> import ...` in 21 file `.py`, più 5 nel notebook, che però viene
convertito (4.4) e quindi scritto già con gli import nuovi. La sostituzione è meccanica, un modulo alla volta:

| Import attuale | Import nuovo | Righe |
|---|---|---|
| `from utils.pre_processing_functions` | `from preprocessing.pre_processing_functions` | 13 |
| `from utils.get_features` | `from preprocessing.get_features` | 11 |
| `from utils.train_test_split` | `from preprocessing.train_test_split` | 2 |
| `from utils.predictive_models_functions` | `from predictive_models.predictive_models_functions` | 7 |
| `from utils.recommendation_functions` | `from recommender.recommendation_functions` | 4 |
| `from utils.transition_system` | `from recommender.transition_system` | 6 |
| `from utils.setup_cache` | `from recommender.setup_cache` | 3 |
| `from utils.simulation_functions` | `from simulation.simulation_functions` | 8 |
| `from utils.pareto_fronts_paths` | `from common.paths` | 3 |

Come:
- uno script Python una tantum (in `tools/`) con questa tabella, che sostituisce solo le righe di import
  (regex ancorata a `^\s*from utils\.<modulo>\b`) e preserva i CRLF;
- prima con `--dry_run`, che stampa file per file le righe che cambierebbe;
- `prosit/` e `start_time_estimator/` non si toccano.

Verifica:
- `grep -rnE "(from|import) utils\b" src pipeline experiments checks tools` non trova nulla;
- `python -m compileall -q src pipeline experiments checks` passa;
- un import di prova di ogni modulo di `src/` in entrambi gli env;
- il livello rapido della sezione 6.

### 4.11 Git

- `.gitignore`: aggiungere `data/`, `outputs/`, `**/__pycache__/`.
- Smettere di tracciare i dati senza riscrivere la storia: `git rm -r --cached` dei file in `outputs/` e
  `data/`. Oggi sono circa 485 file `.xes`, `sim_*.csv` e `.joblib`; `.git` pesa 1.4 GB e resterà tale.
- Prima di smettere di tracciarli, fare una copia di backup di `outputs/` e `data/` fuori dal repo: dopo non
  saranno più versionati.
- Usare `git mv` per gli script, così la storia di ogni file si segue con `git log --follow`.
- I file del repo sono CRLF: modificare con Edit o Python, non con `sed -i` di Git Bash, che li converte in LF.

---

## 5. Fasi della migrazione

Ogni fase finisce con un commit. Nessuna fase richiede di rilanciare gli step lunghi (2, 3, 4).

**Fase 0. Preparazione**
1. Su `main`: committare le ultime modifiche della tesi e mettere un tag sullo stato consegnato
   (`git tag consegna-tesi`), così si può sempre tornare al codice che ha prodotto i numeri della tesi.
2. Creare il branch `riorganizzazione` da `main` e lavorare lì. Il merge in `main` si fa solo quando la verifica
   della sezione 6 è passata.
3. Copiare fuori dal repo (es. `tesi magistrale/snapshot_pre_migrazione/`) gli output di riferimento per la
   verifica:
   - `evaluation_tables/` di ogni case study;
   - `9_*.txt`/`.csv`, `9b_*`, `6_*.csv`, `3_recommendations_summary.csv`, `4_simulation_summary_*.txt`;
   - `discovery/petri_net_quality.csv`;
   - le reti `petri_net_fitness1_*.pnml`;
   - gli output del notebook (le celle salvate).
4. Fare una copia di backup completa di `case_studies/`.

**Fase 1. Pulizia (nessuno spostamento di codice)**
1. Spostare in archivio il materiale di 3.6.
2. Eliminare `utils/resources_functions.py` e i `__pycache__`.
3. Verifica: `grep` di `resources_functions`, `BPI12_not_reordered` e `backup` negli script → nessun riferimento
   attivo.

**Fase 2. Libreria e percorsi, con il layout vecchio**
1. Creare `src/` con i pacchetti di 3.2: `git mv` dei moduli di `utils/` nei pacchetti per step, e di `prosit/` e
   `start_time_estimator/`. Aggiungere i `__init__.py` e il file `.pth` nei due env (4.9).
2. Riscrivere gli import (4.10) e verificare con `compileall` e il livello rapido della sezione 6, prima di
   toccare qualsiasi altra cosa.
3. Scrivere `common/paths.py` **che punta ancora alla struttura attuale** (`case_studies/<cs>/...`) e
   `common/config.py`.
4. Far passare da `paths.py` tutti i 27 file di 4.1.
5. Verifica (sezione 6, livello rapido): output identici allo snapshot. Il refactoring è verificato prima di
   spostare i dati.

**Fase 3. Funzioni condivise ed eliminazione degli import tra script**
1. Interventi 4.2, 4.3 e 4.5 (discovery e simulatore in `src/`), spread score, `load_split_time`.
2. Verifica: nessun `importlib` tra script; 0b riproduce le reti fitness1 identiche; livello rapido della
   sezione 6.

**Fase 4. Spostamento e divisione degli script**
1. `git mv` secondo 3.1 e 3.3; divisione di 4 (4.5) e di 6 (4.6); 8c dentro 6b (4.7).
2. Rimozione di NSGA-II, dell'opzione `--method` (4.8) e del codice morto (4.7).
3. Conversione del notebook (4.4), con verifica dei numeri contro le celle salvate.

**Fase 5. Spostamento dei dati e degli output**
1. Scrivere uno script una tantum `tools/migrate_layout.py` che contiene la mappa di 3.4 e 3.5, con `--dry_run`
   che stampa ogni spostamento e segnala i file non mappati. Lanciare prima il dry run, poi quello vero. Niente
   spostamenti a mano.
2. Cambiare `paths.py` sul nuovo layout (una sola modifica).
3. Dividere `petri_net_quality.csv` tra fitness1 e bestfscore.
4. Aggiornare `.gitignore` e smettere di tracciare `data/` e `outputs/` (4.11).

**Fase 6. Documentazione e tesi**
1. `README.md` dalla sezione 2 e da `CODICI DA RUNNARE.txt`, che poi va eliminato.
2. Aggiornare i 24 percorsi `multi_obj/pareto_fronts/...` in `zzz_latex/presentation/presentation.tex` verso
   `outputs/6_figures/...`, e rinominare `zzz_latex/` in `thesis/`. Ricompilare tesi e presentazione e
   controllare che non manchi nessuna figura.
3. Aggiornare le docstring che citano i vecchi nomi (`3_run_experiment.py`, `5_result_computation.py`, ...):
   `grep -rnE "[0-9]b?_[a-z_]+\.py" src pipeline experiments checks`.

---

## 6. Verifica finale

**Livello rapido** (minuti, sugli output già su disco, da ripetere dopo le fasi 2, 3, 4 e 5):

| Comando | Confronto con lo snapshot |
|---|---|
| `3b_summarise_recommendations.py` | `recommendations_summary.csv` identico |
| `5a_build_evaluation_tables.py` (4 case study + BPI12_sim) | tabelle di valutazione identiche, a meno dell'ordine delle righe |
| `5b_agreement.py --x 5 --y 10` | `.txt` e `.csv` identici |
| `5c_default_vs_new.py` | identici |
| `4c_validate_baseline.py` | `.csv` identico |
| `4b_simulate.py --summary_only` per ogni case study | `simulation_summary.txt` identici |
| `0b_discover_petri_net.py` | `.pnml` identici, stesse righe di qualità |
| `2b_evaluate_models.py`, `4d_...`, `compare_bpi12_vs_bpi12sim.py` | numeri uguali agli output del notebook |
| `6a`, `6b`, `plot_real_vs_sim_approach.py` | le figure si generano; confronto a occhio con quelle attuali |

Per i CSV conviene uno script di confronto: `pandas.testing.assert_frame_equal` dopo l'ordinamento per chiave, con
una tolleranza minima sui float.

**Smoke test** (gli step lunghi, su pochi casi, con `THESIS_OUTPUTS` puntato a una cartella temporanea):
1. `1_preprocessing` su un case study;
2. `3a_recommend` su pochi casi;
3. `4a` dalla cache già esistente (copiata) e `4b` con pochi `case_ids` e `--n_sim 2`;
4. `5a`.

Lo scopo è controllare che tutto giri e che i percorsi siano giusti, non i numeri.

**Controlli strutturali**
- Nessun `importlib`/`spec_from_file_location` in `pipeline/`, `experiments/`, `checks/`.
- Nessuna stringa `"case_studies"` o percorso scritto a mano fuori da `paths.py`.
- Nessun `.ipynb` nel repo.
- Nessun riferimento a NSGA-II o `pymoo`, nessuna opzione `--method` (4.8).
- `src/` contiene solo pacchetti (nessun `.py` sciolto), nessuna cartella `utils/`, nessun `from utils.` (4.10).
- `0b_discover_petri_net.py` funziona senza `experiments/split_miner_discovery/`.
- `git status` pulito; `data/` e `outputs/` ignorati.

---

## 7. Punti aperti

1. **`pareto_front_size_examples/`** (5 figure usate nella tesi) non ha uno script che lo generi. Ricostruirlo
   (forse è nato da `TEMP_files/test_no_confidence_filter/analyse_front_sizes.py`, da verificare) oppure
   dichiararlo statico.
2. **`zzz_latex/thesis/evaluation/pareto_examples.pdf`**: anche per questa figura non si trova lo script che la
   produce.
3. **4c e 4d si sovrappongono** (entrambi confrontano il simulatore con la realtà): valutare se unirli in un solo
   `4c_validate_simulator.py`.
4. **`3b_summarise_recommendations.py`**: valutare se fonderlo in `3a` come riepilogo finale.
5. **`checks/inspect_simulated_traces.py --validate`**: valutare se lanciarlo automaticamente alla fine di `4b`.
6. **Figure di Pareto**: messe tutte in `6_figures`. L'alternativa è tenere `6a` nello step 3 e `6b` nello step 5.
7. **`recommender/recommendation_functions.py`** contiene sia le funzioni di predizione
   (`predict_time_and_uncertainty`, `predict_outcome_proba`, `predict_time_interval`, `predict_time_members`, ...)
   sia la ricerca di Pareto. Valutare se spostare le prime in `predictive_models/`: le usano anche 5a e la
   valutazione dei modelli.
8. **`simulation/simulation_functions.py`** contiene sia funzioni del simulatore (`build_recommender_df`,
   `check_recommendation_following`) sia funzioni della valutazione (`compute_res_and_status`, `status_encoding`,
   `getting_remaining_time`, usate da 5a, 5b, 6b). Valutare se spostare le seconde in `evaluation/`.
9. **Memorie di Claude Code** che citano i vecchi nomi degli script (es. step 9b, `--min_next_share` di step 3):
   aggiornarle dopo la migrazione.
