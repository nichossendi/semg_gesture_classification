# Reproducing this project

This assumes the official Ninapro DB1 `.mat` files (or the Kaggle CSV
fallback, noted in `DATASET_MANIFEST.md`) are already placed under `data/raw/`.
Each step below writes files the next step reads, so run them in order from
the repo root.

## 1. Check the raw data is in place

```
python -m src.data.download_ninapro --check
```

## 2. Windowing

```
python scripts/run_windowing.py
```

Produces `data/processed/full/windows_emg.npy` and `windows_metadata.parquet`
(1,890,773 windows across 27 subjects, Exercises B and C; Exercise A is
excluded, see `README.md` for why).

## 3. Feature extraction + subject split

```
python scripts/build_features.py
```

Builds the 50-column feature matrices, joins to the subject split (seed
`20260907`, `group_sizes=(18,3,3,3)`), and saves
`data/processed/features/{train,validation,test,holdout}.npz`,
`label_encoding.json`, and `feature_columns.json`.

## 4. CNN-specific splits

```
python scripts/prepare_cnn_splits.py
```

Joins the windowed data to the same subject split without duplicating the
EMG array per split; saves
`data/processed/cnn/{train,validation,test,holdout}_indices.npz`,
`normalization_stats.json`, and `cnn_split_manifest.json`.

## 5. Train the classical baselines

```
python scripts/train_lda_baseline.py
python scripts/train_qda_diagnostic.py      # diagnostic only, does not save a model
python scripts/train_linearsvc_baseline.py
```

Saves `models/lda_baseline.joblib` and the corresponding `reports/*_results.json`
files. `train_lda_baseline.py` evaluates both empirical and uniform priors
and records which one it saved (`saved_model_priors` in the results JSON),
see `MODELING.md` for why empirical priors were kept.

## 6. Train the CNN

```
python scripts/train_cnn.py --cnn-dir data/processed/cnn --windows-dir data/processed/full \
  --out reports --epochs 20 --patience 8 --class-weighting none --lr 3e-4 --run-name cnn_lr3e4
```

`MODELING.md` documents the other swept configurations (lr 1e-4, weight
decay 1e-3, `pool_positions=5`), only lr = 3e-4 was carried forward to
holdout evaluation, saved as `models/cnn_lr3e4.pt`. The `--run-name` sets the
output filenames, so keep it as `cnn_lr3e4` for the later steps to find it.

## 7. Final holdout evaluation

```
python scripts/evaluate_holdout.py
```

Scores both recommended models (LDA empirical priors, CNN lr = 3e-4) against
the holdout split only, the one split untouched by every modeling decision
above. No feature, architecture, hyperparameter or model-selection choice was
made using holdout results. The script itself was executed more than once
during development (after bug fixes, and once more to save the confusion
matrices), always on the same two already-chosen models.

Writes `reports/holdout_{lda,cnn}_results.json`,
`reports/holdout_{lda,cnn}_confusion_matrix.npy`,
`reports/holdout_target_names.json`, confusion matrix figures under
`reports/figures/`, and an unfinished template at
`reports/HOLDOUT_RESULTS.generated.md`.

The committed `reports/HOLDOUT_RESULTS.md` is hand-completed (band check,
per-subject notes, interpretation) and is not written by the script. Use the
generated template only as a starting point for a fresh run's write-up.

## 8. Error analysis

```
python scripts/error_analysis.py
```

Reads the outputs of step 7, no model is re-run here. Writes
`reports/error_analysis_class_gap_table.json`; the write-up is
`reports/ERROR_ANALYSIS.md`.

## 9. Per-subject holdout breakdown

```
python scripts/per_subject_holdout.py
```

Reads the `per_subject` fields from the two holdout results JSON files from
step 7 and writes `reports/per_subject_holdout.{json,md}` and
`reports/figures/holdout_per_subject.png`. No model is loaded or re-run.

## 10. CPU inference-latency benchmark

```
python scripts/benchmark_latency.py
```

Times single-window CPU inference for the LDA and CNN models (needs
`models/lda_baseline.joblib`, `models/cnn_lr3e4.pt`, the holdout feature and
CNN index files, `feature_columns.json` and `windows_emg.npy`). Writes
`reports/latency_benchmark.json`; the write-up is `reports/LATENCY_BENCHMARK.md`.
Timings vary from run to run at this scale (tens of microseconds), so expect
numbers close to, not identical to, the ones reported.

## v2: calibrated 8-gesture pipeline

Needs steps 1 to 3 above (windowing and features) to have been run. v2 uses scikit-learn only; no PyTorch. Settings are in the `v2:` section of `config.yaml`. Run from the repo root, in this order.

```
python scripts/add_repetition_metadata.py     # window -> repetition lookup (data/processed/full/windows_repetition.parquet)
python scripts/select_vocabulary.py           # writes reports/v2_vocabulary_path.json
python scripts/run_v2_ladder.py               # development ladder, 24 subjects, 6 folds
python scripts/evaluate_v2_test.py            # final test subjects 11, 14, 19: run ONCE
python scripts/make_v2_results.py             # reports/V2_RESULTS.md and reports/figures/v2_k_curve.png
```

Notes:

- `select_vocabulary.py` reproduces the 8-gesture vocabulary already stored in `config.yaml` (`v2.vocabulary`). Check that the path file agrees before trusting a re-run.
- `run_v2_ladder.py` caches each fold in `reports/v2_ladder_folds/`. Run `--fold N` for one fold at a time (each fold took under 3 minutes on a 4-core VM), then `--collect` to assemble `reports/v2_ladder_results.json`.
- `evaluate_v2_test.py` is the only script that reads the test subjects. It refuses to run a second time without `--force` and records `run_number` in `reports/v2_test_results.json`. Do not tune anything after looking at its output.
- Tests for the v2 modules: `pytest tests/test_repetitions.py tests/test_smoothing.py tests/test_calibration.py tests/test_vocabulary.py tests/test_metrics_v2.py tests/test_hierarchical.py tests/test_v2_data.py`.
- Expect results close to, not necessarily bit-identical to, `reports/V2_RESULTS.md`, since gradient boosting and thread scheduling can differ between machines.

### v2 CNN rung (needs PyTorch)

Run on the machine where PyTorch is installed (the v1 CNN used it). Details and the decision rule: `V2_PROTOCOL.md`, "CNN rung".

```
pytest tests/test_cnn_v2.py tests/test_cnn_v2_torch.py                                # includes the torch tests, skipped without PyTorch
python scripts/run_v2_cnn_ladder.py --smoke                   # one fold, one person, k = 3, 1 epoch; writes nothing
python scripts/run_v2_cnn_ladder.py --scope all  --finetune-lr 1e-4
python scripts/run_v2_cnn_ladder.py --scope all  --finetune-lr 1e-3
python scripts/run_v2_cnn_ladder.py --scope head --finetune-lr 1e-4
python scripts/run_v2_cnn_ladder.py --scope head --finetune-lr 1e-3
python scripts/run_v2_cnn_ladder.py --scope all --finetune-lr 1e-4 --collect   # repeat per setting if folds were run one at a time
python scripts/evaluate_v2_cnn_test.py --tag <best tag>       # only if the development rule is met; see below
```

- Each setting caches one JSON per fold in `reports/v2_cnn_folds/<tag>/` and writes `reports/v2_cnn_ladder_<tag>.json` when all 6 folds are done (tags look like `all_lr0.0001`). Use `--fold N` to run a single fold, `--device cpu|mps|cuda` to pick the device.
- The collect step prints the boosting rung next to each CNN rung for comparison.
- `evaluate_v2_cnn_test.py` exits with an explanation unless the chosen tag is the best of the four on development macro-F1 at k = 5 and beats boosting's development value by the margin in `config.yaml` (`v2.cnn.test_rule`). A failing check is a result, not an error to work around; `--override` exists, is recorded in the output, and should not be used to rescue a negative result.
- **macOS note:** PyTorch must be imported before scikit-learn or CNN training segfaults (the scripts and tests already do this). If you write your own script, import torch first, or run with `OMP_NUM_THREADS=1`.

## Tests

```
pytest
```

Runs the full suite (data loading, split validation, windowing, feature
extraction, label encoding, CNN dataset/model, and evaluation helper tests)
against synthetic data. No raw EMG data required to run the tests.

## Environment

See `requirements.txt` (unpinned package list) or export your own
`environment.yml` via `conda env export --from-history` for exact,
reproducible version pins. Note that PyTorch's version matters here:
checkpoints are saved in a way that is compatible with PyTorch 2.6+'s
`weights_only = True` default for `torch.load` (normalization stats are
stored as tensors, not raw numpy arrays). An older PyTorch should still
load them, but that has not been verified in this project.
