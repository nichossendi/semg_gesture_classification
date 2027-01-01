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
