# Subject-Independent Myoelectric Gesture Classification

## Overview

This research project investigates **subject-independent gesture classification for a myoelectric transradial prosthetic hand**. The aim is to classify functional hand and wrist gestures from multi-channel forearm surface electromyography (sEMG) for a person whose signals were not used to train the model.

The deployment scenario is intentionally demanding: a gesture classifier should generalize to a new prospective prosthesis user without relying on that person's repetitions appearing in both training and evaluation data. This avoids the overly optimistic results that can arise when a participant's individual EMG characteristics leak across dataset splits.

> v1 targeted a person who never calibrates. v2 (next section) adds a short per-user calibration, because without it the 80% target was not reachable on this data.

> This is a research project. It is **not** a clinical device, a validated prosthetic control system or evidence of safe real world deployment.

## v2 (current): calibrated, 8 gestures

v1 (below) asked a 41-class model to recognise gestures in people it had never seen and reached 0.107 macro-F1. v2 acts on the six things v1 said it would do differently, keeping the same code, features and data, and was evaluated once on three subjects held back for that purpose.

| Test subjects 11, 14, 19 (mean) | No calibration | 3 reps | **5 reps (primary)** | 7 reps |
|---|---|---|---|---|
| Gesture identification accuracy | 0.527 | 0.869 | **0.896** | 0.905 |
| Balanced accuracy, rest included | 0.414 | 0.758 | **0.806** | 0.826 |
| End-to-end macro-F1, rest included | 0.381 | 0.734 | **0.755** | 0.771 |

- **What was reached:** with 5 calibration repetitions of each of 8 gestures (about 6 minutes), gesture identification accuracy and balanced accuracy are above 80%.
- **What was not reached:** end-to-end macro-F1 with rest counted is 0.755, below the 80% target; per test subject it is 0.815, 0.769 and 0.679. Without calibration it is 0.381, so 80% is not reachable for a person who has not calibrated on this dataset.
- **How:** 8 gestures chosen on development subjects, calibration by repetition, a two-stage classifier (rest vs active, then which gesture), and a causal 5-window moving average. Electrode-shift augmentation was tried and made results worse. A higher-sampling-rate dataset was not used.
- **Caveat:** the vocabulary was selected to be separable, so results describe this 8-gesture set, not the 40-gesture task. Three test subjects is a small sample.

Read next: [`V2_PROTOCOL.md`](V2_PROTOCOL.md) (written before the test run), [`reports/V2_RESULTS.md`](reports/V2_RESULTS.md) (results, per subject, dev vs test), and the v2 section of [`MODELING.md`](MODELING.md). The v1 documents are kept unchanged in [`docs/v1_snapshot/`](docs/v1_snapshot/).

## Dataset

The project uses **Ninapro Database 1 (DB1)**, a public benchmark of forearm sEMG and hand-kinematic recordings from 27 participants with intact limbs performing 52 hand movements plus rest. Signals were recorded using ten Otto Bock MyoBock 13E200 electrodes at 100 Hz. The original database and acquisition protocol are described by Atzori et al. (2014).

The working dataset is accessed through a csv mirror for practical processing while the official Ninapro record remains the source of provenance and citation. The raw data are excluded from version control.

## v1 scope decision (41 classes)

This section, "v1 results" and "v1 evaluation protocol" describe the v1 study. v2 narrows the task to 8 gestures plus rest, see above.

This project uses all **27 participants** and focuses on movements that better reflect the control granularity of a practical myoelectric hand:

- **Exercise B:** 17 hand configuration and basic wrist movement classes
- **Exercise C:** 23 grasping and functional movement classes
- **Rest:** 1 class

This produces **41 classes in total**.

Exercise A, which contains individual finger movements, is deliberately excluded. Independent finger control is not the standard output of unmodified surface-EMG control in commercial myoelectric hands; whole hand grasp patterns and wrist relevant functions offer a more defensible functional target for this study. The exclusion is therefore a use case decision, rather than an attempt to simplify the benchmark arbitrarily.

## v1 results (41 classes, no calibration)

Two models were carried through the full pipeline to a final evaluation on a holdout split that influenced zero modeling decisions: an LDA classifier (classical, handcrafted MAV/RMS/WL/SSC features) and a raw-signal 1D CNN.

| Model | Holdout accuracy | Holdout macro-F1 |
|---|---|---|
| LDA (empirical priors) | 0.4961 | 0.0623 |
| CNN (lr=3e-4) | 0.5999 | 0.1072 |

**The headline finding is not "CNN wins."** A systematic, per-class comparison (41 classes, not just the one or two that stand out) shows CNN winning on 31 classes and LDA winning on 10. More importantly, restricted to true active-gesture windows only (excluding rest, which is ~59% of the data), **LDA is more accurate than CNN at the exercise-group level on both gesture categories** (40.6% vs. 34.6%, and 63.1% vs. 45.1%). CNN's overall edge comes entirely from its much stronger rest detection. On a true active gesture it defaults to predicting "rest" far more often than LDA does. On one gesture category, almost as often as it gets the answer right.

The two models fail in different, specific ways rather than one being strictly more robust: LDA abandons a handful of classes outright but keeps attempting an active-gesture prediction elsewhere. CNN never fully abandons a class but is more prone to predicting "no gesture" when the signal is weak. Which failure mode matters more depends on the application, a prosthetic device that misreads one gesture as another and one that does nothing when the user intends a grasp are not equivalent failures, and this project documents that trade-off rather than declaring a winner.

On validation, 12 independent model/configuration combinations all landed in the same ~0.10-0.13 macro-F1 band. On holdout the CNN (0.1072) falls inside that band and LDA (0.0623) below it; neither exceeds it. Per subject, the CNN scores higher on all three holdout subjects, but its advantage is concentrated in one of them. The limiting factor throughout is the task definition itself (41 fine-grained gesture classes resolved from a 200ms, 10-channel window), not the choice of classifier.

Full detail, in order of depth:
- [`MODELING.md`](MODELING.md), the complete decision log: feature selection, the classical model investigation, the CNN hyperparameter sweep, and why the investigation was called "closed" after 12 configurations converged to the same ceiling.
- [`reports/HOLDOUT_RESULTS.md`](reports/HOLDOUT_RESULTS.md), the final holdout evaluation.
- [`reports/ERROR_ANALYSIS.md`](reports/ERROR_ANALYSIS.md), the per-class and exercise-level error analysis behind the failure-mode finding above.
- [`reports/per_subject_holdout.md`](reports/per_subject_holdout.md), macro-F1 for each of the three holdout subjects under both models.
- [`reports/LATENCY_BENCHMARK.md`](reports/LATENCY_BENCHMARK.md), CPU inference latency for both models against the 50 ms window step (both well inside it; a laptop-CPU measurement, not an embedded-hardware claim).
- [`REPRODUCING.md`](REPRODUCING.md), exact steps to regenerate every result in this repo from the raw data.

## v1 evaluation protocol

In v2 the subjects are re-assigned: 24 development subjects (v1 train, validation and holdout) and final test subjects 11, 14 and 19; see `V2_PROTOCOL.md`. v1 used:

Participants, not repetitions or individual windows, are separated across splits:

| Split | Participants | Purpose |
| --- | ---: | --- |
| Training | 18 | Fit model parameters |
| Validation | 3 | Select models and tune hyperparameters |
| Test | 3 | Reserved in v1; used for the v2 final evaluation (subjects 11, 14, 19) |
| Holdout | 3 | Final evaluation, run only after every modeling decision was already made |

No participant may occur in more than one split. Model selection, feature choices, architecture, and hyperparameters were all decided using the training and validation data (and subject-grouped cross-validation within training) only. The holdout split was not used until the final evaluation reported in [Results](#v1-results-41-classes-no-calibration) above, and no decision was made using its results. The evaluation script was re-executed during development (after bug fixes, and once more to save confusion matrices), always on the same two already-chosen models.

## Models

The study compares four structurally different approaches to the same sEMG classification problem, three classical and one learned:

1. **Linear Discriminant Analysis (LDA):** the primary baseline, a fast, domain-authentic choice given LDA's status as the real-world clinical standard for myoelectric control. Fit on handcrafted time-domain features per channel: mean absolute value (MAV), root mean square (RMS), waveform length (WL) and slope sign changes (SSC). Zero crossings (ZC) were excluded at modeling time (the signal is rectified, making ZC structurally degenerate); see `MODELING.md`.
2. **Quadratic Discriminant Analysis (QDA):** a diagnostic run, not a model carried to final evaluation, used to isolate whether LDA's shared-covariance assumption was limiting performance. It was not: QDA matched LDA's macro-F1 under both prior settings tried.
3. **LinearSVC:** a discriminative counterpoint to the two generative methods above, testing whether a max-margin decision boundary (rather than a per-class distribution estimate) could do better on the same handcrafted features. It did not.
4. **A compact 1D convolutional neural network (CNN):** trained on raw, windowed multi-channel sEMG to learn its own features directly from the signal, rather than from the four handcrafted features above.

All four approaches, and every prior/covariance/class-weighting/hyperparameter variant tried within them (12 configurations in total), converge to the same ~0.10-0.13 macro-F1 band. See [`MODELING.md`](MODELING.md) for the full investigation and decision log.

Preprocessing uses 200 ms windows with a 50 ms step. All filtering, normalization, and class-weighting choices were fitted using training data only and are documented in `MODELING.md`.

## Limitations and responsible interpretation

- **Participant population:** DB1 contains participants with intact limbs, not people with amputations. Residual limb EMG patterns, electrode placement, skin properties, fatigue, and control strategies may differ substantially for prosthesis users.
- **Sampling rate:** DB1 is sampled at **100 Hz**. This constrains the frequency information available compared with higher rate EMG acquisition systems.
- **Dataset shift:** performance on a benchmark dataset does not establish performance across new sensors, electrode placements, limb conditions or daily life movement contexts.
- **Safety:** a misclassified command in a physical prosthesis could lead to an unintended grasp or release. Classification accuracy alone is not a safety validation.

Results will be reported as benchmark findings under this defined protocol, with uncertainty and per-class/per-participant errors considered alongside aggregate metrics.

## Reproducibility

- Raw and processed datasets, trained weights, and generated artifacts are not committed to the repository.
- Dataset source, file names, checksums and access terms are recorded in a dataset manifest.
- Random seeds, split assignments, preprocessing parameters and model settings are versioned in configuration files.
- Assertions will verify that there is zero participant overlap between splits.
- Exact, ordered reproduction steps are in [`REPRODUCING.md`](REPRODUCING.md).

## Reference

Atzori, M., Gijsberts, A., Castellini, C., et al. (2014). *Electromyography data for non-invasive naturally-controlled robotic hand prostheses*. **Scientific Data, 1**, 140053. https://doi.org/10.1038/sdata.2014.53

## Data provenance

- [Official Ninapro DB1 record](https://ninapro.hevs.ch/instructions/DB1.html)
- [Working CSV mirror on Kaggle](https://www.kaggle.com/datasets/mansibmursalin/ninapro-db1-full-dataset)
