# v2 protocol: written before the v2 test result existed

Date written: 2026-10-30. The reserved test subjects (11, 14, 19) had not been evaluated by any v1 or v2 code when this file was written. Every number below comes from the 24 development subjects.

## Why v2 exists

v1 asked a 41-class model to recognise gestures in people it had never seen, from 200 ms of 10 channels sampled at 100 Hz. Every model landed at 0.10-0.13 macro-F1 (holdout: CNN 0.107, LDA 0.062). The v1 write-up listed six things to do differently; v2 acts on them:

| v1 suggestion | v2 decision |
|---|---|
| Start with 8-12 functional grasps | 8 gestures + rest (9 classes), chosen on development subjects |
| Higher-sampling-rate dataset | **Not done.** Only DB1 is available here (100 Hz, already smoothed). Named as the biggest remaining limit |
| Short per-user calibration | Calibration by repetition, k = 0, 1, 3, 5, 7 repetitions of each gesture |
| Smooth predictions | Causal moving average over 5 windows |
| Hierarchical classifier | Stage 1 rest vs active, stage 2 which gesture |
| Electrode-shift augmentation / domain adaptation | Tried, **rejected** (see "Tried and dropped") |

## Roles of the subjects

| Group | Subjects | Role |
|---|---|---|
| Development | 24 = v1 train (18) + v1 validation (3) + v1 holdout (3) | Every decision, via 6-fold subject-grouped cross-validation |
| Final test | 11, 14, 19 | One evaluation, at the end. Never evaluated in v1 |

The v1 holdout subjects (4, 13, 18) moved into development because v1 already analysed their errors in detail; they can no longer be an unbiased judge.

## Protocol

- **Task.** Gesture recognition for one person who first records a short calibration. Scored on repetitions 2, 5 and 10 of that person (the standard Ninapro test repetitions), none of which is used for calibration or for choosing the vocabulary.
- **Calibration.** The first k repetitions of every gesture in the order 1, 3, 4, 6, 7, 8, 9. Rest windows follow the repetition of the movement before them, so no window of a repetition is split across the calibration/evaluation boundary. Time cost at the DB1 median durations (3.8 s per movement, 4.7 s per rest): 8 gestures x k repetitions x (3.8 + 4.7) s, so k = 3 is about 3.4 minutes and k = 5 about 5.7 minutes. This is an estimate from the recording timings, not a measured user fitting.
- **Vocabulary (design step, disclosed).** Greedy backward elimination from all 40 gestures: per development subject, LDA trained on repetitions 1, 3, 4, 6, 7 and scored on 8, 9; the weakest gesture by F1 is dropped each round (`scripts/select_vocabulary.py`, full path in `reports/v2_vocabulary_path.json`). Chosen 8: `2_3, 2_7, 2_13, 2_16, 3_17, 3_20, 3_22, 3_23`. This picks gestures that are easy to tell apart, so **results describe this vocabulary, not the 40-gesture task**. Gesture names are deliberately not written here until checked against the official Ninapro DB1 movement list.
- **Features.** v1's 40 columns (MAV, RMS, WL, SSC per channel; ZC dropped because the signal is rectified).
- **Models.** `HistGradientBoostingClassifier`, 60 iterations, learning rate 0.15, 15 leaves, no early stopping. Source windows thinned (every 3rd; rest to 10% and re-weighted). Calibration windows carry weight 100.
- **Smoothing.** Causal moving average over 5 windows. It adds up to 200 ms of decision delay on top of the 200 ms window.

## Metrics, and why accuracy is not the headline

With 8 gestures rest is 87% of windows, so plain accuracy sits at 0.88-0.96 on development data even for models that miss most gestures. Reported instead:

- **End-to-end macro-F1 and balanced accuracy**, rest included, every window scored.
- **Gesture identification accuracy and macro-F1**, scored only on windows whose true label is a gesture, predicting among the 8 gestures. This is how Ninapro-style results are usually quoted.
- Plain accuracy is reported for completeness only.

Means are taken over subjects, not pooled over windows.

## Development results (24 subjects, subject-grouped 6-fold; nothing here touched the test subjects)

| Rung | End-to-end macro-F1 | Balanced accuracy | Gesture accuracy | Gesture macro-F1 |
|---|---|---|---|---|
| Flat model, no calibration | 0.366 | 0.393 | 0.446 | 0.423 |
| + hierarchy | 0.410 | 0.431 | 0.491 | 0.464 |
| + smoothing | 0.421 | 0.442 | 0.511 | 0.481 |
| + calibration, k = 1 | 0.645 | 0.658 | 0.739 | 0.731 |
| + calibration, k = 3 | 0.766 | 0.788 | 0.870 | 0.868 |
| + calibration, k = 5 | 0.795 | 0.825 | 0.909 | 0.907 |
| + calibration, k = 7 | 0.810 | 0.843 | 0.923 | 0.922 |

## Pre-registered claims for the test subjects

- **Primary setting: k = 5** (config `v2.calibration_repetitions`). Chosen from the table above because k = 3 left balanced accuracy below 0.80 on development data and k = 5 cleared it; the cost is about six minutes of calibration.
- Expected: gesture accuracy above 0.80 and balanced accuracy above 0.80. End-to-end macro-F1 is expected near 0.79-0.80, i.e. **borderline against the 0.80 target**.
- Expected: without calibration (k = 0) macro-F1 stays near 0.4. **80% for a person with no calibration is not reachable on this dataset**, and the report will say so.
- The whole k curve (0, 1, 3, 5, 7) is reported. No setting is chosen after seeing test results.
- The test subjects are scored by `scripts/evaluate_v2_test.py`, which refuses to run twice without `--force` and records the run number.

## What was explored on development subjects before freezing (disclosure)

Choices below were made by looking at development-subject results on repetitions 2, 5, 10, so development numbers are mildly optimistic for them:

- Calibration weight 10, 30, 100, 300: gesture accuracy 0.842, 0.854, 0.859, 0.863 (gradient boosting, 8 gestures, k = 3). 100 was chosen where gains flatten.
- Smoothing window 1, 5, 9 and a stage-1-only window and threshold sweep: 5 helped a little; the stage-1 variants gave no gain, so they were not adopted.
- Vocabulary: an a priori functional set (rest + 6 gestures: fist, open hand, wrist flexion/extension, pronation/supination, chosen by prosthetic function) was tried first. With 3 calibration repetitions its gesture accuracy was 0.771, below the data-selected 8-gesture set's 0.842 despite having fewer gestures.

## Tried and dropped

- **Electrode-shift augmentation** (rolling the 8 ring channels by one position as extra training copies): gesture accuracy fell from 0.842 to 0.810 at k = 3. DB1 has one session per person, so there is no real electrode shift for it to protect against, and the copies add noise. Not adopted.
- **Per-subject feature normalisation and log features:** no gain without calibration (0.39-0.41 vs 0.42 macro-F1 on 7 classes).
- **Gradient boosting vs LDA:** when trained on the same person's repetitions (7-class set), boosting reached 0.75-0.77 macro-F1 against 0.66-0.67 for LDA, so boosting is the v2 model.

## Known limits that v2 does not remove

- 100 Hz, already-smoothed envelope signal; the dominant remaining error is rest versus active (false activations in rest windows, and onset/offset windows). On development data, 19% of errors sit within 200 ms of a label change; the rest are spread through the recording.
- Only 3 test subjects; per-subject results are shown next to every mean.
- Intact-limbed subjects only; no clinical claim.
- No deep-learning rung in v2 yet. The v1 CNN (41 classes, no calibration) is the deep-learning reference.

## Outcome (added after the test run; the sections above were not edited)

The test subjects were evaluated once (run 1). At k = 5: gesture accuracy 0.896, balanced accuracy 0.806, end-to-end macro-F1 0.755. The pre-registered expectation of end-to-end macro-F1 near 0.79-0.80 was not met; the 0.80 target for it was missed. See `reports/V2_RESULTS.md`.

---

# CNN rung: pre-registration (written 2026-10-30, before any CNN number exists)

## Question

Boosting on hand-built features reached 0.896 gesture accuracy but 0.755 end-to-end macro-F1 on the test subjects, the loss being mostly rest windows predicted as gestures. Does a small CNN that learns its own features from the raw window, and adapts to the new person by fine-tuning on the calibration repetitions, do better on end-to-end macro-F1? Nothing in the earlier results says it will: in v1 the CNN and LDA landed in the same band, and the 100 Hz envelope carries little fine structure for a network to find. A negative result is a valid outcome and will be reported as one.

## Design (fixed before running)

- Same task: 8 gestures + rest, same vocabulary, same 24 development subjects and the same 6 subject-grouped folds as `scripts/run_v2_ladder.py`, same calibration repetitions, same scoring repetitions (2, 5, 10), same causal 5-window smoothing, same metrics.
- Same source selection as boosting (`thin_source_indices`: every 3rd window, rest at 10% re-weighted x10).
- Model: v1's `SEMGCNN` on the raw 10 x 20 window, per-channel normalisation from source windows only, one 9-class softmax, no explicit rest-vs-active stage.
- Pre-training: 8 epochs, AdamW, learning rate 1e-3, batch 512, weighted cross-entropy.
- Adaptation: copy of the pre-trained network, fine-tuned for 5 epochs on the person's k calibration repetitions (weight 10) plus an equal number of replayed source windows. Batch-norm statistics frozen. Not tuned: calibration weight, replay ratio, epochs, pre-training settings.
- Rungs reported: CNN with no calibration, and k = 1, 3, 5, 7 (`cnn_zero_shot`, `cnn_calibrated_k{k}`).

## The only search (four settings, disclosed)

| Fine-tune scope | Fine-tune learning rate |
|---|---|
| all layers | 1e-4 |
| all layers | 1e-3 |
| classifier layer only | 1e-4 |
| classifier layer only | 1e-3 |

The setting with the highest development macro-F1 at k = 5 is the CNN's setting. All four development results are reported whether or not the test subjects are ever used. Four settings chosen on the same 24 people make the winner's development score mildly optimistic.

## Rule for touching the test subjects

The test subjects were already scored once by boosting (run 1) and the CNN idea followed from that result, so a CNN test score is a **second look at the same three people**. `scripts/evaluate_v2_cnn_test.py` therefore refuses to run unless:

1. the chosen setting is the best of the four on development macro-F1 at k = 5, and
2. its development macro-F1 at k = 5 is at least **0.01 higher** than boosting's development value (0.795), i.e. at least 0.805.

If either fails, the finding is "the CNN did not beat boosting on development data", no CNN number is computed for the test subjects, and the boosting result stays the project's headline. If the script is run, it is run once; the output records that it is a second look and whether `--override` was used. The CNN test score is reported next to boosting's, never instead of it, and no CNN decision may be changed after seeing it.

## What I expect

Roughly equal to boosting, within about 0.03 macro-F1, with the CNN more likely to help the rest-versus-active decision than the choice among gestures. This is a guess from v1, not a result. Fine-tuning on a few thousand windows from one person can overfit; the replay windows and frozen batch-norm statistics are there to limit that.

## Limits of this setup

- The CNN code was written and its non-torch parts tested in an environment without PyTorch. The network training itself (`tests/test_cnn_v2.py`, torch part; `scripts/run_v2_cnn_ladder.py --smoke`) has to be run on a machine with PyTorch before any number is trusted.
- Run times were not measured; expect hours, not minutes, for all four settings on a laptop CPU.
- Run-to-run variation from random initialisation is not measured (one seed). Differences under about 0.01 should be read as ties.

