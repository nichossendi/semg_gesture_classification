# Modeling decisions

## Why LDA first

Linear Discriminant Analysis is the real-world clinical standard for
myoelectric control, fast enough for real-time use in actual prosthetic
devices, not just a convenient scikit-learn default. Using it as the
first baseline is a domain-authentic choice, not just "the easy one to
try first."

## Feature columns: 40, not 50

ZC columns are excluded here, at modeling time, not deleted from the
saved `.npz` files. See FEATURES.md for the full reasoning: the signal
is confirmed rectified, so ZC is structurally constant (zero variance),
which is a real numerical-stability risk for LDA's covariance-based fit,
not just an uninformative column. `src.baselines.select_feature_columns`
does this exclusion, tested to confirm it cannot silently exclude
everything (a guard against a typo'd prefix removing the whole feature
set without any error).

## Standardization

`StandardScaler`, fit on train only, applied to train and validation.
LDA's `svd` solver (the default, used here explicitly) does not strictly
require scaling the way distance-based methods do, but the five features
here span genuinely different scales and types, continuous amplitude
measures (MAV, RMS, WL) alongside SSC, a small integer count and
without scaling, a feature could dominate the covariance structure by
raw magnitude rather than genuine discriminative power. Fitting the
scaler on train only (never on validation) avoids leaking validation
statistics into the model, the same discipline as fitting the label
encoding and every other train-derived artifact only on train.

## Evaluation design: validation set + subject-grouped CV, not either alone

Two numbers, answering two different questions:

1. **Validation accuracy** (3 subjects, never trained on): the actual
   deployment question, does this generalize to a genuinely new person?
2. **6-fold GroupKFold CV within the 18 train subjects** (3 held-out
   subjects per fold, matching the validation set's size on purpose, so
   the two numbers are directly comparable): a robustness check on that
   single validation estimate. With only 3 validation subjects, one
   estimate could be an unusually easy or hard draw. Real per-subject
   heterogeneity has already been found in this dataset (anomaly rates
   from 6.40% to 12.94% across just four 3-subject groups), so this
   is not a hypothetical concern.

`train_lda_baseline.py` flags automatically if validation accuracy falls
outside the CV fold range by more than 2 standard deviations from the CV
mean, worth investigating if it fires, not something to explain away.

GroupKFold ensures no subject appears on both sides of any fold,
tested directly in `tests/test_baselines.py`, not just assumed from
GroupKFold's documentation.

## Per-subject accuracy, not just an aggregate

`src.baselines.per_subject_accuracy` is reported for the validation set
and reused wherever a later baseline needs the same breakdown
rather than rebuilt each time. An aggregate accuracy can hide a
model that works well for most subjects and badly for one or two,
worth knowing which, given the per-subject variation already documented
throughout this project.

## What gets saved

- `models/lda_baseline.joblib`: the fitted model, the fitted scaler, and
  the exact 40 feature column names used, bundled together so the
  model can never accidentally be applied to a differently ordered or
  differently sized feature vector later without an explicit mismatch.
- `reports/lda_baseline_results.json`: validation accuracy/macro-F1,
  per-subject breakdown, CV fold scores and summary stats, and which
  columns were used/excluded, a structured, versioned record, not just
  console output that disappears at the end of the terminal session.

## Results: the accuracy/macro-F1 split is real, and priors do not fix it

First real run, empirical (default) priors: validation accuracy 0.6260,
macro-F1 0.1099, accuracy driven almost entirely by rest (~59% of the
data), active-class performance is actually poor. The CV-vs-validation
consistency check did not fire (CV mean accuracy 0.6014, CV mean
macro-F1 0.1003. Both close to the validation numbers, so this is not
an unusually easy or hard validation draw).

Hypothesis 1 tested: majority-class bias from the empirical prior.
Re-run with `priors` forced uniform: accuracy fell to 0.4051 (losing on
rest, which empirical priors were getting mostly right) while macro-F1
only rose to 0.1202. A real but marginal move, not a fix. Most of the
macro-F1 ceiling survives the prior change untouched.

Hypothesis 2 tested: LDA's shared-covariance assumption. Built
`scripts/train_qda_diagnostic.py` to isolate exactly this one variable.
QDA fits a separate covariance matrix per class instead of one shared
matrix, with every other part of the pipeline (features, scaler
discipline, split, CV protocol, priors comparison) held identical to
the LDA run. Result:

| Setting           | LDA macro-F1 | QDA macro-F1 |
|--------------------|-------------:|-------------:|
| Empirical priors   | 0.1099       | 0.1083       |
| Uniform priors      | 0.1202       | 0.1076       |

QDA does not meaningfully beat LDA under either prior, if anything it is
slightly worse, and validation accuracy is also slightly lower under
QDA (0.5869 vs 0.6260, empirical). **Shared covariance was not the
problem.** Both hypotheses tested so far (priors, covariance structure)
leave the macro-F1 ceiling essentially unmoved, which points at the
features themselves (MAV/RMS/WL/SSC) not carrying enough
linearly-or-quadratically-usable signal to separate most of the 40
active classes, consistent with the identified overlap cluster
(`2_1, 2_8, 2_9, 2_11, 2_12, 3_1, 3_5, 3_6`). This makes the CNN
(learning its own features from the raw signal) load-bearing for this
project, not just a comparison baseline.

One data-quality finding surfaced by the QDA run specifically: fitting
raised "covariance matrix ... is not full rank" warnings for 25 of the
41 classes (161 warnings across the 6 CV folds, consistently, roughly
25-27 per fold). This is not a thin-class problem (the smallest
training class has 10,560 samples against 40 features, far above the
`5x` rule-of-thumb margin checked up front). It is consistent with
MAV/RMS near-redundancy finding: two near-duplicate feature blocks
make any per-class covariance matrix structurally close to singular
regardless of sample size. Worth a closer look before relying on any
covariance-based method again (dropping one of MAV/RMS, or combining
them), not addressed here since it does not change this diagnostic's
conclusion either way (QDA still does not help even in the one feature
block that is conditioned fine).

Per-subject pattern holds across every variant tried (LDA x2 priors,
QDA x2 priors): subject 23 is consistently the weakest of the three
validation subjects (e.g. 0.580 under LDA empirical, 0.527 under
QDA empirical) while 16 is consistently the strongest. Not acted on
now, but worth carrying into error analysis, a subject-level
effect this consistent across four different model fits is unlikely to
be noise.

## Baseline model decision, reversed

The uniform-priors model was originally saved as `models/lda_baseline.
joblib` ("the baseline going forward"), on the reasoning that it pushed
macro-F1 up. That decision is reversed: the QDA diagnostic shows the
priors were never the actual fix for the macro-F1 ceiling (QDA's
macro-F1 is flat across priors too, under a completely different
decision rule), so uniform priors was paying a real ~22-point accuracy
cost for a ~1-point macro-F1 gain that does not track back to anything
that was actually broken. Empirical priors is also the more honest fit
for how this would run in practice. Rest genuinely is ~59% of real
myoelectric signal, so a model that does not know that is less
representative of deployment, not more. `scripts/train_lda_baseline.py`
now saves the **empirical-priors** model as the baseline
(`saved_model_priors: "empirical"` in the results JSON). Macro-F1
keeps being reported as the headline diagnostic metric regardless of
which model is saved. This reversal is about which model file to keep
around, not about which number matters.

## LinearSVC, a discriminative counterpoint

LDA and QDA are both generative, Gaussian-likelihood methods: each models
a per-class feature distribution and classifies by which distribution a
point more likely came from. Both hit the same macro-F1 ceiling under
every prior/covariance variant tried. `scripts/train_linearsvc_baseline.py`
tests whether that is a property of the *generative* approach itself, not
just priors or covariance structure, by swapping in a discriminative
method that never estimates a distribution or inverts a covariance
matrix. LinearSVC just fits a max-margin linear boundary directly.
Everything else held identical: same 40 non-ZC columns, same
scaler-fit-on-train discipline, same split, same 6-fold subject-grouped
CV protocol.

Implementation notes, both driven by the dataset's scale
(~1.26M training windows, 40 features):
- `dual = False` - scikit-learn's own guidance for n_samples >> n_features,
  true here by four orders of magnitude.
- `max_iter` raised from sklearn's default (1000), and liblinear's
  `ConvergenceWarning` is caught and reported explicitly rather than left
  to print to stderr where it is easy to miss in a long run. A poor
  macro-F1 from an unconverged fit is a different finding from a
  genuinely poor max-margin fit, and the script says which one it is
  rather than letting the two get conflated.

Class-weight comparison (unweighted vs. `class_weight="balanced"`) runs
parallel to the priors comparison, same question, asked of a
discriminative method's loss function instead of a generative method's
decision rule. The script applies the same discipline previously learnt the
hard way: it does not default to saving whichever variant has the higher
macro-F1. It only prefers the balanced model if the macro-F1 gain clears
the run's own CV fold-to-fold spread (the noise floor) *and* the accuracy
cost stays under 10 points; otherwise it saves the unweighted model and
says so explicitly, console output included. Verified against two
synthetic scenarios before trusting it on real data: one where balanced
weights genuinely help (clearly separable classes, imbalanced counts,
script correctly saved the balanced model) and one with heavy class
overlap mirroring the real EMG ceiling (balanced and unweighted converged
to the same result, script correctly saved unweighted, matching the
"do not assume the bias-correction is a free win" lesson).

Also pulls in `lda_baseline_results.json` and `qda_diagnostic_results.json`
if present (never hardcoded) for a single six-row macro-F1 table across
every generative + discriminative variant tried so far, plus the spread
across all of them, the single number that answers the question this
whole exercise was set up to answer:

  - **Spread stays narrow (< ~0.05) across all variants** -> three
    structurally different classical approaches, shared-covariance
    generative, per-class-covariance generative, margin-based
    discriminative, land in the same place regardless of how
    class-imbalance is handled. That is about as strong a case as
    classical ML can make that the ceiling is the hand-crafted features
    (MAV/RMS/WL/SSC) themselves, not the model family. Makes the CNN
    (learning its own features from the raw signal) load-bearing for
    this project, not just a comparison baseline.
  - **LinearSVC clears the others by a real margin** -> the generative /
    covariance-based framing itself was part of the limitation, not just
    the features, a more optimistic and genuinely different finding
    from what was previously suggested, worth a closer look at *why* before
    moving on (e.g. whether a kernel SVM or other discriminative method
    is worth a further round before the CNN).

## Result: the narrow-spread case, confirmed

| Variant | Validation macro-F1 |
|---|---:|
| LDA, empirical priors | 0.1099 |
| LDA, uniform priors | 0.1202 |
| QDA, empirical priors | 0.1083 |
| QDA, uniform priors | 0.1076 |
| LinearSVC, unweighted | 0.0959 |
| LinearSVC, balanced | 0.1125 |

Spread across all six: **0.0243** (0.0959-0.1202). No convergence warnings
on either fit (`max_iter = 5000` was enough both times) and no thin-class
issue, so there is no numerical-artifact explanation for the result either.
These are clean fits. Both class-weight variants converged; the script's
own decision rule correctly declined to save the balanced model (macro-F1
gain of 0.0166 did not clear the run's CV fold-to-fold spread of
0.031-0.036, and cost 3.6 accuracy points). The lesson held up
automatically on a genuinely different dataset slice, not just the one it
was written against.

LinearSVC's unweighted macro-F1 (0.0959) is in fact the single worst
result of any variant tried across three model families. A purely
discriminative, max-margin method does not do better than either
generative method here, if anything slightly worse before weighting is
accounted for. Combined with LDA and QDA's results, **three structurally
different classical approaches - shared-covariance generative,
per-class-covariance generative, margin-based discriminative, all land
within a quarter-point-of-macro-F1 band (~0.08-0.12), regardless of how
class imbalance is handled in each.** That rules out model family as the
lever and leaves the hand-crafted features (MAV/RMS/WL/SSC) as the
remaining explanation by elimination across three separate, independent
tests, not just one.

**Decision: classical modeling is done for this project's baseline
purposes.** No further classical variant (kernel SVM, random forest,
gradient boosting, further hyperparameter tuning) is planned before the
CNN, the evidence bar for "it is the model, not the features" would need
a result clearly outside this ~0.08-0.12 band, and nothing in the
pattern across six fits from three families suggests more tuning closes
that gap. The CNN, which learns its own features from the raw
signal rather than from MAV/RMS/WL/SSC, is the load-bearing step for
whether this problem is solvable with the available channels at all, not
an optional comparison point.

One practical note for reproducibility: the real run (1.26M training
windows, 41 classes, one-vs-rest under the hood) took ~2.3 minutes per
fit and ~29-30 minutes per 6-fold CV sweep, about 70 minutes total for
both class-weight variants. Worth knowing before kicking off the CNN
training, which will run considerably longer.

## A raw-signal CNN, and the data pipeline it needs

Three structurally different classical model families landed within a
0.0243 macro-F1 band. By elimination, the hand-crafted features
(MAV/RMS/WL/SSC) are the remaining suspect. This section builds the one
thing that tests that directly: a CNN that learns its own features from
the raw windowed signal instead of those four.

### Window size: reused, not revisited

The CNN consumes the same windows_emg.npy from before (20 samples / 200ms,
5-sample step) rather than re-windowing with a CNN friendlier size.
200ms is itself a standard window length in real-time myoelectric
control literature, and re-deriving the entire windowed dataset three
days into a pipeline built around this size would be a large, costly
change for an unproven benefit. It does, however, directly constrain the
architecture, see below.

### Architecture (`src/cnn_model.py`)

Three conv blocks (10->32->64->128 channels, kernel sizes 5/3/3), two
max-pools, global average pool, one linear classifier head, about 38k
parameters. Deliberately shallow: the temporal dimension is only 20
samples, so a deeper stack of stride/kernel-2 poolings would run out of
samples before it ran out of layers.

Ends in `AdaptiveAvgPool1d(1)` rather than flattening the final feature
map, which is a real trade-off made explicitly: global average pooling
discards whatever within-window timing survives the two poolings (5
remaining positions) in exchange for a far smaller classifier (128 ->
41 instead of 640 -> 41), meaningful given several active classes have
only ~10-16k training windows. Flagged as a one-line change to revisit
later if the baseline underfits active classes specifically, not
treated as settled.

### Data pipeline: index-based access, not four copies of a 1.5GB array

`scripts/prepare_cnn_splits.py` joins `windows_metadata.parquet` to the
existing subject split (reused from `config.yaml`, same
`validate_subject_split` check as every other split-consuming script,
the split is derived once, never re-derived) and the existing
label encoding (`src.labels.build_label_encoding`, shared with every
classical baseline. Label 7 means the same gesture everywhere in this
project). Unlike `build_features.py`, it does **not** copy the
EMG array per split. `windows_emg.npy` is ~1.5GB (1.89M x 20 x 10
float64); duplicating it four times over would cost real disk space for
zero benefit when a `window_index` position is all any split actually
needs. Each split gets a small `.npz` of indices + labels instead.

`src/cnn_dataset.py`'s `EMGWindowDataset` reads the shared array via
`np.load(..., mmap_mode="r")`, so the OS pages data in from disk on
demand rather than this process holding ~1.5GB in RAM on top of whatever
the model/optimizer/DataLoader workers need. The memmap is opened
lazily, once per process, on first `__getitem__` call, not in
`__init__` - because a memmap opened in the main process does not
reliably survive being forked to `DataLoader` worker processes
(`num_workers > 0`) across platforms; this way each worker opens its own
independent handle on first use.

Per-channel normalization statistics (mean, std) are computed from TRAIN
windows only, in chunks (`compute_channel_stats`), so this step never
needs the full split loaded into memory, the same fit-on-train-only
discipline as `StandardScaler` in every classical baseline, applied here
to a raw-signal CNN instead of 40 hand-crafted columns.

### Class imbalance: one run per invocation, not two

An unweighted and a balanced/uniform variant, previously, could be fit
inside a single script run. LDA and LinearSVC are cheap. A CNN
is not: `scripts/train_cnn.py` runs **one** `--class-weighting
{none,balanced}` configuration per invocation. The handoff instructions
recommend a short, cheap comparison first, a couple of epochs on a
`--limit-train`/`--limit-val` subsample of both settings, before
committing to a long real run of whichever looks more promising, the
same "cheap check before the expensive run" discipline as a
2-subject smoke test, adapted because this step cannot be re-run twice
for free the way the classical baselines could.

Checkpointing and early stopping are both driven by validation
macro-F1, not accuracy, matching every decision since that
macro-F1 is the metric that actually answers this project's question.
Accuracy alone would let a CNN that mostly learns to predict "rest" look
like it is improving.

### Two real bugs found during verification, not assumed away

1. **A false claim in my own first draft.** The train `DataLoader` uses
   `drop_last = True`, and the comment originally justified this by saying
   `BatchNorm1d` would crash on a stray final batch of size 1. Direct
   testing (`model.train(); model(torch.randn(1, 10, 20))`) showed it
   does **not** crash, every `BatchNorm1d` in this architecture sits
   before the final length-1 pool, so there is always more than one
   spatial position to compute statistics over even with batch size 1.
   The comment was corrected and `test_forward_handles_batch_size_one_in_train_mode`
   pins the real behavior down, so a future architecture change that
   breaks this assumption (e.g. moving a `BatchNorm` after the pool)
   gets caught by a test instead of an intermittent crash mid-training.
   `drop_last = True` is kept anyway, for a smaller, real reason: with this
   dataset's severe imbalance, an undersized final batch has a
   meaningfully higher chance of being a single rare-class example,
   producing one unusually noisy gradient step per epoch.
2. **A version-dependent checkpoint-loading crash.** PyTorch 2.6+
   changed `torch.load`'s default to `weights_only = True`, which refuses
   to unpickle numpy arrays embedded in a checkpoint dict, hit directly
   while verifying this script (`channel_mean`/`channel_std` were being
   saved as raw numpy arrays). Fixed by storing them as tensors instead,
   which keeps the secure default working rather than needing
   `weights_only = False` on every load of a checkpoint this project wrote
   itself.

A non-finite loss guard (`run_epoch` raises `RuntimeError` if a batch's
loss is not finite) was also unit-verified directly against a model
crafted to emit NaN logits, rather than assumed to work from reading the
code, a poor result from a diverged run should fail loudly, not get
silently saved as a real number.

All of the above, dataset shape/dtype/normalization correctness, index
selection (not position) addressing into the shared array, every
constructor/forward error path, the model's behavior at a different
window length, and the batch-size 1 behavior above, is covered by
`tests/test_cnn_dataset.py` and `tests/test_cnn_model.py` (21 tests,
passing against a small synthetic `windows_emg.npy`, not the real
~1.5GB file). The full pipeline
(`prepare_cnn_splits.py` -> `EMGWindowDataset` -> `train_cnn.py`,
including the `balanced` class-weighting path, the `--limit-train`/
`--limit-val` smoke-test flags, and early stopping) was also run
end-to-end against synthetic data mirroring the real files' shapes
before handoff.

### Result: a real finding, and an unresolved problem underneath it

Pipeline ran clean end to end on the real data: 21/21 tests passed,
`prepare_cnn_splits.py` reproduced the exact same split sizes as every
earlier day (train 1,262,855 / validation 209,740 / test 211,382 /
holdout 206,796, confirms the split is still being reused, not
re-derived), device auto-detection correctly picked `mps` on the
MacBook's Apple Silicon GPU, and training is fast, ~17s/epoch on the
full 1.26M-window train split, so a full run plus early stopping
finished in ~2 minutes, not hours.

| Variant | Best epoch | Validation macro-F1 | Validation accuracy |
|---|---:|---:|---:|
| CNN, unweighted | 1 | **0.1329** | 0.6329 |
| CNN, balanced | 1 | 0.1159 | 0.3584 |

Context against every classical variant tried so far:

| Variant | Validation macro-F1 |
|---|---:|
| **CNN, unweighted** | **0.1329** |
| LDA, uniform priors | 0.1202 |
| LDA, empirical priors | 0.1099 |
| LinearSVC, balanced | 0.1125 |
| CNN, balanced | 0.1159 |
| QDA, empirical priors | 0.1083 |
| QDA, uniform priors | 0.1076 |
| LinearSVC, unweighted | 0.0959 |

CNN-unweighted is nominally the best single result of any model tried in
this project. Two reasons not to read that as "the CNN broke the
ceiling" yet:

1. **It is not apples-to-apples.** Every classical number above is a
   6-fold subject-grouped CV mean, with a measured fold-to-fold spread of
   roughly 0.03-0.05 macro-F1 (LinearSVC's was 0.031-0.036). The
   CNN number is a single validation-split estimate, CNN training is too
   expensive to run a 6-fold CV sweep the way the classical baselines
   could. CNN-unweighted's margin over the next-best classical result
   (LDA uniform, 0.1202) is 0.0127, smaller than that noise band. It may
   be real, it is not established yet.
2. **Both CNN variants peaked at epoch 1 and got worse for 5 straight
   epochs afterward**, while train loss kept falling the whole time
   (unweighted: 1.38 -> 1.16; val macro-F1: 0.133 -> 0.121). That is
   textbook overfitting toward the dominant class(es), not noise. Val
   accuracy stayed roughly flat (0.633 -> 0.628) while macro-F1 actively
   got worse, meaning the model's continued improvement on train loss was
   going almost entirely into the easy majority-class signal, at the
   active classes' expense. `ReduceLROnPlateau` did not catch it in time
   (it only halved the LR at epoch 4, two epochs after macro-F1 had
   already started declining). Early stopping worked exactly as designed
   and correctly kept epoch 1's checkpoint rather than a later, worse
   one, but that also means **the current result reflects essentially
   one good pass over the data before the model started overfitting, not
   a properly converged, well-regularized training run.** The honest
   summary is: a CNN's first, untuned attempt also lands in the same
   ~0.08-0.13 band the classical models occupy, with one epoch nominally
   on top of that band, not "the CNN also hit the ceiling, case closed."
   Whether a properly-tuned CNN can sustain or clear epoch 1's result is
   still an open question, not yet a negative result.

Both variants show the same pattern regardless of class weighting, which
points at the learning rate / regularization being too aggressive for
this setup rather than anything specific to how class imbalance is
handled and, as in every prior comparison in this project, unweighted
beat balanced at their respective peaks (0.1329 vs 0.1159), so class
weighting is not the lever to reach for first. Per-subject pattern also
held again: subject 23 was the weakest of the three validation subjects
under the unweighted run (0.584), consistent with every classical
variant tried previously, worth carrying into error analysis
as it is now been observed under five different models.

### Result: the ceiling is real, confirmed by a hyperparameter sweep

Four configurations, all `--class-weighting none` (unweighted beat
balanced at every peak so far, so the sweep focused there):

| Config | Best epoch | Val macro-F1 |
|---|---:|---:|
| lr=1e-3 (Day 8 default) | 1 | 0.1329 |
| lr=3e-4 | 10 | 0.1327 |
| lr=1e-4 | 5 | 0.1293 |
| lr=1e-3, weight_decay=1e-3 | 8 | 0.1280 |

Spread across all four best-epoch results: **0.0049**, tighter than the
classical baselines' own CV fold-to-fold noise (0.03-0.05). That settles
the question left open: epoch 1's 0.1329 was not a lucky early
peak that proper tuning would clearly beat or clearly fall short of
every configuration tried, across a 10x learning-rate range and a 10x
regularization range, converges to essentially the same place. This is a
genuine, robust ceiling for this architecture and representation on this
task, not a training-dynamics artifact.

The lr = 3e-4 run is also informative in a different way: instead of
the clean peak-then-monotonic-decline, it oscillates noisily within
a ~0.125-0.133 band for all 18 epochs (mean across epochs: 0.1284,
essentially identical to its own best single epoch of 0.1327 minus
normal noise). That matters for how "best epoch" should be read: with
~15-18 noisy epochs per run and only ~0.003-0.008 typical epoch-to-epoch
movement, picking the single best epoch out of that many is itself
subject to a selection/optimism bias, some epoch will look best purely
by chance, independent of any real improvement. The more honest estimate
of this architecture's real performance is closer to the **typical/mean
level across a stable run (~0.125-0.129)** than to any single cherry-picked
best epoch (~0.128-0.133). Applying the same scrutiny to the classical
comparison: LDA's best classical result (uniform priors) was 0.1202 on
the same kind of single validation set estimate CNN runs produce here
(not the more conservative 6-fold CV mean, which was lower, 0.1116, for
that same model), so the fair comparison is typical-CNN (~0.125-0.129)
vs. that single LDA estimate (0.1202): a gap of roughly 0.005-0.009.
**That is not a meaningful difference.** The honest conclusion is that a
raw signal CNN performs comparably to the best classical baseline on
this task, not meaningfully better and not meaningfully worse,
regardless of model family, feature representation (hand-crafted vs.
learned), or the hyperparameters tried across both.

Per-subject pattern held across all three new runs too (subject 23
weakest: 0.575/0.594/0.587 across the three sweeps; subject 16
strongest throughout), now observed consistently across seven
independent model configurations (LDA x2, QDA x2, LinearSVC x2, CNN x5).
That consistency is itself evidence this is a real subject-level effect
in the data, not model noise, and is flagged again.

### One more cheap, previously-flagged experiment before closing out modeling

The architecture used `AdaptiveAvgPool1d(1)` (global average
pooling), explicitly flagged at the time as a trade-off: it discards
whatever within-window timing survives the two max-pools (5 positions
remain at this project's window size) in exchange for a far smaller
classifier. `src/cnn_model.py`'s `SEMGCNN` now takes a `pool_positions`
argument (`train_cnn.py`'s `--pool-positions`, default 1, unchanged
behavior unless passed) so this can be tested directly instead of staying
a hypothesis: `--pool-positions 5` keeps all five post-pool positions
(fully flattened, no information-discarding average at all), using
`AdaptiveAvgPool1d(pool_positions)` rather than a hardcoded `Flatten` so
it stays correct even if `window_samples` ever changes (pinned down by
`test_pool_positions_also_works_at_a_different_window_length`). Verified
end-to-end against synthetic data (`cnn_pool5_test`) before handoff, real
run not yet done.

```
python scripts/train_cnn.py --cnn-dir data/processed/cnn --windows-dir data/processed/full \
  --out reports --epochs 20 --patience 8 --class-weighting none --pool-positions 5 --run-name cnn_pool5
```

If this also lands in the same ~0.125-0.133 band, that closes out the
last open architectural question and confirms the ceiling
is not about losing temporal resolution in pooling either, at that
point, four classical variants and multiple CNN architectures/
hyperparameters all agree, which is as strong a case as this project can
make that the limitation is the task itself (41 fine-grained classes
from a 200ms, 10-channel surface window) rather than any specific
modeling choice. If it does notably better, that is a real result worth
chasing further.

### Result: pool_positions=5 confirms global average pooling was the right choice

| Variant | Best epoch val macro-F1 | Typical/mean val macro-F1 | Parameters | Final train loss |
|---|---:|---:|---:|---:|
| pool_positions=1 (global average, kept) | 0.1327 | ~0.1284 | 38,281 | ~0.98 |
| pool_positions=5 (fully flattened) | 0.1229 | ~0.1140 | 59,273 | ~1.14 |

pool_positions=5 is worse on every axis that matters: lower best-epoch
macro-F1 (0.1229 vs 0.1327), lower typical macro-F1 (~0.1140 vs ~0.1284),
more than 50% more parameters for a worse result (59,273 vs 38,281), and
a *higher* final training loss (~1.14 vs ~0.98) despite the extra
capacity, the signature of mild overfitting rather than the extra
positions being used productively. This settles the question flagged
when the architecture was first built: global average pooling was not
an arbitrary default kept out of inertia, it is the better choice for
this window length and dataset, confirmed by actually testing the
alternative rather than leaving it as an untested hypothesis.

## Modeling investigation: closed

Twelve independent model/configuration combinations have now been tried
across four structurally different approaches:

- LDA: empirical priors, uniform priors (2 configurations)
- QDA: empirical priors, uniform priors (2 configurations)
- LinearSVC: unweighted, balanced (2 configurations)
- CNN: lr=1e-3 (Day 8 default), lr=3e-4, lr=1e-4, lr=1e-3 +
  weight_decay=1e-3, pool_positions=5, class-weighting balanced
  (6 configurations)

All twelve land in the same **~0.10-0.13 macro-F1 band**. The spread
within the classical family (0.0243) and within the CNN best-epoch sweep
(0.0049) is tighter than, or comparable to, the spread between the two
families. Three generative/discriminative classical approaches and six
CNN configurations spanning a 10x learning-rate range, a 10x
regularization range, two class-weighting strategies and two pooling
strategies all converge to the same place.

The subject-23-weakest / subject-16-strongest pattern has now been
observed in every one of the 12 configurations, independent of model
family, feature representation, or hyperparameters, the single most
consistent finding in the entire modeling investigation, more consistent
than any model-level result.

**Conclusion: the limiting factor is the task definition, not the
model.** 41 fine-grained gesture classes resolved from a 200ms,
10-channel sEMG window do not carry enough separable signal for any of
the four approaches tried, generative or discriminative, hand-crafted or
learned features, shallow or more heavily parameterized, to clear this
band. No further classical or CNN variant is planned; the next step is a
single, disciplined evaluation on the untouched holdout split, not more
tuning.

## Next: the models carried forward to holdout evaluation

Two models, one per family, chosen on validation/CV performance only,
never on the holdout split:

- **LDA, empirical priors** (`models/lda_baseline.joblib`), reversed
  from the uniform-priors save (see "Baseline model decision, reversed"
  above); empirical priors is both the stronger accuracy result and the
  more deployment-honest fit.
- **CNN, lr=3e-4** (`models/cnn_lr3e4.pt`), chosen over the nominally
  higher-scoring lr=1e-3 run (0.1329 at a single best epoch) because
  lr=3e-4 holds a stable ~0.125-0.133 plateau across 18 epochs rather
  than peaking once and declining; it is the more reliable checkpoint to
  trust, not the artifact of a lucky epoch selection.

## Final holdout evaluation

Both models above were evaluated on the holdout split (3 subjects,
`config.yaml` `holdout: [4, 13, 18]`), which had not influenced a single
prior decision, feature, architecture, hyperparameter, or class-weighting
choice, and no decision was made using its results. The evaluation script
was executed more than once during development (after bug fixes, and once
more to save the confusion matrices), always on the same two
already-chosen models.

| Model | Validation macro-F1 | Holdout macro-F1 | Holdout accuracy |
|---|---:|---:|---:|
| LDA (empirical priors) | 0.1099 | 0.0623 | 0.4961 |
| CNN (lr = 3e-4) | 0.1327 | 0.1072 | 0.5999 |

CNN's holdout macro-F1 (0.1072) falls inside the ~0.10-0.13 band
identified above. LDA's (0.0623) falls below it, the first result in
this project to land outside that band, and a reminder that the band was
established on validation/CV estimates, not a guaranteed floor. Full
detail: `reports/HOLDOUT_RESULTS.md`; per-class and exercise-level
breakdowns are in `reports/ERROR_ANALYSIS.md` and the per-subject
breakdown in `reports/per_subject_holdout.md`.

## Error analysis

The holdout evaluation showed CNN's holdout macro-F1 inside the established
~0.10-0.13 band and LDA's below it, and framed CNN as the more
robust model under subject shift. Error analysis complicates that framing.

**Collapse is fully LDA-specific.** LDA has 4 classes with recall exactly 0
on holdout (`2_3`, `2_5`, `2_6`, `3_9`, never predicted once). CNN has 0.
This part of the Day 10 framing holds.

**But CNN does not win on every class.** Across all 41 classes, CNN wins on
31 and LDA wins on 10. `2_13` (LDA F1 0.0023, CNN F1 0.4789) was the
illustrative example in the write-up. `2_12` is its mirror image
(LDA F1 0.1781, CNN F1 0.0427, LDA wins by more than 4x).

**The central finding is at the exercise-group level.** Restricted to true
active-gesture windows (excluding rest), LDA is *more* accurate than CNN on
both exercise groups:

| True group | LDA correct | CNN correct |
|---|---|---|
| rest | 81.7% | 97.8% |
| exercise_B | 40.6% | 34.6% |
| exercise_C | 63.1% | 45.1% |

CNN's higher overall exercise-group accuracy (74.0% vs. 70.4%) comes
entirely from its rest detection. On a true Exercise C window specifically,
CNN predicts "rest" 41.1% of the time, almost as often as it is correct
(45.1%).

**Conclusion:** the two models trade different, nameable failure modes
rather than one being strictly more robust. LDA keeps attempting an active
prediction but concentrates errors into a few classes its linear boundary
favors (a quarter of true `2_13` windows get called `2_12`). CNN never
fully abandons a class but defaults to "rest" on weak-signal gestures,
including true active ones. Which failure mode is worse (wrong gesture vs.
no gesture) is a product decision for a prosthetic-control application, not
a modeling one. This project documents the trade-off rather than resolving
it. The ceiling conclusion is unchanged: both models remain bounded
by the same ~0.10-0.13 macro-F1 band regardless of which failure mode they
exhibit.

Full detail: `reports/ERROR_ANALYSIS.md`.

## Inference latency

Speed does not separate the two models. Single-window CPU inference takes
about 0.025 ms for LDA (scaler + predict) and 0.165 ms for the CNN (means),
roughly 300x inside the 50 ms window step. This is a laptop-CPU best case
that excludes LDA's live feature extraction and is not an embedded-hardware
claim; see `reports/LATENCY_BENCHMARK.md` for the method and its limits.

---

# v2 modeling decisions (calibrated, 8 gestures)

Everything above is v1 and is kept as written. This section records what v2 changed and why. The full pre-test protocol is in `V2_PROTOCOL.md`; results are in `reports/V2_RESULTS.md`.

## Why the target changed

v1 plateaued at 0.10-0.13 macro-F1 for 41 classes across 12 configurations. Before building v2, a quick check on development subjects showed that fewer classes, per-subject normalisation, smoothing and gradient boosting together moved a zero-shot (no calibration) model only to about 0.40-0.44 macro-F1. So 80% was set as a target for a **calibrated** user with a **small vocabulary**, not for a new user with no recording.

## Decisions

| Decision | v1 | v2 | Reason |
|---|---|---|---|
| Classes | 41 | 8 gestures + rest | Fewer, more separable classes |
| How gestures were chosen | All of exercises B and C | Greedy backward elimination on development subjects (per-subject LDA, select on repetitions 8, 9) | Data-driven rather than a guess; disclosed as vocabulary design |
| Model | LDA, CNN | Two-stage HistGradientBoosting: rest vs active, then which gesture | Rest dominates (87% of windows); separating it from gesture identity helps both stages |
| User data | None | First k repetitions of each gesture, weight 100 | Within-person data is the one thing that moved results past 0.8 |
| Smoothing | None | Causal moving average over 5 windows | Small gain; adds up to 200 ms delay |
| Evaluation | Subject holdout | Same-person later repetitions (2, 5, 10) after calibration; development 24 subjects, test 3 subjects | Matches how a prosthesis would be fitted |
| Metrics | Accuracy, macro-F1 | End-to-end macro-F1 and balanced accuracy, plus gesture-only accuracy and macro-F1 | Accuracy is 87%+ for a model that never predicts a gesture |

## Why gradient boosting and not the CNN here

On same-person data (7-class set) boosting reached 0.75-0.77 macro-F1 against 0.66-0.67 for LDA. No CNN was trained for the v2 results above: the analysis machine had no PyTorch. A CNN rung (pre-train on other people, fine-tune on calibration data) has since been set up and pre-registered in `V2_PROTOCOL.md`; it has not been run, and nothing in this repo supports a claim that it would do better.

## Leakage controls

- Rest windows inherit the repetition of the preceding movement (forward fill, then back fill per subject and exercise), so no repetition straddles the calibration/evaluation boundary.
- Early stopping was turned off for boosting. The default holds out a random slice of training windows, and overlapping windows would leak across it.
- The test split cannot be loaded without `allow_test=True`, and the test script refuses to run twice without `--force`.
- The 3 v1 holdout subjects were moved into development because v1 had already analysed their errors in detail.

## Tried and dropped

- Electrode-shift augmentation (rolling the 8 ring channels): gesture accuracy 0.810 versus 0.842 without it at k = 3. DB1 has no real electrode shift to protect against.
- Per-subject normalisation, log features: no gain without calibration.
- Stage-1 smoothing, threshold sweeps: no gain.
- An a priori functional vocabulary of 6 gestures: worse than the data-selected 8 at k = 3 (0.771 versus 0.842 gesture accuracy).

## Result and what it says

On the final test subjects at k = 5: gesture accuracy 0.896, balanced accuracy 0.806, end-to-end macro-F1 0.755; without calibration macro-F1 0.381. Development (24 subjects) gave 0.795 end-to-end macro-F1 at k = 5, so the test result is 0.04 lower; this cannot be separated into optimism from development choices versus a small test sample. The remaining error is mostly rest windows predicted as gestures (about 2.9% far from label changes), which costs precision on every gesture class because rest is so abundant.

## Limits

100 Hz smoothed envelope data; intact-limbed subjects; 3 test subjects; vocabulary selected to be separable; calibration time (about 5.7 minutes at k = 5) is estimated from recording durations rather than measured; the gesture names are not stated until verified against the official Ninapro DB1 movement list.
