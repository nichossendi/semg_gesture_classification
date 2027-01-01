# Day 11 -- Error Analysis

Generated from `scripts/error_analysis.py`'s output against the Day 10 holdout
run. No model was re-trained or re-evaluated here -- this is pure analysis
over the confusion matrices and classification reports `evaluate_holdout.py`
already produced, aimed at answering what the aggregate macro-F1 numbers
couldn't: not just *that* LDA and CNN differ on holdout, but *how* they fail
differently, and whether "CNN generalizes better" (the headline framing in
`HOLDOUT_RESULTS.md`) survives a closer look.

It doesn't, not cleanly. The short version: LDA and CNN trade one failure
mode for another rather than one simply being more robust than the other.

## 1. Collapsed classes

| | Collapsed (recall == 0) | Count |
|---|---|---|
| LDA | `2_3`, `2_5`, `2_6`, `3_9` | 4 / 41 |
| CNN | none | 0 / 41 |

Zero overlap: every one of LDA's blind spots is a class CNN still predicts
*something* on, even if rarely. This part of the Day 10 framing holds up --
LDA fully abandons classes, CNN never does.

## 2. Per-class F1: CNN wins more often, but not everywhere

Across all 41 classes, **CNN wins on 31, LDA wins on 10.** The widest
margins each direction:

| Class | LDA F1 | CNN F1 | Gap (CNN - LDA) |
|---|---|---|---|
| `2_13` | 0.0023 | 0.4789 | +0.4766 |
| `3_23` | 0.0023 | 0.2661 | +0.2638 |
| `3_22` | 0.0034 | 0.2049 | +0.2015 |
| `2_17` | 0.0265 | 0.2062 | +0.1798 |
| `3_18` | 0.0529 | 0.1462 | +0.0933 |
| ... | | | |
| `2_8` | 0.1131 | 0.1036 | -0.0095 |
| `3_13` | 0.0429 | 0.0172 | -0.0257 |
| `2_2` | 0.0385 | 0.0083 | -0.0302 |
| `3_15` | 0.0709 | 0.0369 | -0.0339 |
| `2_14` | 0.2062 | 0.1687 | -0.0375 |
| `3_11` | 0.0442 | 0.0057 | -0.0384 |
| `2_12` | 0.1781 | 0.0427 | **-0.1354** |

`2_12` is the mirror image of `2_13`: LDA F1 more than 4x CNN's. The "CNN
generalizes better" framing from Day 10 was built on `2_13` as the
illustrative example -- it's real, but it's the single most extreme case in
either direction, not representative of the other 40 classes.

## 3. Confusion direction: two different failure mechanisms

For the flagged classes, what each model predicts *instead* of the true
label:

| True class | LDA's top wrong answer | CNN's top wrong answer |
|---|---|---|
| `2_13` | `2_12` (25.3%) | `2_16` (9.5%), no dominant answer |
| `2_3` | `2_11` (31.0%) | `rest` (27.1%) |
| `2_5` | `rest` (21.3%) | `rest` (**39.6%**) |
| `2_6` | `3_13` (24.3%) | `rest` (**32.0%**) |
| `3_9` | `rest` (29.3%) | `rest` (**57.6%**) |

Two distinct mechanisms emerge:

- **LDA has "attractor" classes.** For `2_13`, a full quarter of its errors
  land specifically on `2_12` -- one of LDA's strongest classes (F1 0.178).
  For `2_3` and `2_6`, LDA's top wrong answer is another active class
  (`2_11` and `3_13`), not rest. LDA's linear boundary appears to pull
  several genuinely different gestures toward a small number of classes it's
  confident about, rather than spreading errors evenly. (For `2_5` and
  `3_9`, LDA's top wrong answer is rest, at 21.3% and 29.3%.)
- **CNN defaults to rest.** On four of the five flagged classes (`2_3`,
  `2_5`, `2_6`, `3_9`) CNN's dominant wrong answer is "rest": 27.1%, 39.6%,
  32.0% and 57.6%. Where LDA also says rest (`2_5`, `3_9`), CNN's share is
  larger (39.6% vs. 21.3%, and 57.6% vs. 29.3%), and the largest is on `3_9`.
  CNN doesn't have LDA's complete-abandonment problem, but its primary
  alternative failure is specifically collapsing a weak-signal active
  gesture into "no gesture."
- **The two models name different wrong answers on three of the five
  classes** (`2_13`: `2_12` vs. `2_16`; `2_3`: `2_11` vs. `rest`; `2_6`:
  `3_13` vs. `rest`). Different models landing on different near-misses,
  rather than converging on the same one, is consistent with a weak or
  ambiguous signal for these gestures, though this table alone cannot
  establish that.

## 4. Exercise-level error direction -- the finding that complicates Day 10's framing

Collapsing to {rest, exercise_B, exercise_C} and looking at accuracy
*within each true group*, not the pooled average:

| True group | LDA correct | CNN correct |
|---|---|---|
| rest | 81.7% | **97.8%** |
| exercise_B | **40.6%** | 34.6% |
| exercise_C | **63.1%** | 45.1% |
| **Overall** | 70.4% | **74.0%** |

CNN's higher *overall* exercise-group accuracy is carried entirely by its
rest detection. On the windows that actually matter for a prosthetic-control
use case -- the active gestures -- **LDA is more accurate at the group level
on both exercise B and exercise C.** The starkest line: when the true class
is an Exercise C gesture, CNN calls it "rest" 41.1% of the time, almost as
often as it gets it right (45.1%). LDA's rest-leakage on true Exercise C is
less than half that (20.1%).

This is the section 3 pattern restated at the aggregate level: CNN's
"graceful degradation" is specifically a bias toward predicting rest, and
that bias actively hurts it on true active-gesture windows relative to LDA,
even though LDA's own failure mode (abandoning specific classes, routing
them into a few attractor classes) is also bad in its own way.

## Interpretation

The Day 10 write-up's framing -- CNN degrades gracefully, LDA collapses, so
CNN is the more robust choice -- is half right and needs qualifying. It's
right that LDA fully gives up on 4 classes and CNN never does. It's wrong,
or at least incomplete, as a general statement about which model handles
holdout subjects better: restricted to active-gesture windows specifically,
LDA has higher exercise-group accuracy than CNN on both B (40.6% vs. 34.6%)
and C (63.1% vs. 45.1%). CNN's overall edge in exercise-group accuracy
(74.0% vs. 70.4%) exists only because rest is ~59% of the data and CNN's
rest recall (97.8%) is far above LDA's (81.7%) -- a large win on the easy,
dominant class masking a real loss on the two classes that are actually hard
and actually matter.

The two models fail in genuinely different, nameable ways rather than one
being strictly more robust:

- **LDA** keeps attempting an active-gesture prediction even when wrong,
  but concentrates its errors into a handful of "attractor" classes its
  linear boundary favors (clearest example: a quarter of true `2_13`
  windows get called `2_12`).
- **CNN** never fully abandons a class, but its primary failure mode on
  weak-signal gestures is specifically defaulting to "rest" -- including,
  critically, on nearly half of genuinely active Exercise C windows.

Which failure mode is worse depends on what the system is for. For a
prosthetic-control application specifically, "detected the wrong gesture"
(LDA's typical error) and "detected nothing, no motion" (CNN's typical
error on hard classes) are not equivalent costs -- a device that silently
does nothing when the user is actively trying to grasp something is
arguably a worse failure than one that performs an unintended motion,
though a strong case the other way (an unintended motion can be dangerous;
no motion is at least safe) is equally defensible. That's a product
decision, not a modeling one, and this project doesn't need to resolve it
to be honest about what the holdout run actually shows: **model choice
here is a choice between two different error profiles, not a choice of
"better" and "worse."**

This refines, rather than overturns, the ceiling conclusion from Day 9-10:
both models are still bounded by the same ~0.10-0.13 macro-F1 band, and nothing
here suggests a different model family would escape it. What Day 11 adds is
that *how* a model fails inside that ceiling is itself a real, measurable,
and decision-relevant property -- not a footnote to the macro-F1 comparison.

The same caveats from Day 10 still apply: this is 3 holdout subjects, and
the holdout group has the highest anomaly rate of the four 3-subject groups
(12.94%, per `config.yaml`; the groups range from 6.40% to 12.94%, see
`MODELING.md`). That could plausibly interact with CNN's rest-bias in ways
this analysis can't separate out with such a small subject sample.

## Inference latency

Speed does not separate the two models: both run a single window in under
0.2 ms on CPU, roughly 300x inside the 50 ms window step. See
`LATENCY_BENCHMARK.md` for the numbers and the limits of that measurement.

## Related reports

- `MODELING.md`, "Error analysis" section: the short version of the
  exercise-level finding above, placed in the modeling decision log.
- `HOLDOUT_RESULTS.md`: the holdout numbers this analysis is built on.
- `per_subject_holdout.md`: macro-F1 for each of the three holdout subjects
  (generated by `scripts/per_subject_holdout.py`).
- If error cost (false-rest vs. wrong-gesture) ever becomes a real design
  question for this project, it would need labeling with an actual cost
  matrix -- out of scope here, but worth flagging as a natural next
  question raised by this analysis rather than answered by it.
