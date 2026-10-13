# Final Holdout Evaluation

Generated from `scripts/evaluate_holdout.py`'s output. This is the first and
only evaluation in the project that touches the holdout split: every
decision up to this point (feature exclusion, priors, class weighting,
learning rate, pooling strategy) was made using only train/validation/test.

## Results

| Model | Validation macro-F1 | Holdout macro-F1 | Holdout accuracy |
|---|---|---|---|
| LDA (empirical priors) | 0.1099 | 0.0623 | 0.4961 |
| CNN (lr = 3e-4) | 0.1327 (best epoch) / ~0.128 (typical) | 0.1072 | 0.5999 |

(The validation macro-F1 for LDA is filled in by hand from the record in
`MODELING.md`, the automatic lookup in `build_final_results_table`
printed "N/A" because `reports/lda_baseline_results.json` nests its result
under a priors-variant key rather than a flat top-level `macro_f1`. Worth
fixing `get_first_present`'s candidate keys once the real key name is
confirmed, but not blocking on it here.)

## Band check

The modeling investigation found 12 independent configurations
(6 classical + 6 CNN variants) all converging to a ~0.10-0.13 macro-F1
band. On holdout:

- **CNN: 0.1072, inside the band**, at its low edge. A ~17-19% relative
  drop from its own validation estimate (best-epoch or typical), which is
  a real but modest dip.
- **LDA: 0.0623, clearly below the band.** A ~43% relative drop from its
  own validation estimate (0.1099), more than double CNN's relative
  drop. This is the one holdout number that does not just confirm the
  earlier investigation outright. It reopens the question of whether
  model choice is fully irrelevant to *robustness*, even if it does not
  change the *ceiling*.

## Per-class behavior: two different failure modes, not just two different scores

The aggregate macro-F1 gap undersells how differently these two models
fail. Looking at the full per-class classification report for each:

- **LDA has completely stopped predicting several classes on holdout.**
  `2_3`, `2_5`, `2_6`, and `3_9` all show precision = 0 *and* recall = 0,
  not rarely predicted, but never predicted once across all 206,796
  holdout windows. A linear decision boundary fit on 18 training subjects
  is putting these classes' entire holdout-subject feature distribution on
  the wrong side of the hyperplane.
- **CNN never fully collapses on any class.** Even its weakest classes
  (e.g. `3_11`: precision 0.013, recall 0.004) remain nonzero. Its
  decision surface is flexible enough to keep some region for every
  class, even under subject shift.
- **The sharpest single illustration is class `2_13`.** LDA: precision
  0.400, recall 0.0012, it predicts this class on essentially none of
  its ~1,700 true holdout windows, though the handful of guesses it does
  make are often right. CNN: precision 0.699, recall 0.364, F1 0.479,
  one of the best performing classes in the entire holdout run, for
  either model. Same class, same holdout subjects, opposite outcome.

This is a better supported explanation for the drop-size asymmetry above
than "holdout is simply noisier" (see next section), shared noise alone
does not explain *selective total collapse* on specific classes while
others are barely touched.

## Subject pattern check

Holdout contains exactly 3 subjects (4, 13, 18), fixed by
`group_sizes = (18,3,3,3)`, so neither subject 23 (weakest) nor
subject 16 (strongest) is in holdout at all, they are both in the
18-subject training group. The literal pattern cannot be replicated here.

| Subject | LDA macro-F1 | CNN macro-F1 |
|---|---|---|
| 4 | 0.0420 | 0.0627 |
| 13 | 0.0569 | 0.0765 |
| 18 | 0.0752 | 0.1685 |

What *does* carry over is the magnitude of subject-to-subject spread: CNN
ranges 0.0627 to 0.1685 across its 3 holdout subjects (2.7x), LDA ranges
0.042 to 0.0752 (1.8x). Both are in the same ballpark as the spread
reported across, even though these are different individual
subjects. The subject effect looks like a property of the dataset/task,
not of the specific 23-vs-16 pairing.

One caveat that applies to every claim in this section: **n = 3 is a thin
sample.** Any holdout-level conclusion is really a statement about 3
people, not 27. A different random split could plausibly have landed on
3 easier or harder subjects and shifted both models' numbers by a
comparable margin to the gap being discussed here.

## A documented confound, and what it does and does not explain

`MANIFEST_SCOPE_SPLIT.md` flagged, months before either model existed,
that holdout has the highest rest-anomaly rate of any split (12.94%, vs.
validation's 4.06%) and called this a forward-looking confound for
exactly this kind of comparison. A holdout dip for *both* models is the
anticipated story, and both models did dip. What that confound does not
obviously explain is why LDA's dip was so much larger than CNN's,
uniform extra noise across subjects should hit both models in rough
proportion, not blow a 2x hole specifically in LDA's recall on a handful
of classes.

## Interpretation

Holdout confirms the central conclusion but adds a real nuance to
it. The *ceiling* conclusion holds: even the better-performing model here
(CNN, 0.1072) sits inside the same ~0.10-0.13 band established across 12
configurations, on data that influenced zero modeling decisions. The task
definition, 41 fine-grained classes resolved from a 200ms, 10-channel
window, remains the dominant limiting factor, and nothing in this
holdout run contradicts that.

What holdout adds is a *robustness* finding that the validation-stage
comparison could not see, because validation-stage "comparable performance"
was itself built on subjects the model search had already, indirectly,
been tuned against (every modeling decision was judged against the same
fixed validation subjects). LDA's linear, shared-covariance decision
boundary is more brittle under a true subject-distribution shift
than the CNN's learned representation: it does not just get *worse* on new
subjects, it abandons several classes outright. The CNN degrades more
gracefully, still far from good, but it keeps trying on every class
rather than giving up on some of them.

So, model choice does not move the ceiling, but it does appear to affect
how a model fails when it hits that ceiling on genuinely unseen subjects.
For a prosthetic-control use case specifically, "degrades gracefully
across all gestures" is a materially different (and more usable) failure
mode than "silently refuses to ever predict a subset of gestures," even
at matched aggregate macro-F1, which is itself a reason to prefer the
CNN going forward independent of the small validation stage score
difference.

The appropriately sized caveat: this rests on 3 holdout subjects and one
documented split-level confound (anomaly rate). It is suggestive, not
proof, that model family affects robustness under subject shift. It
would take a resplit-and-repeat (different random holdout groups) to
turn this from a plausible story into a confirmed one, which is out of
scope for this project's timeline but worth naming as a limitation in
the final writeup.

## Candidates for error analysis

- `2_3`, `2_5`, `2_6`, `3_9`, LDA's total blind spots. Worth checking
  whether CNN is also weak here (shared task difficulty) or whether this
  is specifically an LDA failure (model-family-specific blind spot).
- `2_13`, the sharpest LDA-vs-CNN divergence of any class. A good
  single-class deep dive: what does this gesture's raw EMG/feature
  signature look like and why would a linear boundary miss it entirely
  while a CNN recovers it well?
- Exercise level confusion (see `reports/figures/holdout_confusion_*_exercise.png`),
  worth checking whether errors concentrate as rest-vs-active confusion
  or within exercise confusion between similar gestures.