# 01_baseline

<!--
Design note for `experiments/01_baseline.py`. Same stem, 1:1 with the
script. Owner: `iterate-ml-experiment`. Lifecycle:
planned -> approved -> done | abandoned.
-->

## Question / hypothesis

Can a default skrub tabular pipeline separate good from bad credit
risks on the German Credit features well enough to serve as the
reference point all later experiments are measured against?

## Motivation

- **Sourcing strategy:** bootstrap (forced baseline -- no sourcing menu)
- **Source(s):**
  - `data/german_credit.csv` -- the dataset the user supplied; 1000
    rows, 5 features, binary `target` (good 700 / bad 300).
- **Why this matters:** Every iteration needs an honest, leakage-free
  starting number. A default tabular pipeline with proper
  cross-validation gives that floor with no hand-tuning, so future
  experiments (feature engineering, calibration, cost-sensitive
  thresholds) have something to beat.

## Method

- **Files touched:** `src/credit_risk/data.py` (loader + target
  column), `src/credit_risk/pipeline.py` (learner declaration),
  `src/credit_risk/evaluate.py` (cross-validator),
  `experiments/01_baseline.py` (run + persist report).
- **Change versus baseline:** this *is* the baseline. Declare a skrub
  DataOps graph rooted on the CSV source: load the frame, mark the 5
  feature columns as X and `target` as y, then apply
  `skrub.tabular_pipeline` with a classifier at the tail. The
  `tabular_pipeline` default handles the mixed
  categorical/numeric columns (one-hot / encoding + imputation)
  automatically, so the baseline introduces no manual feature
  engineering. Evaluate with `skore.evaluate` under repeated K-fold
  cross-validation (`RepeatedKFold`, 5 folds x 3 repeats). Headline
  metric: ROC-AUC (skore's default classification metrics will also
  surface accuracy, precision/recall, etc.).
- **Out of scope for this experiment:** manual feature engineering,
  hyperparameter tuning, class-imbalance handling (resampling /
  class weights), threshold / cost-sensitive optimization,
  probability calibration. All deferred to later iterations.

## Risks / things that could invalidate the result

- **Class imbalance (70/30)** means accuracy is a misleading
  headline; ROC-AUC and per-class recall are the honest signals.
  Note: stratified folds are *not* used -- the evaluation methodology
  avoids stratified variants because they compress across-fold
  variance and produce over-confident error bars. Repeated plain
  K-fold averages the fold noise instead.
- **Tiny dataset (1000 rows).** 5-fold CV leaves ~200 rows per
  validation fold; fold-to-fold variance will be non-trivial, so the
  headline must carry its CV standard deviation, not a point
  estimate.
- **Only 5 features**, two of them free-text-ish categoricals
  (`personal_status`, `checking_status`). The default encoder choice
  inside `tabular_pipeline` materially affects the score; this is a
  reference point, not a tuned result.
- **No leakage expected** -- all features are application-time
  attributes, none derived from the outcome. The stratified split is
  IID (no group/time structure in the data).

## Status

- **State:** done
- **Approved by user on:** 2026-06-03
- **Headline result:** ROC-AUC 0.723 +/- 0.037; Accuracy 0.719 +/- 0.040
  (RepeatedKFold 5x3 = 15 folds). Recall on the costly `bad` class is
  only 0.454 (good-class recall 0.834).
- **Implication for next iteration:** A default tabular pipeline ranks
  only moderately (AUC ~0.72) and badly under-catches bad risks
  (recall 0.45) -- expected given no imbalance handling. skore's
  automated checks flag inconsistent performance across splits
  (SKD003) and potential overfitting (SKD001), and the model barely
  beats its dummy baseline (SKD009). Next levers: class weights /
  cost-sensitive thresholding to lift `bad` recall, and regularizing
  the estimator to address overfitting.
