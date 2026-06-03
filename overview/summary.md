# SUMMARY

<!--
Project-level narrative digest. Read at the top of every session by
`iterate-ml-experiment`. Owned by `iterate-ml-experiment` § 4.
-->

## Project narrative

The project predicts whether a German Credit loan applicant is a
**good** or **bad** credit risk from 5 application-time features
(`checking_status`, `credit_amount`, `duration`, `personal_status`,
`other_payment_plans`). The dataset is small (1000 rows) and
imbalanced (~70% good / 30% bad). The costly error is approving a bad
risk, so per-class recall on `bad` matters more than headline
accuracy.

So far one experiment has run: a default skrub `tabular_pipeline`
baseline (HistGradientBoostingClassifier) evaluated under
`RepeatedKFold` (5 folds x 3 repeats). It establishes a leakage-free
reference point but is not yet tuned for the imbalance.

## Cross-experiment metrics

| Experiment | Headline | Notes |
|---|---|---|
| 01_baseline | ROC-AUC 0.723 +/- 0.037 | Accuracy 0.719; recall_bad 0.454; recall_good 0.834; Brier 0.198 |

## Per-experiment status

### 01_baseline -- done

- **Headline:** ROC-AUC 0.723 +/- 0.037; Accuracy 0.719 +/- 0.040
  (RepeatedKFold 5x3 = 15 folds). The costly `bad` class is caught
  less than half the time (recall 0.454) while `good` recall is 0.834.
- **Implication:** The default pipeline ranks only moderately and
  under-catches bad risks, as expected with no imbalance handling.
  skore's automated checks flag inconsistent performance across splits
  (SKD003), potential overfitting (SKD001), and that the model barely
  beats its dummy baseline (SKD009). Next levers: class weights /
  cost-sensitive thresholds for `bad` recall, and regularization for
  the overfitting. Report on Skore Hub:
  `debray.yann-1/credit-risk` (cross-validation 25308).
