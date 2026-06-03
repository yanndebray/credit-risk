# JOURNAL

<!--
Durable index of every experiment in this workspace. Three sections,
in order: Status, History, Backlog. Owner: `iterate-ml-experiment`.
Pair each `journal/NN_short_name.md` with `experiments/NN_short_name.py`.
-->

## Status

- **Project / dataset:** `german-credit` -- binary credit-risk classification (1000 rows, target good/bad ~70/30).
- **Goal:** Predict whether a loan applicant is a good or bad credit risk, with an honest cross-validated estimate of ranking quality (ROC-AUC) as the headline.
- **Last experiment:** 01_baseline -- done
- **Last result:** ROC-AUC 0.723 +/- 0.037 (RepeatedKFold 5x3)

- **Workspace decisions** (immutable unless the user pivots):
  - tabular library: pandas -- recorded: 2026-06-03
  - env manager: uv -- recorded: 2026-06-03
  - agent feature: installed -- recorded: 2026-06-03
  - optional features: none -- recorded: 2026-06-03
  - package name (`src/<pkg>/`): credit_risk -- recorded: 2026-06-03
  - skore mode: hub -- recorded: 2026-06-03
  - skore hub workspace: debray.yann-1 -- recorded: 2026-06-03
  - CV splitter family: <pending -- decided by evaluate-ml-pipeline at G-CV-SPLITTER>

## History

<!-- One row per experiment, chronological, newest at the bottom. -->

| Stem | Intent (one line) | Status | Headline result | Design note |
|---|---|---|---|---|
| `01_baseline` | skrub tabular_pipeline on raw features | done | ROC-AUC 0.723 +/- 0.037 | [design note](01_baseline.md) |

## Backlog

<!-- Indexed table of ideas not yet committed to a design note. -->

| # | Item | Source |
|---|---|---|
| B1 | Lift `bad`-class recall via class weights / cost-sensitive threshold (baseline recall_bad = 0.45) | `my-pick:01_baseline` |
| B2 | Address overfitting + cross-split inconsistency (SKD001, SKD003) via regularization / simpler estimator | `my-pick:01_baseline` |
| B3 | Mine the 01_baseline audit checks (SKD001/003/009/010) into concrete mitigations | `skore:01_baseline` |
