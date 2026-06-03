# Credit Risk — an agentic ML demo with probabl skills

Predict whether a German Credit loan applicant is a **good** or **bad**
credit risk — built end to end by an AI coding agent driving the
[**probabl-ai/skills**](https://probabl.ai/skills) methodology pack,
with every result pushed to [**Skore Hub**](https://skore.probabl.ai).

The point of this repo is **not** the model (a one-line tabular
baseline). It's the *process*: an agent that builds, evaluates, tests,
audits, and journals an experiment with the same rigor a
scikit-learn maintainer would enforce by hand — because the rigor
lives in the skills, not in the prompt.

> 🎬 **[Watch the AI replay →](https://yanndebray.github.io/credit-risk/replay/)**
> Step through the full agent session that produced this repo, prompt
> by prompt.

---

## The story

It started with three prompts:

1. **"get this dataset"** — the agent downloaded
   `german_credit.csv` (1000 rows, 5 features, binary `good`/`bad`
   target, imbalanced ~70/30) into `data/`.
2. **"install the skills at probabl.ai/skills"** — the agent ran
   `npx skills add github.com/probabl-ai/skills`, installing 13
   skills into `.agents/skills/`.
3. **"build a credit-risk classifier, start with a baseline"** — and
   the methodology took over.

From that last prompt, the agent did **not** just write a notebook.
It followed the skills' operating contract, gate by gate.

### What the skills enforced

| Skill | What it did here |
|---|---|
| [`organize-ml-workspace`](https://github.com/probabl-ai/skills/blob/main/skills/organize-ml-workspace/SKILL.md) | Scaffolded a `src/` package layout: `data.py`, `pipeline.py`, `evaluate.py`, plus `journal/`, `experiments/`, `tests/`, `audit/`, `overview/`. |
| [`python-env-manager`](https://github.com/probabl-ai/skills/blob/main/skills/python-env-manager/SKILL.md) | Detected & bootstrapped **uv**; installed the Tier-1 stack (`scikit-learn`, `skrub`, `skore[hub,jupyter]`, `pandas`) plus `dev` + `agent` dependency groups. |
| [`data-science-python-stack`](https://github.com/probabl-ai/skills/blob/main/skills/data-science-python-stack/SKILL.md) | Picked one library per job — no xgboost, no mlflow-for-tracking. |
| [`iterate-ml-experiment`](https://github.com/probabl-ai/skills/blob/main/skills/iterate-ml-experiment/SKILL.md) | Wrote a **design note first** (`journal/01_baseline.md`) and required explicit approval before any experiment code was written. |
| [`build-ml-pipeline`](https://github.com/probabl-ai/skills/blob/main/skills/build-ml-pipeline/SKILL.md) | Declared the pipeline as a **skrub DataOps graph** (`skrub.tabular_pipeline` + `HistGradientBoostingClassifier`), marking `X`/`y` correctly. |
| [`evaluate-ml-pipeline`](https://github.com/probabl-ai/skills/blob/main/skills/evaluate-ml-pipeline/SKILL.md) | **Corrected the plan**: caught that `StratifiedKFold` would compress fold variance and give over-confident error bars — even under imbalance — and steered to plain `RepeatedKFold` (5×3). |
| [`smoke-test-ml-pipeline`](https://github.com/probabl-ai/skills/blob/main/skills/smoke-test-ml-pipeline/SKILL.md) | Wrote a structural pytest that fits on a train slice and predicts on a *disjoint* slice, asserting one prediction per row. |
| [`python-api`](https://github.com/probabl-ai/skills/blob/main/skills/python-api/SKILL.md) | Looked up every `skrub` / `skore` / `sklearn` symbol against the **installed version** — no hallucinated signatures. |
| [`python-code-style`](https://github.com/probabl-ai/skills/blob/main/skills/python-code-style/SKILL.md) | Ran `ruff` (lint + format) + numpydoc on every file it touched. |
| [`audit-ml-pipeline`](https://github.com/probabl-ai/skills/blob/main/skills/audit-ml-pipeline/SKILL.md) | Loaded the Skore report **read-only** and streamed a markdown digest of metrics + automated checks. |

The agent only wrote experiment code **after** the design note was
approved, and only marked the experiment `done` **after** the smoke
test passed and the outcome was journaled.

---

## The result

A default skrub `tabular_pipeline`, evaluated under `RepeatedKFold`
(5 folds × 3 repeats = 15 fits):

| Metric | Value |
|---|---|
| **ROC-AUC** | **0.723 ± 0.037** |
| Accuracy | 0.719 ± 0.040 |
| Recall (`bad`) | 0.454 — the costly class is caught < half the time |
| Recall (`good`) | 0.834 |
| Brier score | 0.198 |
| Log loss | 0.629 |

Skore's **automated checks** flagged four issues worth a second
look: inconsistent performance across splits (SKD003), potential
overfitting (SKD001), barely beating the dummy baseline (SKD009),
and slower than baseline (SKD010). These become the backlog for the
next iteration (lift `bad` recall via class weights / cost-sensitive
thresholds; regularize to address overfitting).

---

## Pushed to Skore Hub

Every report lands on [skore.probabl.ai](https://skore.probabl.ai),
under the `debray.yann-1/credit-risk` workspace — a shareable,
reviewable artifact, not a screenshot pasted into Slack.

### The cross-validation list view

The `01_baseline` SkrubLearner with its headline metrics
(ROC-AUC 0.72 ± 0.04, RepeatedKFold) and a parallel-coordinates
view of fit time / predict time / ROC-AUC / log-loss.

![Skore Hub — cross-validations list view](img/skore-hub-1.png)

### The detailed report

Drilling into `01_baseline`: the **Split selector** shows all 15
RepeatedKFold train/test splits across the 3 repetitions, and the
**Table report** surfaces the German Credit features themselves —
distributions, stats, and associations.

![Skore Hub — detailed cross-validation report](img/skore-hub-2.png)

---

## Repository layout

```
credit/
├── data/                      # german_credit.csv + README
├── src/credit_risk/
│   ├── data.py                # loader + TARGET_COL
│   ├── pipeline.py            # skrub DataOps graph (build_learner)
│   └── evaluate.py            # RepeatedKFold splitter
├── experiments/01_baseline.py # run + push report to Skore Hub
├── tests/smoke/               # structural smoke test (pytest)
├── audit/01_baseline.py       # read-only report audit (# %% cells)
├── journal/
│   ├── JOURNAL.md             # experiment index + backlog
│   └── 01_baseline.md         # the approved design note
├── overview/summary.md        # narrative digest across experiments
├── img/                       # Skore Hub screenshots
└── .agents/skills/            # the 13 probabl skills
```

---

## Reproduce it

```bash
# 1. install the environment (uv)
uv sync --all-groups

# 2. run the smoke test (structural correctness, no hub needed)
uv run pytest tests/

# 3. run the baseline experiment (pushes the report to Skore Hub)
uv run python experiments/01_baseline.py
```

> Step 3 calls `skore.login(mode="hub")` and pushes to the
> `debray.yann-1/credit-risk` workspace. To run it against your own
> Skore Hub workspace, edit the `skore.Project(...)` line in
> `experiments/01_baseline.py`. To run fully offline, switch the
> project to `mode="local"` (reports persist under `reports/`).

---

## Why this matters

AI assistants ship scikit-learn pipelines in seconds. The bottleneck
isn't speed — it's *trust*. The
[probabl skills](https://probabl.ai/skills) put the maintainers'
methodology in the loop by default: pitfall warnings before training,
task-appropriate metrics, fold-level diagnostics, and a report the
team can actually review. This repo is one small, honest example of
that loop running end to end.

*Built with [probabl-ai/skills](https://github.com/probabl-ai/skills)
· reports on [Skore Hub](https://skore.probabl.ai) · BSD-3-Clause.*
