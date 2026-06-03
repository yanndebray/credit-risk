# %% [markdown]
# # Audit: experiments/01_baseline.py
#
# Read-only narrative of this experiment's skore report. The agent
# executes this file via the bundled in-process runner and reads the
# resulting markdown digest from stdout.
#
# **Hard rule:** this file MUST NOT call `skore.evaluate(...)` or
# `project.put(...)`. Only `project.summarize()`, `project.get(id)`,
# and `report.*` accessors are allowed.

# %%
import skore

from credit_risk import PROJECT_ROOT  # noqa: F401

# %% [markdown]
# ## Open the project
#
# Same hub Project init as `experiments/01_baseline.py` -- login
# first, then open the project under the `debray.yann-1` workspace.

# %%
skore.login(mode="hub")
project = skore.Project("debray.yann-1/credit-risk", mode="hub")
project

# %% [markdown]
# ## List the available reports

# %%
summary = project.summarize()
summary

# %% [markdown]
# ## Load the report
#
# The experiment's `put()` printed a URL ending `/cross-validations/25308`,
# so the report id is `skore:report:cross-validation:25308`
# (URL segment plural -> id singular).

# %%
REPORT_ID = "skore:report:cross-validation:25308"

report = project.get(REPORT_ID)
report

# %% [markdown]
# ## Checks summary
#
# Each row carries a `code`, a `severity` (`passed` / `issue` / `tip`),
# and a `documentation_url` -- the actionable mitigation.

# %%
report.checks.summarize().frame()

# %% [markdown]
# ## Metrics summary
#
# Task-appropriate defaults for binary classification: accuracy,
# precision, recall, F1, ROC-AUC, log-loss, plus fit/predict timings.
# CrossValidationReport reports mean +/- std across folds.

# %%
report.metrics.summarize().frame()

# %% [markdown]
# ## End of audit
