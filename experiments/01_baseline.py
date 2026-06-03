# %% [markdown]
# # Experiment 01 -- Baseline (German Credit good/bad risk)
#
# **Goal:** establish a leakage-free reference score for a default
# skrub tabular pipeline on the German Credit features.
# **Result:** filled in after the run (see `journal/01_baseline.md`).

# %%
import skore

from credit_risk import PROJECT_ROOT
from credit_risk.evaluate import splitter
from credit_risk.pipeline import build_learner

# %% [markdown]
# ## Paths
#
# `PROJECT_ROOT` resolves from the package `__init__.py`, independent
# of the current working directory. The same absolute path is passed
# both as the pipeline preview and via `data=` to `skore.evaluate`.

# %%
DATA_DIR = PROJECT_ROOT / "data"

# %% [markdown]
# ## Project (hub mode)
#
# Reports persist on Skore Hub under the `credit-risk` workspace.
# `login` is interactive on first run, cached after.

# %%
skore.login(mode="hub")
project = skore.Project("debray.yann-1/credit-risk", mode="hub")

# %% [markdown]
# ## Learner
#
# `data_dir_preview=DATA_DIR` makes `learner.skb.preview()` work
# interactively; it does not affect what `evaluate` fits on (that
# comes from `data=` below).

# %%
learner = build_learner(data_dir_preview=DATA_DIR)

# %% [markdown]
# ## Evaluate
#
# `SkrubLearner.fit` takes a single environment dict (not `fit(X, y)`),
# so bindings pass via `data={"data_dir": ...}`. The cross-validator
# is imported from `credit_risk.evaluate` (RepeatedKFold, 5x3).

# %%
report = skore.evaluate(
    learner,
    data={"data_dir": str(DATA_DIR)},
    splitter=splitter,
)
report

# %% [markdown]
# ## Persist
#
# Key = file stem. Reusing this key in a future run overwrites the
# stored report -- fork into a new experiment file to keep both.

# %%
project.put("01_baseline", report)
