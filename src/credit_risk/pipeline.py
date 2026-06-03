"""Learner declaration.

Owns: the function that builds and returns the unfit learner -- a
``SkrubLearner`` produced from a skrub DataOps graph. The German
Credit task is an IID flat table, so the graph is the canonical
flat-table shape: root on the data-directory source, load the frame,
mark features as X and ``target`` as y, then apply a tabular pipeline
with a gradient-boosted classifier at the tail.

Fitting, evaluation, and persistence happen elsewhere. See
``build-ml-pipeline`` for the declarative mechanics.
"""

from __future__ import annotations

from pathlib import Path

import skrub
from sklearn.ensemble import HistGradientBoostingClassifier

from credit_risk.data import TARGET_COL, load_raw


def build_learner(data_dir_preview: str | Path | None = None):
    """Return the unfit learner for the experiment scripts to consume.

    The graph is rooted on a ``skrub.var("data_dir")`` source so it can
    be bound at fit / cross-validate time via
    ``skore.evaluate(..., data={"data_dir": ...})``. No cross-row
    feature steps exist (every column is a per-row attribute), so the X
    marker sits directly on the loaded source frame.

    ``skrub.tabular_pipeline`` supplies the default tabular
    preprocessing (encoding of the categorical columns, imputation,
    scaling) around the classifier, so the baseline introduces no
    manual feature engineering.

    Parameters
    ----------
    data_dir_preview : str or pathlib.Path or None, optional
        Preview value for the source-bound ``skrub.var("data_dir")``
        root. Pass an absolute path (e.g. ``PROJECT_ROOT / "data"``)
        when iterating interactively so ``learner.skb.preview()`` works.
        Leave as ``None`` for fit / cross-validate runs -- the env-dict
        passed to ``skore.evaluate(..., data={"data_dir": ...})``
        supplies the binding regardless.

    Returns
    -------
    skrub.SkrubLearner
        The unfit learner. Fits via an environment dict keyed
        ``"data_dir"``, not via sklearn-style ``fit(X, y)``.
    """
    data_dir = (
        skrub.var("data_dir", value=str(data_dir_preview))
        if data_dir_preview is not None
        else skrub.var("data_dir")
    )

    # Layer 1 + 2: load the frame, then mark X / y on the source frame.
    # No cross-row feature steps -> the marker sits here.
    data = data_dir.skb.apply_func(load_raw)
    X = data.drop(columns=[TARGET_COL]).skb.mark_as_X()
    y = data[TARGET_COL].skb.mark_as_y()

    # Layer 3: default tabular preprocessing + gradient-boosted
    # classifier at the tail.
    estimator = skrub.tabular_pipeline(HistGradientBoostingClassifier(random_state=0))
    predictions = X.skb.apply(estimator, y=y)
    return predictions.skb.make_learner()
