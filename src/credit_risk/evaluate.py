"""Inputs to ``skore.evaluate``.

This module is strictly limited to the objects consumed by
``skore.evaluate(...)`` in the experiment scripts: the cross-validator
``splitter``. It must NOT call ``skore.evaluate``, open a
``skore.Project``, or persist anything.

Splitter choice: the German Credit data is IID (no group key, no
temporal ordering), so the structural metadata at the X marker is
empty. Per the evaluation methodology the correct family for "no
``split_kwargs``" is plain ``KFold``. With only 1000 rows the
per-fold validation set is small (~200 rows) and noisy, so
``RepeatedKFold`` is used to average that variance into an honest
error bar. Stratified variants are deliberately avoided -- even under
the 70/30 class imbalance they compress across-fold variance and
yield over-confident error bars.
"""

from __future__ import annotations

from sklearn.model_selection import RepeatedKFold

#: Cross-validator for ``skore.evaluate(..., splitter=splitter)``.
#: 5 folds x 3 repeats = 15 fits; ``random_state`` fixed for
#: reproducibility.
splitter = RepeatedKFold(n_splits=5, n_repeats=3, random_state=0)
