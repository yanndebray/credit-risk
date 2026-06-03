"""Data loading and X-marker wiring.

Owns: how raw data is materialized into ``(X, y)``, and how structural
metadata is attached at the X marker. The German Credit data is an IID
flat table (1000 rows, no group or time structure), so there is no
``split_kwargs`` to wire here -- the stratified cross-validator in
``evaluate.py`` is fed the target directly.

Pipeline mechanics live in ``build-ml-pipeline``.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

#: Name of the label column in ``german_credit.csv``.
TARGET_COL = "target"

#: Default filename of the dataset inside the data directory.
DATA_FILENAME = "german_credit.csv"


def load_raw(data_dir: str | Path) -> pd.DataFrame:
    """Load the raw German Credit table from a data directory.

    Pure function of a single source identifier (the data directory),
    so it can serve as the first ``.skb.apply_func`` of the DataOps
    graph and be re-bound at predict time.

    Parameters
    ----------
    data_dir : str or pathlib.Path
        Directory containing ``german_credit.csv``.

    Returns
    -------
    pandas.DataFrame of shape (n_samples, 6)
        The raw table including the ``target`` column.
    """
    return pd.read_csv(Path(data_dir) / DATA_FILENAME)


def load_dataset(data_dir: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    """Return ``(X, y)`` materialized from the data directory.

    Convenience for interactive use and smoke tests; the production
    fit / cross-validate path binds the source via ``data=`` in
    ``skore.evaluate`` instead.

    Parameters
    ----------
    data_dir : str or pathlib.Path
        Directory containing ``german_credit.csv``.

    Returns
    -------
    X : pandas.DataFrame of shape (n_samples, 5)
        Feature columns (``target`` removed).
    y : pandas.Series of shape (n_samples,)
        The ``target`` label (``good`` / ``bad``).
    """
    frame = load_raw(data_dir)
    X = frame.drop(columns=[TARGET_COL])
    y = frame[TARGET_COL]
    return X, y
