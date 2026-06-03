"""Smoke test for ``experiments/01_baseline.py``.

The German Credit baseline is an IID flat-table pipeline (no lags,
rolling windows, or joins-with-history), so this smoke test is a
sanity check rather than a diagnostic-by-construction cold-start
probe. It fits the learner on a train slice of the *real* ``data/``
source and predicts on a disjoint held-out slice, asserting:

- HARD: one prediction per held-out row (catches loader row
  drop/duplication and prediction-shape mismatches);
- SOFT: held-out accuracy clears a trivial majority-class floor
  (catches NaN-poisoned / degenerate predictions).

Per the smoke-test contract this file imports only the predicting
package's API (skrub via ``build_learner``) plus ``sklearn.metrics``
-- never ``skore`` -- so it runs in any skrub-capable environment.
"""

from __future__ import annotations

import pytest
from sklearn.metrics import accuracy_score

from credit_risk import PROJECT_ROOT
from credit_risk.data import DATA_FILENAME, TARGET_COL, load_raw
from credit_risk.pipeline import build_learner

# Soft-assertion floor. The majority class ("good") is ~70% of the
# data; a working classifier must clear that trivial baseline. Once
# 01_baseline has run, tighten this from the design note's
# Status.headline (CV accuracy) if desired.
MAJORITY_CLASS_RATE = 0.70


@pytest.fixture
def train_predict_dirs(tmp_path):
    """Build disjoint train / predict data directories from real data.

    Reads the real ``data/german_credit.csv``, splits it into a train
    slice and a disjoint held-out predict slice, and writes each into
    its own temporary directory matching the loader's expected
    ``DATA_FILENAME``.

    Parameters
    ----------
    tmp_path : pathlib.Path
        pytest built-in per-test temporary directory.

    Returns
    -------
    train_dir : pathlib.Path
        Directory holding the train slice as ``german_credit.csv``.
    predict_dir : pathlib.Path
        Directory holding the disjoint predict slice.
    n_predict_rows : int
        Number of rows in the predict slice.
    y_true : pandas.Series
        Ground-truth labels for the predict slice.
    """
    frame = load_raw(PROJECT_ROOT / "data")

    # Hold out the last 150 rows as the predict slice; the rest train.
    predict_frame = frame.iloc[-150:].reset_index(drop=True)
    train_frame = frame.iloc[:-150].reset_index(drop=True)

    train_dir = tmp_path / "train"
    predict_dir = tmp_path / "predict"
    train_dir.mkdir()
    predict_dir.mkdir()
    train_frame.to_csv(train_dir / DATA_FILENAME, index=False)
    predict_frame.to_csv(predict_dir / DATA_FILENAME, index=False)

    return train_dir, predict_dir, len(predict_frame), predict_frame[TARGET_COL]


def test_01_baseline(train_predict_dirs):
    """Predict-time replay yields one prediction per predict-grid row."""
    train_dir, predict_dir, n_predict_rows, y_true = train_predict_dirs

    learner = build_learner()
    learner.fit({"data_dir": str(train_dir)})
    predictions = learner.predict({"data_dir": str(predict_dir)})

    # HARD: structural correctness -- one prediction per held-out row.
    assert len(predictions) == n_predict_rows, (
        f"got {len(predictions)} predictions for {n_predict_rows} "
        f"predict rows -- the loader or pipeline is dropping/"
        f"duplicating rows."
    )

    # SOFT: predictions are not degenerate / NaN-poisoned.
    smoke_acc = accuracy_score(y_true, predictions)
    assert smoke_acc >= MAJORITY_CLASS_RATE - 0.10, (
        f"smoke accuracy {smoke_acc:.3f} is below the trivial floor "
        f"({MAJORITY_CLASS_RATE - 0.10:.3f}); predictions may be "
        f"degenerate."
    )
