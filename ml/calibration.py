"""Calibration model wrappers for XGBoost probabilities.

These classes must be defined at module level (not in __main__) to be picklable
across different modules. They are used to wrap the XGBoost Booster with
isotonic regression or Platt scaling calibration.
"""

from __future__ import annotations

import numpy as np
import xgboost as xgb
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


class XGBoostWrapper:
    """Wrapper to make XGBoost Booster compatible with sklearn's calibration interface."""

    def __init__(self, booster: xgb.Booster) -> None:
        self.booster = booster

    def predict_proba(self, X: np.ndarray) -> np.ndarray:  # noqa: N803 - ML convention
        """Predict class probabilities.

        Args:
            X: Feature matrix.

        Returns:
            Array of shape (n_samples, 2) with probabilities for class 0 and 1.
        """
        dmatrix = xgb.DMatrix(X)
        proba_pos = self.booster.predict(dmatrix)
        proba_neg = 1.0 - proba_pos
        return np.column_stack([proba_neg, proba_pos])

    def fit(self, _X: np.ndarray, _y: np.ndarray) -> XGBoostWrapper:  # noqa: N803 - ML convention
        """No-op fit method (already trained)."""
        return self


class IsotonicCalibratedModel:
    """Isotonic regression calibrated model wrapper (module-level for pickling)."""

    def __init__(self, base_wrapper: XGBoostWrapper, iso_reg: IsotonicRegression) -> None:
        self.base_wrapper = base_wrapper
        self.iso_reg = iso_reg

    def predict_proba(self, X: np.ndarray) -> np.ndarray:  # noqa: N803 - ML convention
        proba = self.base_wrapper.predict_proba(X)[:, 1]
        cal_proba = self.iso_reg.predict(proba)
        return np.column_stack([1.0 - cal_proba, cal_proba])


class PlattCalibratedModel:
    """Platt scaling (logistic regression) calibrated model wrapper (module-level for pickling)."""

    def __init__(self, base_wrapper: XGBoostWrapper, platt: LogisticRegression) -> None:
        self.base_wrapper = base_wrapper
        self.platt = platt

    def predict_proba(self, X: np.ndarray) -> np.ndarray:  # noqa: N803 - ML convention
        proba = self.base_wrapper.predict_proba(X)[:, 1].reshape(-1, 1)
        cal_proba = self.platt.predict_proba(proba)[:, 1]
        return np.column_stack([1.0 - cal_proba, cal_proba])


__all__ = [
    "XGBoostWrapper",
    "IsotonicCalibratedModel",
    "PlattCalibratedModel",
]
