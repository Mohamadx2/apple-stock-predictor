"""Training and prediction logic."""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from .utils import MODELS_DIR

logger = logging.getLogger(__name__)


def train_model(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[RandomForestRegressor, dict]:
    """
    Train a Random Forest regressor and return the model + metrics.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, shuffle=False  # time-series friendly
    )

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=5,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    metrics = {
        "r2": r2_score(y_test, y_pred),
        "mae": mean_absolute_error(y_test, y_pred),
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "n_train": len(X_train),
        "n_test": len(X_test),
    }

    logger.info(
        "Model metrics → R²=%.3f  MAE=%.5f  RMSE=%.5f",
        metrics["r2"], metrics["mae"], metrics["rmse"],
    )
    return model, metrics


def save_model(model: RandomForestRegressor, path: Path | None = None) -> Path:
    path = path or (MODELS_DIR / "aapl_rf.joblib")
    joblib.dump(model, path)
    logger.info("Model saved to %s", path)
    return path


def load_model(path: Path | None = None) -> RandomForestRegressor:
    path = path or (MODELS_DIR / "aapl_rf.joblib")
    return joblib.load(path)


def predict_next_return(
    model: RandomForestRegressor,
    latest_features: pd.DataFrame | np.ndarray,
) -> float:
    """Predict the next-day percentage return."""
    pred = model.predict(latest_features)[0]
    return float(pred)


def feature_importance(model: RandomForestRegressor, feature_names: list[str]) -> pd.Series:
    """Return sorted feature importances."""
    imp = pd.Series(model.feature_importances_, index=feature_names)
    return imp.sort_values(ascending=False)
