"""Evaluation helpers for model predictions."""

from sklearn.metrics import mean_squared_error, mean_absolute_error


def evaluate_regression(y_true, y_pred):
    """Compute common regression metrics.

    Returns a dict containing MSE and MAE.
    """
    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    return {"mse": mse, "mae": mae}
