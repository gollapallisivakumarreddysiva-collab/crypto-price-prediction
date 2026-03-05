"""Traditional machine learning model training helpers."""

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
try:
    from xgboost import XGBRegressor
except ImportError:  # xgboost might not be in requirements yet
    XGBRegressor = None

import joblib


def train_linear(X, y):
    model = LinearRegression()
    model.fit(X, y)
    return model


def train_rf(X, y, **kwargs):
    model = RandomForestRegressor(**kwargs)
    model.fit(X, y)
    return model


def train_xgb(X, y, **kwargs):
    if XGBRegressor is None:
        raise ImportError("xgboost is not installed")
    model = XGBRegressor(**kwargs)
    model.fit(X, y)
    return model


def save_model(model, path: str):
    joblib.dump(model, path)


def load_model(path: str):
    return joblib.load(path)
