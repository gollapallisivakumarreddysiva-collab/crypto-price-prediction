"""Data loading and preprocessing utilities."""

import pandas as pd
import numpy as np


def load_csv(path: str) -> pd.DataFrame:
    """Load a CSV file into a pandas DataFrame."""
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and prepare the raw data.
    
    Steps:
    - Drop irrelevant columns (datetime strings, 'Ignore')
    - Handle missing values
    - Ensure correct data types
    """
    # Make a copy to avoid modifying the original
    df = df.copy()
    
    # Drop unnecessary columns
    cols_to_drop = ['Open time', 'Close time', 'Ignore']
    df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])
    
    # Drop rows with NaN values in price columns
    price_cols = ['Open', 'High', 'Low', 'Close']
    df = df.dropna(subset=price_cols)
    
    # Ensure all numeric columns are float
    numeric_cols = df.select_dtypes(include=['object']).columns
    for col in numeric_cols:
        try:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        except:
            pass
    
    # Drop any remaining NaN values
    df = df.dropna()
    
    # Reset index
    df = df.reset_index(drop=True)
    
    return df


def add_features(df: pd.DataFrame, lags=[1, 2, 3], window=5) -> pd.DataFrame:
    """Create lag and moving average features.
    
    Args:
        df: DataFrame with OHLCV data
        lags: List of lag values for lag features
        window: Window size for moving averages
    
    Returns:
        DataFrame with new features added
    """
    df = df.copy()
    
    # Lag features on Close price
    for lag in lags:
        df[f'Close_lag_{lag}'] = df['Close'].shift(lag)
    
    # Moving average features
    df[f'Close_MA_{window}'] = df['Close'].rolling(window=window).mean()
    df[f'Volume_MA_{window}'] = df['Volume'].rolling(window=window).mean()
    
    # Drop rows with NaN values created by lag and moving average
    df = df.dropna()
    
    return df


def preprocess(path: str, add_lag=True) -> tuple:
    """Complete preprocessing pipeline.
    
    Returns:
        Tuple of (X, y) where X is features and y is target (Close price)
    """
    # Load and clean
    df = load_csv(path)
    print(f"Loaded: {len(df)} rows")
    
    df = clean_data(df)
    print(f"After cleaning: {len(df)} rows")
    
    # Add features
    if add_lag:
        df = add_features(df)
        print(f"After feature creation: {len(df)} rows")
    
    # Select features and target
    feature_cols = [c for c in df.columns if c != 'Close']
    X = df[feature_cols].values
    y = df['Close'].values
    
    return X, y, df

