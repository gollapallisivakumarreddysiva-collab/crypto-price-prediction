"""LSTM-based deep learning model for time series prediction using PyTorch."""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler


class LSTMModel(nn.Module):
    """LSTM neural network for price prediction."""
    
    def __init__(self, input_size, hidden_size=64, num_layers=2, output_size=1, dropout=0.3):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.fc1 = nn.Linear(hidden_size, 32)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(32, output_size)
    
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        out = self.fc1(lstm_out[:, -1, :])
        out = self.relu(out)
        predictions = self.fc2(out)
        return predictions


def create_sequences(data, target, window=20):
    """Create sequences for LSTM training.
    
    Args:
        data: Feature data (N, F)
        target: Target prices (N,)
        window: Sequence length
    
    Returns:
        X: Sequences (N-window, window, F)
        y: Targets (N-window,)
    """
    X, y = [], []
    for i in range(len(data) - window):
        X.append(data[i:i+window])
        y.append(target[i+window])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def train_lstm(X_train, y_train, X_test, y_test, epochs=50, batch_size=32, window=20):
    """Train LSTM model with normalization.
    
    Args:
        X_train: Training features
        y_train: Training targets
        X_test: Test features
        y_test: Test targets  
        epochs: Number of training epochs
        batch_size: Batch size
        window: Sequence window length
    
    Returns:
        model: Trained LSTM model
        y_pred: Predictions on test set
        y_test_final: Target values for test set
    """
    # Normalize data
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()
    
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)
    
    y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
    y_test_scaled = scaler_y.transform(y_test.reshape(-1, 1)).flatten()
    
    # Create sequences
    X_seq_train, y_seq_train = create_sequences(X_train_scaled, y_train_scaled, window)
    X_seq_test, y_seq_test = create_sequences(X_test_scaled, y_test_scaled, window)
    
    # Convert to tensors
    X_train_tensor = torch.FloatTensor(X_seq_train)
    y_train_tensor = torch.FloatTensor(y_seq_train).reshape(-1, 1)
    X_test_tensor = torch.FloatTensor(X_seq_test)
    y_test_tensor = torch.FloatTensor(y_seq_test).reshape(-1, 1)
    
    # Create data loaders
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    # Initialize model
    device = torch.device('cpu')
    input_size = X_seq_train.shape[2]
    model = LSTMModel(input_size=input_size, hidden_size=64, num_layers=2, dropout=0.3)
    model = model.to(device)
    
    # Training setup
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.MSELoss()
    
    # Train
    print("  Training LSTM (50 epochs)...", end='', flush=True)
    for epoch in range(epochs):
        total_loss = 0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            predictions = model(X_batch)
            loss = loss_fn(predictions, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
        
        if (epoch + 1) % 10 == 0:
            print(f"\r  Training LSTM ({epoch+1}/{epochs} epochs)...", end='', flush=True)
    
    print(" Done!")
    
    # Predict on test set in scaled space
    model.eval()
    with torch.no_grad():
        y_pred_scaled_tensor = model(X_test_tensor)
        y_pred_scaled = y_pred_scaled_tensor.numpy().flatten()
    
    # Inverse transform predictions
    y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
    y_test_final = scaler_y.inverse_transform(y_seq_test.reshape(-1, 1)).flatten()
    
    return model, y_pred, y_test_final
