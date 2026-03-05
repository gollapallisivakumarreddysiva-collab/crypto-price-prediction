# Crypto Price Prediction

This repository contains a simple scaffold for predicting cryptocurrency prices
(primarily Bitcoin) using both traditional machine learning models and an LSTM
neural network.  The structure mirrors the layout the user requested, with
separate modules for preprocessing, model training, and evaluation.

```
crypto-price-prediction/
│
├── data/
│   └── btc_data.csv                    # input dataset (duplicate of original)
│
├── models/                            # trained model artifacts
│   ├── linear.pkl
│   ├── rf.pkl
│   ├── xgb.pkl
│   └── lstm_model.h5
│
├── src/                               # source modules
│   ├── preprocessing.py
│   ├── ml_models.py
│   ├── lstm_model.py
│   ├── evaluate.py
│
├── main.py                            # entry point
├── requirements.txt
└── README.md
```

## Getting Started

1. Create a Python virtual environment and install requirements:
   ```bash
   python -m venv venv                # use Python 3.11 or 3.12 for compatibility
   .\\venv\\Scripts\\activate
   pip install -r requirements.txt
   ```
   > **Note:** TensorFlow and some packages may not yet support Python 3.14; if
   > you see installation errors, try downgrading your Python installation.
2. Place your dataset(s) in `data/` and update preprocessing as needed.
3. Implement feature engineering, model training, and evaluation logic in the
   respective modules.
4. Run the pipeline:
   ```bash
   python main.py
   ```

## Modules

- **`preprocessing.py`** – loading and initial cleaning of raw CSVs
- **`ml_models.py`** – helpers to train and persist sklearn models
- **`lstm_model.py`** – build and compile a Keras LSTM network
- **`evaluate.py`** – compute regression metrics for predictions

Feel free to customize and extend each component as your project evolves.