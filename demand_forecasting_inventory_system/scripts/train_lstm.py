
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from scripts.data_preprocessing import load_data, prepare_monthly_series

def create_sequences(series_values, lookback=12):
    X, y = [], []
    for i in range(len(series_values) - lookback):
        X.append(series_values[i:i+lookback])
        y.append(series_values[i+lookback])
    return np.array(X), np.array(y)

def train_lstm_for_sku(series_df, sku, lookback=12, epochs=10, batch_size=8, units=64, dropout=0.2, models_dir='models'):
    os.makedirs(models_dir, exist_ok=True)
    values = series_df['y'].values.astype('float32')
    if len(values) < lookback + 1:
        raise ValueError(f'Not enough data for SKU {sku} to create sequences (need at least lookback+1 points).')
    scaler = MinMaxScaler(feature_range=(0,1))
    scaled = scaler.fit_transform(values.reshape(-1,1)).flatten()
    X, y = create_sequences(scaled, lookback=lookback)
    X = X.reshape((X.shape[0], X.shape[1], 1))
    # Try to use TensorFlow LSTM; if unavailable, fallback to a simple sklearn MLPRegressor
    try:
        from scripts.lstm_model import build_lstm_model, save_keras_model
        model = build_lstm_model(input_shape=(X.shape[1], X.shape[2]), units=units, dropout=dropout)
        model.fit(X, y, epochs=epochs, batch_size=batch_size, verbose=1)
        model_path = os.path.join(models_dir, f'lstm_{sku}')
        save_keras_model(model, model_path)
        meta = {'sku': sku, 'framework': 'keras', 'model_path': model_path, 'scaler': scaler}
        return meta
    except Exception as e:
        print("TensorFlow unavailable or failed; falling back to sklearn MLPRegressor. Error:", e)
        from sklearn.neural_network import MLPRegressor
        # reshape X for sklearn
        X2 = X.reshape((X.shape[0], X.shape[1]))
        mlp = MLPRegressor(hidden_layer_sizes=(units,), max_iter=500)
        mlp.fit(X2, y)
        # save using joblib
        import joblib
        os.makedirs('fallback_models', exist_ok=True)
        model_path = os.path.join('fallback_models', f'mlp_{sku}.joblib')
        joblib.dump({'model': mlp, 'scaler': scaler, 'lookback': lookback}, model_path)
        meta = {'sku': sku, 'framework': 'sklearn', 'model_path': model_path}
        return meta

def train_all_skus(input_path='data/walmart_demo.csv', lookback=12, epochs=10, batch_size=8, units=64, dropout=0.2, models_dir='models'):
    df = load_data(input_path)
    skus = sorted(df['sku'].unique())
    results = []
    for sku in skus:
        series = prepare_monthly_series(df, sku)
        try:
            res = train_lstm_for_sku(series, sku, lookback=lookback, epochs=epochs, batch_size=batch_size, units=units, dropout=dropout, models_dir=models_dir)
            results.append(res)
        except Exception as e:
            print(f"Skipping SKU {sku} due to error:", e)
    return results

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='data/walmart_demo.csv')
    parser.add_argument('--lookback', type=int, default=12)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=8)
    args = parser.parse_args()
    out = train_all_skus(input_path=args.input, lookback=args.lookback, epochs=args.epochs, batch_size=args.batch_size)
    print("Training results:", out)
