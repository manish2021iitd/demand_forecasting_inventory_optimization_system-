
import numpy as np
import pandas as pd
import math
from sklearn.metrics import mean_squared_error
import warnings
warnings.filterwarnings("ignore")

def mape(y_true, y_pred):
    # handle zeros by adding tiny epsilon
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    eps = 1e-8
    return np.mean(np.abs((y_true - y_pred) / (y_true + eps))) * 100.0

def rmse(y_true, y_pred):
    return math.sqrt(mean_squared_error(y_true, y_pred))

def train_test_split_time_series(series, test_size):
    # series: pandas Series indexed by datetime
    n = len(series)
    train = series.iloc[: n - test_size]
    test = series.iloc[n - test_size:]
    return train, test

def forecast_with_auto_arima_or_sarimax(train_series, horizon=3, seasonal_period=12):
    """Try pmdarima.auto_arima, else fall back to SARIMAX with simple order"""
    try:
        import pmdarima as pm
        model = pm.auto_arima(train_series, seasonal=True if seasonal_period>1 else False,
                              m=seasonal_period, stepwise=True, suppress_warnings=True, error_action='ignore',
                              max_p=3, max_q=3, max_d=2, max_P=2, max_Q=2, max_D=1)
        preds = model.predict(n_periods=horizon)
        return preds, {'method':'pmdarima', 'order': getattr(model, 'order', None), 'seasonal_order': getattr(model, 'seasonal_order', None), 'aic': float(getattr(model, 'aic', lambda: None)() if hasattr(model, 'aic') else float('nan'))}
    except Exception as e:
        # fallback to statsmodels SARIMAX with (1,1,1)(1,1,1,seasonal_period)
        try:
            from statsmodels.tsa.statespace.sarimax import SARIMAX
            mod = SARIMAX(train_series, order=(1,1,1), seasonal_order=(1,1,1,seasonal_period), enforce_stationarity=False, enforce_invertibility=False)
            res = mod.fit(disp=False)
            pred = res.get_forecast(steps=horizon)
            preds = pred.predicted_mean.values
            return preds, {'method':'sarimax', 'aic': float(res.aic)}
        except Exception as e2:
            # last-resort naive forecast: repeat last observed value
            last = train_series.iloc[-1]
            preds = np.array([last]*horizon)
            return preds, {'method':'naive'}

def walk_forward_backtest(series, initial_train_size, horizon=3, step=1, seasonal_period=12):
    """Performs rolling-origin (walk-forward) backtest.
    series: pandas Series indexed by date
    initial_train_size: number of initial observations for training
    horizon: forecast horizon (in periods, e.g., months)
    step: how much to move the window forward each iteration
    Returns a dataframe of predictions and errors.
    """
    n = len(series)
    results = []
    start = initial_train_size
    while start + horizon <= n:
        train = series.iloc[:start]
        test = series.iloc[start:start+horizon]
        preds, meta = forecast_with_auto_arima_or_sarimax(train, horizon=horizon, seasonal_period=seasonal_period)
        # align lengths
        preds = np.array(preds).flatten()
        # store per-period results
        for i in range(len(test)):
            results.append({
                'train_end': train.index[-1],
                'forecast_index': test.index[i],
                'y_true': float(test.iloc[i]),
                'y_pred': float(preds[i]) if i < len(preds) else None,
                'method': meta.get('method'),
                'meta': str(meta)
            })
        start += step
    return pd.DataFrame(results)

def evaluate_backtest(df_results):
    # df_results with columns y_true and y_pred
    df = df_results.dropna(subset=['y_true','y_pred']).copy()
    if df.empty:
        return {'mape': float('nan'), 'rmse': float('nan')}
    m = mape(df['y_true'], df['y_pred'])
    r = rmse(df['y_true'], df['y_pred'])
    return {'mape': m, 'rmse': r}

def backtest_per_sku(df, sku, date_col='ds', value_col='y', initial_train_periods=24, horizon=3, step=1, seasonal_period=12):
    sub = df[df['sku']==sku].sort_values(date_col)
    series = sub.set_index(date_col)[value_col].asfreq('MS').fillna(method='ffill')  # monthly start
    if len(series) < initial_train_periods + horizon:
        raise ValueError(f'Not enough data for SKU {sku} for requested backtest: have {len(series)}, need {initial_train_periods+horizon}')
    results = walk_forward_backtest(series, initial_train_size=initial_train_periods, horizon=horizon, step=step, seasonal_period=seasonal_period)
    evals = evaluate_backtest(results)
    return results, evals

if __name__ == '__main__':
    import os, pandas as pd
    root = os.getcwd()
    data_path = os.path.join(root, 'data', 'walmart_demo.csv')
    df = pd.read_csv(data_path, parse_dates=['date']).rename(columns={'date':'ds','sales':'y'})
    df['sku'] = df['sku']
    # backtest for each SKU and save summary
    skus = df['sku'].unique().tolist()
    summaries = []
    out_dir = os.path.join(root, 'outputs')
    os.makedirs(out_dir, exist_ok=True)
    for sku in skus:
        try:
            res, evals = backtest_per_sku(df.rename(columns={'ds':'ds','y':'y'}), sku, initial_train_periods=18, horizon=3, step=3, seasonal_period=12)
            res.to_csv(os.path.join(out_dir, f'backtest_{sku}.csv'), index=False)
            summaries.append({'sku': sku, 'mape': evals['mape'], 'rmse': evals['rmse']})
        except Exception as e:
            print('Backtest failed for', sku, e)
    pd.DataFrame(summaries).to_csv(os.path.join(out_dir, 'backtest_summary.csv'), index=False)
    print('Backtest completed. Summaries written to outputs/backtest_summary.csv')
