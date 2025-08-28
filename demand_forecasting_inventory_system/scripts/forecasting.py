
import numpy as np
import pandas as pd

def forecast_sarimax(series_df, periods=12, order=(1,1,1), seasonal_order=(1,1,1,12)):
    try:
        from statsmodels.tsa.statespace.sarimax import SARIMAX
    except Exception as e:
        raise RuntimeError("statsmodels is required for SARIMAX forecasting.") from e
    series = series_df.set_index("ds")["y"]
    model = SARIMAX(series, order=order, seasonal_order=seasonal_order, enforce_stationarity=False, enforce_invertibility=False)
    res = model.fit(disp=False)
    pred = res.get_forecast(steps=periods)
    df_pred = pred.summary_frame()[["mean","mean_ci_lower","mean_ci_upper"]].reset_index().rename(columns={"index":"ds","mean":"yhat","mean_ci_lower":"yhat_lower","mean_ci_upper":"yhat_upper"})
    df_pred["ds"] = pd.to_datetime(df_pred["ds"])
    return df_pred

def forecast_prophet(series_df, periods=12):
    try:
        from prophet import Prophet
    except Exception as e:
        raise RuntimeError("Prophet package not available.") from e
    df = series_df.rename(columns={"ds":"ds","y":"y"})
    m = Prophet()
    m.fit(df)
    future = m.make_future_dataframe(periods=periods, freq='MS')
    forecast = m.predict(future)
    out = forecast[["ds","yhat","yhat_lower","yhat_upper"]].tail(periods).reset_index(drop=True)
    return out

def simple_lstm_placeholder(series_df, periods=12):
    # This is a small skeleton — for production, preprocess, scale, create sequences and train LSTM.
    # Here we return naive prediction: last value repeated.
    last = series_df["y"].iloc[-1]
    dates = pd.date_range(start=series_df["ds"].iloc[-1] + pd.offsets.MonthBegin(1), periods=periods, freq="MS")
    return pd.DataFrame({"ds":dates, "yhat":[last]*periods})
