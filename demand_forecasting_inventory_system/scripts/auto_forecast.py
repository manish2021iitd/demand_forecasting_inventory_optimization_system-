
import os
import pandas as pd
from scripts.data_preprocessing import load_data, prepare_monthly_series
from scripts.forecasting import forecast_sarimax, forecast_prophet, simple_lstm_placeholder
from scripts.inventory import example_calculation, eoq

def auto_forecast_all(input_path='data/walmart_demo.csv', periods=12, output_dir='outputs'):
    os.makedirs(output_dir, exist_ok=True)
    df = load_data(input_path)
    skus = sorted(df['sku'].unique())
    all_recs = []
    for sku in skus:
        series = prepare_monthly_series(df, sku)
        # try Prophet then SARIMAX else naive
        method = None
        try:
            pred = forecast_prophet(series, periods=periods)
            method = 'Prophet'
        except Exception:
            try:
                pred = forecast_sarimax(series, periods=periods)
                method = 'SARIMAX'
            except Exception:
                pred = simple_lstm_placeholder(series, periods=periods)
                method = 'NAIVE'
        # prepare merged output: include historical and forecast rows
        hist = series[['ds','y']].copy()
        forecast_df = pred[['ds'] + [c for c in pred.columns if c!='ds']].copy()
        # Mark rows with actual or forecast
        hist['type'] = 'actual'
        forecast_df['type'] = 'forecast'
        # Align columns
        merged = pd.concat([hist, forecast_df], ignore_index=True, sort=False)
        merged = merged.sort_values('ds').reset_index(drop=True)
        # compute inventory recs based on historical series
        daily_mean = series['y'].mean() / 30.0 if len(series)>0 else 0.0
        daily_std = series['y'].std() / 30.0 if len(series)>1 else 0.0
        lead_time_days = 14
        z = 1.65
        calc = example_calculation(daily_mean, daily_std, lead_time_days, service_level_z=z)
        annual_demand = series['y'].sum() if len(series)>0 else 0.0
        ordering_cost = 50.0
        holding_cost = 2.0
        e = eoq(annual_demand, ordering_cost, holding_cost)
        merged['sku'] = sku
        merged['method'] = method
        merged['avg_demand_lead'] = calc['avg_demand_lead']
        merged['safety_stock'] = calc['safety_stock']
        merged['reorder_point'] = calc['reorder_point']
        merged['eoq'] = e
        out_path = os.path.join(output_dir, f'forecast_{sku}.csv')
        merged.to_csv(out_path, index=False)
        all_recs.append(merged)
    combined = pd.concat(all_recs, ignore_index=True) if all_recs else pd.DataFrame()
    combined.to_csv(os.path.join(output_dir, 'forecasts_all_skus.csv'), index=False)
    return combined

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='data/walmart_demo.csv')
    parser.add_argument('--periods', type=int, default=12)
    parser.add_argument('--output_dir', default='outputs')
    args = parser.parse_args()
    out = auto_forecast_all(args.input, periods=args.periods, output_dir=args.output_dir)
    print('Wrote forecasts to', args.output_dir)
