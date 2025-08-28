
import streamlit as st
import pandas as pd
import numpy as np
from scripts.data_preprocessing import load_data, prepare_monthly_series
from scripts.forecasting import forecast_sarimax, forecast_prophet, simple_lstm_placeholder
from scripts.inventory import example_calculation, eoq, reorder_point, safety_stock
from scripts.auto_forecast import auto_forecast_all
import scripts.inventory_advanced as inv_adv

st.set_page_config(page_title="Demand Forecast & Inventory Optimizer", layout="wide")

st.title("Demand Forecasting & Inventory Optimization")

df = load_data()
skus = df['sku'].unique().tolist()
sku = st.sidebar.selectbox("Select SKU", skus)
periods = st.sidebar.number_input("Forecast months", min_value=1, max_value=36, value=12)

series = prepare_monthly_series(df, sku)
st.subheader(f"Historical sales for {sku}")
st.line_chart(series.set_index("ds")["y"])

model_choice = st.sidebar.selectbox("Model", ["SARIMAX (default)", "Prophet (if installed)", "Naive LSTM placeholder"])

if st.sidebar.button("Run Forecast"):
    if model_choice.startswith("SARIMAX"):
        try:
            pred = forecast_sarimax(series, periods=periods)
        except Exception as e:
            st.error(f"SARIMAX failed: {e}")
            pred = simple_lstm_placeholder(series, periods=periods)
    elif model_choice.startswith("Prophet"):
        try:
            pred = forecast_prophet(series, periods=periods)
        except Exception as e:
            st.error(f"Prophet failed: {e}")
            pred = simple_lstm_placeholder(series, periods=periods)
    else:
        pred = simple_lstm_placeholder(series, periods=periods)

    st.subheader("Forecast (next months)")
    chart_df = pd.concat([series[["ds","y"]].rename(columns={"y":"actual"}).set_index("ds"),
                          pred[["ds","yhat"]].set_index("ds")], axis=1)
    st.line_chart(chart_df)

    # Inventory recommendations (simple example)
    # Estimate daily demand from monthly mean
    daily_mean = series["y"].mean() / 30.0
    daily_std = series["y"].std() / 30.0
    lead_time_days = st.sidebar.number_input("Lead time (days)", min_value=1, value=14)
    service_level = st.sidebar.select_slider("Service level", options=[0.90,0.95,0.98], value=0.95)
    z_map = {0.90:1.28, 0.95:1.65, 0.98:2.05}
    z = z_map[service_level]

    calc = example_calculation(daily_mean, daily_std, lead_time_days, service_level_z=z)
    st.subheader("Inventory Recommendations (example)")
    st.write(f"Average demand during lead time: {calc['avg_demand_lead']:.1f} units")
    st.write(f"Safety stock (units): {calc['safety_stock']:.1f}")
    st.write(f"Reorder point (units): {calc['reorder_point']:.1f}")

    # EOQ example
    annual_demand = series["y"].sum()  # approx annual-ish (demo only)
    ordering_cost = st.sidebar.number_input("Ordering cost per order", value=50.0)
    holding_cost = st.sidebar.number_input("Annual holding cost per unit", value=2.0)
    e = eoq(annual_demand, ordering_cost, holding_cost)
    st.write(f"EOQ (units): {e:.1f}")

    st.markdown("""**Recommendation:** When inventory level falls to the Reorder Point, place an order of size ~EOQ.                  For production use, replace demo dataset with real Walmart Sales Dataset and tune model parameters.""")



# ---------------- Batch forecasting export ----------------
st.sidebar.markdown("---")
if st.sidebar.button("Run batch forecast for all SKUs"):
    with st.spinner("Running batch forecasts..."):
        out_df = auto_forecast_all(input_path="data/walmart_demo.csv", periods=periods, output_dir="outputs")
    st.success("Batch forecasts completed. Download below.")
    st.write("Sample of combined forecasts:")
    st.dataframe(out_df.head(20))
    csv_bytes = out_df.to_csv(index=False).encode('utf-8')
    st.download_button("Download forecasts CSV", data=csv_bytes, file_name="forecasts_all_skus.csv", mime="text/csv")



# ---------------- Advanced Inventory Recommendations ----------------
st.sidebar.markdown('### Advanced inventory settings')
lead_time_std = st.sidebar.number_input('Lead time std (days)', min_value=0.0, value=4.0, step=0.5)
stockout_cost = st.sidebar.number_input('Stockout cost per unit', min_value=0.0, value=30.0, step=1.0)
ordering_cost = st.sidebar.number_input('Ordering cost per order', min_value=0.0, value=50.0, step=1.0)
holding_cost = st.sidebar.number_input('Annual holding cost per unit', min_value=0.0, value=2.0, step=0.1)
service_level = st.sidebar.slider('Service level', min_value=0.90, max_value=0.99, value=0.95, step=0.01)

st.subheader('Advanced inventory recommendation (per SKU)')
try:
    adv_rec = inv_adv.compute_inventory_recs_for_sku(series, sku, lead_time_days=lead_time_days, lead_time_std=lead_time_std, service_level=service_level, ordering_cost=ordering_cost, holding_cost_per_unit=holding_cost, stockout_cost_per_unit=stockout_cost)
    st.write('**Advanced recommendation for SKU:**', sku)
    st.write(f"- Daily mean demand: {adv_rec['daily_mean']:.2f} units/day")
    st.write(f"- Daily demand std: {adv_rec['daily_std']:.2f} units/day")
    st.write(f"- Safety stock (variable lead time): {adv_rec['safety_stock']:.1f} units")
    st.write(f"- Reorder point: {adv_rec['reorder_point']:.1f} units")
    st.write(f"- Classical EOQ: {adv_rec['EOQ_classic']:.1f} units")
    st.write(f"- Cost-optimal order quantity (Q*): {adv_rec['Q_optimal']:.1f} units")
    st.write(f"- ROP for Q*: {adv_rec['ROP_for_Q_optimal']:.1f} units")
    st.write(f"- Estimated annual cost at Q*: {adv_rec['total_annual_cost_optimal']:.2f}")
except Exception as e:
    st.error('Failed to compute advanced inventory recommendation: ' + str(e))

# Batch export advanced recommendations for all SKUs
st.sidebar.markdown('---')
if st.sidebar.button('Export advanced inventory for all SKUs'):
    st.info('Computing advanced recommendations for all SKUs...')
    from scripts.data_preprocessing import load_data, prepare_monthly_series
    df_all = load_data()
    rows = []
    for s in df_all['sku'].unique():
        ser = prepare_monthly_series(df_all, s)
        try:
            rec = inv_adv.compute_inventory_recs_for_sku(ser, s, lead_time_days=lead_time_days, lead_time_std=lead_time_std, service_level=service_level, ordering_cost=ordering_cost, holding_cost_per_unit=holding_cost, stockout_cost_per_unit=stockout_cost)
            rows.append(rec)
        except Exception as e:
            st.warning(f"SKU {s} skipped: {e}")
    if rows:
        import pandas as pd
        outdf = pd.DataFrame(rows)
        csv_bytes = outdf.to_csv(index=False).encode('utf-8')
        st.success('Advanced recommendations computed. Download below.')
        st.download_button('Download advanced inventory CSV', data=csv_bytes, file_name='inventory_recommendations_advanced_streamlit.csv', mime='text/csv')
    else:
        st.warning('No recommendations generated.')
