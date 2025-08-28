
# Demand Forecasting & Inventory Optimization System

**Objective:** Predict future product demand and recommend when/how much to reorder to reduce stockouts and overstocking.

**Dataset:** `data/walmart_demo.csv` (small demo). Replace with full Walmart Sales Dataset for production.

## Project structure
- `data/` - demo dataset (`walmart_demo.csv`)
- `notebooks/` - exploratory notebook (skeleton)
- `scripts/`
  - `data_preprocessing.py` - load & prepare data
  - `forecasting.py` - forecasting functions (SARIMAX / Prophet fallback)
  - `inventory.py` - EOQ, safety stock, reorder point calculations
- `streamlit_app.py` - Streamlit dashboard to visualize forecasts & recommendations
- `requirements.txt` - Python dependencies
- `README.md` - this file

## Quick start (local)
1. Create a virtualenv and install dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Run demo:
   ```bash
   streamlit run streamlit_app.py
   ```
3. To use real Walmart dataset, replace `data/walmart_demo.csv` with your file (columns: date, sku, sales).

## Notes
- The forecasting script uses statsmodels SARIMAX by default; if `prophet` is installed, code will attempt to use it.
- LSTM model skeleton is included but training with real dataset is recommended for production.


### Advanced inventory improvements (Step 3)
- `scripts/inventory_advanced.py` added: variable lead times, service-level z calculations,
  EOQ optimization including shortage cost, and a simple multi-echelon helper.
- Run demo: `outputs/inventory_recommendations_advanced.csv`.
