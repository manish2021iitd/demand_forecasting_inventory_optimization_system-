
import math
import numpy as np
import pandas as pd
from scipy.stats import norm

def safety_stock_variable_leadtime(daily_mean, daily_std, lead_time_days, lead_time_std, service_level):
    """Compute safety stock when lead time is variable.
    daily_mean: average daily demand
    daily_std: std dev of daily demand
    lead_time_days: mean lead time in days
    lead_time_std: std dev of lead time in days
    service_level: e.g., 0.95
    Returns (safety_stock, z, mu_lead, sigma_lead)
    """
    z = norm.ppf(service_level)
    mu_lead = daily_mean * lead_time_days
    # Variance of demand during lead time = (E[lead_time]) * var(daily) + (E[daily])^2 * var(lead_time)
    var_lead = (lead_time_days * (daily_std**2)) + ((daily_mean**2) * (lead_time_std**2))
    sigma_lead = math.sqrt(var_lead)
    ss = z * sigma_lead
    return ss, z, mu_lead, sigma_lead

def reorder_point_variable_leadtime(daily_mean, daily_std, lead_time_days, lead_time_std, service_level):
    ss, z, mu_lead, sigma_lead = safety_stock_variable_leadtime(daily_mean, daily_std, lead_time_days, lead_time_std, service_level)
    rop = mu_lead + ss
    return {"reorder_point": rop, "safety_stock": ss, "z": z, "mu_lead": mu_lead, "sigma_lead": sigma_lead}

def expected_shortage_per_cycle(sigma_lead, k):
    """Expected shortage per replenishment cycle when demand during lead time ~ N(mu, sigma_lead^2)
    k = (ROP - mu_lead)/sigma_lead
    formula: sigma * (phi(k) - k*(1 - Phi(k)))
    """
    phi = norm.pdf(k)
    Phi = norm.cdf(k)
    return sigma_lead * (phi - k * (1 - Phi))

def total_annual_cost_with_shortage(D, Q, ordering_cost, holding_cost_per_unit, sigma_lead, k, stockout_cost_per_unit):
    """Compute total annual cost = ordering + holding + shortage cost (approx)
    D: annual demand
    Q: order quantity
    sigma_lead: std dev of demand during lead time
    k: (ROP - mu_lead)/sigma_lead
    stockout_cost_per_unit: penalty per unit short
    """
    ordering = (D / Q) * ordering_cost
    holding = (Q / 2.0) * holding_cost_per_unit
    shortage_per_cycle = expected_shortage_per_cycle(sigma_lead, k)
    cycles_per_year = D / Q
    shortage_annual = shortage_per_cycle * cycles_per_year * stockout_cost_per_unit
    return ordering + holding + shortage_annual

def optimize_order_quantity(D, ordering_cost, holding_cost_per_unit, mu_lead, sigma_lead, desired_service_level, stockout_cost_per_unit, search_multiplier=3, grid_points=50):
    """Search around EOQ to find Q minimizing total annual cost including shortage cost.
    D: annual demand
    ordering_cost: per order
    holding_cost_per_unit: annual holding cost per unit
    mu_lead, sigma_lead: demand during lead time mean and std
    desired_service_level: e.g., 0.95
    stockout_cost_per_unit: penalty per unit stocked-out
    Returns dict with optimal Q, ROP, costs
    """
    # Classical EOQ
    Q_eoq = math.sqrt((2 * D * ordering_cost) / holding_cost_per_unit)
    # search range
    q_min = max(1, Q_eoq / search_multiplier)
    q_max = Q_eoq * search_multiplier
    qs = np.linspace(q_min, q_max, grid_points)
    best = None
    z = norm.ppf(desired_service_level)
    for Q in qs:
        # compute ROP = mu_lead + z*sigma_lead
        rop = mu_lead + z * sigma_lead
        k = (rop - mu_lead) / sigma_lead if sigma_lead>0 else 10.0
        tac = total_annual_cost_with_shortage(D, Q, ordering_cost, holding_cost_per_unit, sigma_lead, k, stockout_cost_per_unit)
        if best is None or tac < best['tac']:
            best = {'Q': float(Q), 'ROP': float(rop), 'tac': float(tac), 'EOQ': float(Q_eoq), 'z': float(z)}
    return best

def multi_echelon_safety_stock(store_daily_std_list, store_daily_mean_list, lead_time_days, lead_time_std, service_level):
    """Simple two-echelon safety stock approximation using risk pooling.
    store_daily_std_list: list of std devs per store daily demand
    For central warehouse, pooled variance = sum of variances of store demands
    Compute central safety stock for aggregated demand during lead time, and individual store safety stocks if needed.
    """
    # pooled daily std for central (assuming independent demands)
    pooled_var = sum([s**2 for s in store_daily_std_list])
    pooled_daily_std = math.sqrt(pooled_var)
    # compute central safety stock
    ss_central, z, mu_lead, sigma_lead = safety_stock_variable_leadtime(sum(store_daily_mean_list), pooled_daily_std, lead_time_days, lead_time_std, service_level)
    # individual store safety stocks
    store_ss = []
    for mean, std in zip(store_daily_mean_list, store_daily_std_list):
        ss, z2, mu_l2, sigma_l2 = safety_stock_variable_leadtime(mean, std, lead_time_days, lead_time_std, service_level)
        store_ss.append({'mean_daily': mean, 'std_daily': std, 'ss': ss, 'mu_lead': mu_l2, 'sigma_lead': sigma_l2})
    return {'central': {'ss': ss_central, 'mu_lead': mu_lead, 'sigma_lead': sigma_lead}, 'stores': store_ss, 'z': z}

# Demo helper: compute recommendations per SKU from a dataframe with monthly sales
def compute_inventory_recs_for_sku(series_df, sku, lead_time_days=14, lead_time_std=3, service_level=0.95, ordering_cost=50.0, holding_cost_per_unit=2.0, stockout_cost_per_unit=20.0):
    # Convert monthly to daily approximations
    sales = series_df['y'].values
    # daily mean and std approximations
    daily_mean = float(sales.mean()) / 30.0
    daily_std = float(sales.std()) / 30.0 if len(sales)>1 else 0.0
    # compute safety stock and rop with variable lead time
    ss, z, mu_lead, sigma_lead = safety_stock_variable_leadtime(daily_mean, daily_std, lead_time_days, lead_time_std, service_level)
    rop = mu_lead + ss
    # annual demand approximation
    D = float(sales.sum())
    # optimize order quantity including shortage costs
    best = optimize_order_quantity(D, ordering_cost, holding_cost_per_unit, mu_lead, sigma_lead, service_level, stockout_cost_per_unit)
    return {
        'sku': sku,
        'daily_mean': daily_mean,
        'daily_std': daily_std,
        'lead_time_days': lead_time_days,
        'lead_time_std': lead_time_std,
        'service_level': service_level,
        'safety_stock': ss,
        'reorder_point': rop,
        'EOQ_classic': best['EOQ'],
        'Q_optimal': best['Q'],
        'ROP_for_Q_optimal': best['ROP'],
        'total_annual_cost_optimal': best['tac']
    }
