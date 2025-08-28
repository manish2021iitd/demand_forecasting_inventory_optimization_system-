
import numpy as np

def eoq(demand_per_period, ordering_cost, holding_cost_per_unit):
    # demand_per_period: annual demand (units per year)
    # ordering_cost: cost per order
    # holding_cost_per_unit: annual holding cost per unit
    return np.sqrt((2 * demand_per_period * ordering_cost) / holding_cost_per_unit)

def safety_stock(std_dev_leadtime, z_score, avg_demand_leadtime):
    # std_dev_leadtime: std dev of demand during lead time
    # z_score: service level z-score (e.g., 1.65 for 95%)
    return z_score * std_dev_leadtime

def reorder_point(avg_demand_leadtime, safety_stock_qty):
    return avg_demand_leadtime + safety_stock_qty

def example_calculation(daily_demand_mean, daily_demand_std, lead_time_days, service_level_z=1.65):
    import math
    avg_demand_lead = daily_demand_mean * lead_time_days
    std_lead = daily_demand_std * (lead_time_days ** 0.5)
    ss = safety_stock(std_lead, service_level_z, avg_demand_lead)
    rop = reorder_point(avg_demand_lead, ss)
    return {"avg_demand_lead": avg_demand_lead, "safety_stock": ss, "reorder_point": rop}
