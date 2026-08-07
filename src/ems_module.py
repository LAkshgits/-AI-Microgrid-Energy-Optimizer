"""
ems_module.py
Reusable Energy Management System logic.

This module is deliberately dependency-light (only numpy) so it can be
imported by the Streamlit dashboard without pulling in TensorFlow.
"""
import numpy as np

# ---------------------------------------------------------------
# Battery & Grid parameters (documented assumptions - see report)
# ---------------------------------------------------------------
BATTERY_CAPACITY = 40000
SOC_MIN_PCT = 0.10
SOC_MAX_PCT = 0.90
MAX_CHARGE_RATE = 8000
MAX_DISCHARGE_RATE = 8000

GRID_BUY_PRICE = 8.0
GRID_SELL_PRICE = 4.0

SOC_MIN = BATTERY_CAPACITY * SOC_MIN_PCT
SOC_MAX = BATTERY_CAPACITY * SOC_MAX_PCT


def simulate_load(hour, peak_value=14000, base_load=1500, noise_std=400, seed=None):
    """Residential-style load curve: morning + evening peaks, low midday."""
    rng = np.random.default_rng(seed)
    morning_peak = peak_value * 0.7 * np.exp(-((hour - 8) ** 2) / (2 * 1.5 ** 2))
    evening_peak = peak_value * 1.0 * np.exp(-((hour - 19) ** 2) / (2 * 2.0 ** 2))
    load = base_load + morning_peak + evening_peak
    noise = rng.normal(0, noise_std, size=len(hour)) if hasattr(hour, '__len__') else rng.normal(0, noise_std)
    return np.maximum(load + noise, 0)


def ems_decision(generation, load, battery_soc):
    """
    Core EMS decision function. Given generation, load, and current battery
    charge, decide the action for this timestep.
    """
    net = generation - load
    action = None
    grid_buy = 0.0
    grid_sell = 0.0
    battery_flow = 0.0

    if net > 0:
        room_in_battery = SOC_MAX - battery_soc
        charge_amount = min(net, room_in_battery, MAX_CHARGE_RATE)
        battery_soc += charge_amount
        battery_flow = charge_amount
        remaining_surplus = net - charge_amount

        if remaining_surplus > 0:
            grid_sell = remaining_surplus
            action = "CHARGE_BATTERY + SELL_TO_GRID" if charge_amount > 0 else "SELL_TO_GRID"
        else:
            action = "CHARGE_BATTERY"
    else:
        deficit = -net
        available_in_battery = battery_soc - SOC_MIN
        discharge_amount = min(deficit, available_in_battery, MAX_DISCHARGE_RATE)
        battery_soc -= discharge_amount
        battery_flow = -discharge_amount
        remaining_deficit = deficit - discharge_amount

        if remaining_deficit > 0:
            grid_buy = remaining_deficit
            action = "DISCHARGE_BATTERY + BUY_FROM_GRID" if discharge_amount > 0 else "BUY_FROM_GRID"
        else:
            action = "DISCHARGE_BATTERY"

    cost = grid_buy * GRID_BUY_PRICE - grid_sell * GRID_SELL_PRICE

    return {
        'action': action,
        'battery_soc': battery_soc,
        'battery_flow': battery_flow,
        'grid_buy': grid_buy,
        'grid_sell': grid_sell,
        'cost': cost
    }


def run_ems_simulation(df, generation_col, initial_soc_pct=0.5):
    """
    Runs the EMS decision loop across a dataframe with a DATE_TIME column
    and a generation column (can be actual OR predicted values).
    Returns a results dataframe with battery/grid/action history.
    """
    import pandas as pd

    df = df.copy()
    df['HOUR'] = df['DATE_TIME'].dt.hour + df['DATE_TIME'].dt.minute / 60.0
    df['LOAD_DEMAND'] = simulate_load(df['HOUR'].values, seed=42)

    battery_soc = BATTERY_CAPACITY * initial_soc_pct
    results = []
    for _, row in df.iterrows():
        outcome = ems_decision(row[generation_col], row['LOAD_DEMAND'], battery_soc)
        battery_soc = outcome['battery_soc']
        results.append(outcome)

    results_df = pd.DataFrame(results)
    results_df['DATE_TIME'] = df['DATE_TIME'].values
    results_df['GENERATION'] = df[generation_col].values
    results_df['LOAD'] = df['LOAD_DEMAND'].values
    return results_df
