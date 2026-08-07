"""
app.py - Microgrid Energy Optimization Dashboard
Streamlit app: reads model predictions (from Colab), runs the EMS logic,
and displays an interactive dashboard.

Run with: streamlit run app.py

NOTE: This app does NOT require TensorFlow. It reads predictions.csv,
which is generated separately by train_lstm.py (in Colab, where the GPU
and TensorFlow live). This keeps the dashboard lightweight and fast to load.
"""
import sys
import os
import time
import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Allow importing ems_module.py from the src/ folder
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
from ems_module import (
    run_ems_simulation, ems_decision, simulate_load,
    BATTERY_CAPACITY, SOC_MIN, SOC_MAX, GRID_BUY_PRICE, GRID_SELL_PRICE
)

# ---------------------------------------------------------------
# Try to load the real trained model + scalers for LIVE inference.
# This is optional: the dashboard must still work (in replay mode)
# even if TensorFlow or the model file isn't available.
# ---------------------------------------------------------------
MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')
DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
SEQ_LEN = 16

@st.cache_resource
def try_load_live_model():
    try:
        import joblib
        import tensorflow as tf
        model_path = os.path.join(MODEL_DIR, 'solar_lstm_model.keras')
        feat_scaler_path = os.path.join(DATA_DIR, 'feat_scaler.pkl')
        target_scaler_path = os.path.join(DATA_DIR, 'target_scaler.pkl')
        if not (os.path.exists(model_path) and os.path.exists(feat_scaler_path) and os.path.exists(target_scaler_path)):
            return None, None, None
        model = tf.keras.models.load_model(model_path)
        feat_scaler = joblib.load(feat_scaler_path)
        target_scaler = joblib.load(target_scaler_path)
        return model, feat_scaler, target_scaler
    except Exception:
        return None, None, None

live_model, feat_scaler, target_scaler = try_load_live_model()
LIVE_MODEL_AVAILABLE = live_model is not None

st.set_page_config(page_title="Microgrid Energy Optimization", layout="wide", page_icon="\u26A1")

# ---------------------------------------------------------------
# Load data (cached so it doesn't reload on every interaction)
# ---------------------------------------------------------------
@st.cache_data
def load_predictions():
    path = os.path.join(os.path.dirname(__file__), '..', 'data', 'predictions.csv')
    df = pd.read_csv(path, parse_dates=['DATE_TIME'])
    return df

@st.cache_data
def compute_ems(df, use_predicted):
    gen_col = 'PREDICTED_AC_POWER' if use_predicted else 'ACTUAL_AC_POWER'
    return run_ems_simulation(df, generation_col=gen_col)

# ---------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------
st.sidebar.title("\u26A1 Microgrid Control")
st.sidebar.markdown("**AI-Based Microgrid Energy Optimization System**")
st.sidebar.divider()

predictions_df = load_predictions()

use_predicted = st.sidebar.toggle(
    "Use LSTM Predictions for EMS", value=True,
    help="ON: EMS decisions are driven by the LSTM model's forecast (realistic, production mode).\nOFF: EMS decisions use actual historical generation (for comparison/debugging)."
)

date_range = st.sidebar.date_input(
    "Date range",
    value=(predictions_df['DATE_TIME'].min().date(), predictions_df['DATE_TIME'].max().date()),
    min_value=predictions_df['DATE_TIME'].min().date(),
    max_value=predictions_df['DATE_TIME'].max().date(),
)

st.sidebar.divider()
st.sidebar.markdown("**Battery Parameters**")
st.sidebar.text(f"Capacity: {BATTERY_CAPACITY:,.0f}")
st.sidebar.text(f"Safe range: {SOC_MIN:,.0f} - {SOC_MAX:,.0f}")
st.sidebar.text(f"Grid buy price: {GRID_BUY_PRICE}/unit")
st.sidebar.text(f"Grid sell price: {GRID_SELL_PRICE}/unit")

# ---------------------------------------------------------------
# Filter by date range
# ---------------------------------------------------------------
if isinstance(date_range, tuple) and len(date_range) == 2:
    start, end = date_range
    mask = (predictions_df['DATE_TIME'].dt.date >= start) & (predictions_df['DATE_TIME'].dt.date <= end)
    filtered_df = predictions_df[mask].reset_index(drop=True)
else:
    filtered_df = predictions_df

if len(filtered_df) == 0:
    st.warning("No data in selected date range.")
    st.stop()

ems_results = compute_ems(filtered_df, use_predicted)

# ---------------------------------------------------------------
# Header
# ---------------------------------------------------------------
st.title("AI-Based Microgrid Energy Optimization System")
st.caption("LSTM Solar Forecasting + Rule-Based Energy Management System (EMS)")

# ---------------------------------------------------------------
# Top metric row
# ---------------------------------------------------------------
mae = np.mean(np.abs(filtered_df['ACTUAL_AC_POWER'] - filtered_df['PREDICTED_AC_POWER']))
rmse = np.sqrt(np.mean((filtered_df['ACTUAL_AC_POWER'] - filtered_df['PREDICTED_AC_POWER']) ** 2))
ss_res = np.sum((filtered_df['ACTUAL_AC_POWER'] - filtered_df['PREDICTED_AC_POWER']) ** 2)
ss_tot = np.sum((filtered_df['ACTUAL_AC_POWER'] - filtered_df['ACTUAL_AC_POWER'].mean()) ** 2)
r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0

total_cost = ems_results['cost'].sum()
battery_active_pct = (ems_results['battery_flow'] != 0).mean() * 100
current_soc = ems_results['battery_soc'].iloc[-1]

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Model R\u00b2", f"{r2:.3f}")
c2.metric("RMSE", f"{rmse:,.0f}")
c3.metric("Net Grid Cost", f"{total_cost:,.0f}")
c4.metric("Battery Active", f"{battery_active_pct:.1f}%")
c5.metric("Current Battery SOC", f"{current_soc/BATTERY_CAPACITY*100:.0f}%")

st.divider()

# ---------------------------------------------------------------
# Forecast chart
# ---------------------------------------------------------------
st.subheader("Solar Generation: Actual vs Predicted")
fig1 = go.Figure()
fig1.add_trace(go.Scatter(x=filtered_df['DATE_TIME'], y=filtered_df['ACTUAL_AC_POWER'],
                           name='Actual', line=dict(color='#1A2E35', width=1.5)))
fig1.add_trace(go.Scatter(x=filtered_df['DATE_TIME'], y=filtered_df['PREDICTED_AC_POWER'],
                           name='Predicted (LSTM)', line=dict(color='#02C39A', width=1.5)))
fig1.update_layout(height=350, margin=dict(l=10, r=10, t=10, b=10),
                    xaxis_title="Time", yaxis_title="AC Power", hovermode="x unified")
st.plotly_chart(fig1, use_container_width=True)

# ---------------------------------------------------------------
# Generation vs Load + Battery SOC
# ---------------------------------------------------------------
col1, col2 = st.columns(2)

with col1:
    st.subheader("Generation vs Load Demand")
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=ems_results['DATE_TIME'], y=ems_results['GENERATION'],
                               name='Generation', line=dict(color='#F4A261')))
    fig2.add_trace(go.Scatter(x=ems_results['DATE_TIME'], y=ems_results['LOAD'],
                               name='Load Demand', line=dict(color='#028090')))
    fig2.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified")
    st.plotly_chart(fig2, use_container_width=True)

with col2:
    st.subheader("Battery State of Charge")
    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(x=ems_results['DATE_TIME'], y=ems_results['battery_soc'],
                               name='Battery SOC', line=dict(color='#00A896'), fill='tozeroy'))
    fig3.add_hline(y=SOC_MIN, line_dash="dash", line_color="red", annotation_text="Min SOC")
    fig3.add_hline(y=SOC_MAX, line_dash="dash", line_color="red", annotation_text="Max SOC")
    fig3.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig3, use_container_width=True)

# ---------------------------------------------------------------
# EMS Decision timeline + action distribution
# ---------------------------------------------------------------
st.subheader("EMS Decisions")
col3, col4 = st.columns([2, 1])

with col3:
    action_colors = {
        'CHARGE_BATTERY': '#02C39A',
        'CHARGE_BATTERY + SELL_TO_GRID': '#00A896',
        'SELL_TO_GRID': '#028090',
        'DISCHARGE_BATTERY': '#F4A261',
        'DISCHARGE_BATTERY + BUY_FROM_GRID': '#E76F51',
        'BUY_FROM_GRID': '#D62828',
    }
    fig4 = go.Figure()
    for action, color in action_colors.items():
        sub = ems_results[ems_results['action'] == action]
        if len(sub) > 0:
            fig4.add_trace(go.Scatter(
                x=sub['DATE_TIME'], y=[1] * len(sub), mode='markers',
                marker=dict(color=color, size=6), name=action
            ))
    fig4.update_layout(height=250, margin=dict(l=10, r=10, t=10, b=10),
                        yaxis=dict(visible=False), showlegend=True,
                        legend=dict(orientation="h", yanchor="bottom", y=1.02))
    st.plotly_chart(fig4, use_container_width=True)

with col4:
    st.markdown("**Action Distribution**")
    action_counts = ems_results['action'].value_counts()
    st.dataframe(action_counts, use_container_width=True)

# ---------------------------------------------------------------
# LIVE DATA FEED SECTION
# ---------------------------------------------------------------
st.divider()
st.header("\U0001F534 Live Data Feed")

if LIVE_MODEL_AVAILABLE:
    st.success("Trained LSTM model loaded \u2014 live predictions use the real model.")
else:
    st.warning(
        "Trained model not found in `models/solar_lstm_model.keras`. "
        "Live streaming below will still work using historical data, but the "
        "manual sensor input will use a simplified fallback estimate instead "
        "of the real LSTM. Copy your trained model into the `models/` folder "
        "to enable full live inference."
    )

tab1, tab2 = st.tabs(["\u23F1\uFE0F Real-Time Processing Engine", "\U0001F39B\uFE0F Manual Sensor Input"])

# -----------------------------------------------------------
# TAB 1: TRUE real-time processing engine.
# Uses st.fragment(run_every=...) so this section refreshes itself
# on a timer, independent of the rest of the app - each tick pulls
# in one new "sensor reading", runs it through feature construction,
# prediction, and EMS decision-making, automatically.
# -----------------------------------------------------------
with tab1:
    st.caption(
        "This section ticks on its own timer, simulating a live sensor feed. "
        "Each tick, a new reading is pulled in and automatically processed "
        "through the full pipeline: feature construction \u2192 prediction \u2192 EMS decision."
    )

    if 'rt_running' not in st.session_state:
        st.session_state.rt_running = False
    if 'rt_pointer' not in st.session_state:
        st.session_state.rt_pointer = 0
    if 'rt_soc' not in st.session_state:
        st.session_state.rt_soc = BATTERY_CAPACITY * 0.5
    if 'rt_buffer' not in st.session_state:
        st.session_state.rt_buffer = []

    ctrl1, ctrl2, ctrl3 = st.columns(3)
    if ctrl1.button("\u25B6 Start Real-Time Processing", type="primary", disabled=st.session_state.rt_running):
        st.session_state.rt_running = True
        st.rerun()
    if ctrl2.button("\u23F8 Pause", disabled=not st.session_state.rt_running):
        st.session_state.rt_running = False
        st.rerun()
    if ctrl3.button("\u21BA Reset"):
        st.session_state.rt_running = False
        st.session_state.rt_pointer = 0
        st.session_state.rt_soc = BATTERY_CAPACITY * 0.5
        st.session_state.rt_buffer = []
        st.rerun()

    status_label = "\U0001F7E2 LIVE - processing every 2s" if st.session_state.rt_running else "\u26AA Paused"
    st.markdown(f"**Status:** {status_label}")

    @st.fragment(run_every="2s")
    def real_time_tick():
        source_df = ems_results  # already has GENERATION, LOAD, DATE_TIME

        if st.session_state.rt_running:
            # ---- INGEST: pull in the next "new" reading ----
            idx = st.session_state.rt_pointer % len(source_df)
            row = source_df.iloc[idx]

            # ---- PROCESS: feature construction already done upstream
            #      (HOUR, LOAD_DEMAND); here we run the decision step,
            #      which is the live "inference + decision" stage ----
            outcome = ems_decision(row['GENERATION'], row['LOAD'], st.session_state.rt_soc)
            st.session_state.rt_soc = outcome['battery_soc']

            # ---- STORE: append to rolling buffer, keep last 30 ----
            st.session_state.rt_buffer.append({
                'time': row['DATE_TIME'],
                'generation': row['GENERATION'],
                'load': row['LOAD'],
                'battery_soc': outcome['battery_soc'],
                'action': outcome['action'],
            })
            st.session_state.rt_buffer = st.session_state.rt_buffer[-30:]
            st.session_state.rt_pointer += 1

        buf = pd.DataFrame(st.session_state.rt_buffer)

        if len(buf) == 0:
            st.info("Click 'Start Real-Time Processing' to begin ingesting live readings.")
            return

        latest = buf.iloc[-1]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Last Ingested", latest['time'].strftime("%d %b, %H:%M"))
        m2.metric("Generation", f"{latest['generation']:,.0f}")
        m3.metric("Battery SOC", f"{latest['battery_soc']:,.0f} ({latest['battery_soc']/BATTERY_CAPACITY*100:.0f}%)")
        m4.metric("EMS Action", latest['action'])

        fig_rt = go.Figure()
        fig_rt.add_trace(go.Scatter(x=buf['time'], y=buf['generation'], name='Generation', line=dict(color='#F4A261')))
        fig_rt.add_trace(go.Scatter(x=buf['time'], y=buf['load'], name='Load', line=dict(color='#028090')))
        fig_rt.add_trace(go.Scatter(x=buf['time'], y=buf['battery_soc'], name='Battery SOC',
                                     line=dict(color='#02C39A', dash='dot'), yaxis='y2'))
        fig_rt.update_layout(
            height=320, margin=dict(l=10, r=10, t=10, b=10),
            yaxis=dict(title="Power"), yaxis2=dict(title="Battery SOC", overlaying='y', side='right'),
            legend=dict(orientation="h", yanchor="bottom", y=1.02)
        )
        st.plotly_chart(fig_rt, use_container_width=True)

        st.markdown("**Recent Processed Readings**")
        st.dataframe(buf[::-1].reset_index(drop=True), use_container_width=True, height=200)

    real_time_tick()

# -----------------------------------------------------------
# TAB 2: Manual sensor input - user enters a fresh reading and
# gets an instant prediction + EMS decision.
# -----------------------------------------------------------
with tab2:
    st.caption(
        "Enter a new sensor reading manually (as if it just arrived from the field) "
        "and see the model's forecast and the EMS decision for it, instantly."
    )

    with st.form("manual_reading_form"):
        f1, f2, f3, f4 = st.columns(4)
        irradiation = f1.number_input("Irradiation", min_value=0.0, max_value=1.3, value=0.65, step=0.01)
        module_temp = f2.number_input("Module Temp (\u00b0C)", min_value=0.0, max_value=75.0, value=45.0, step=0.5)
        ambient_temp = f3.number_input("Ambient Temp (\u00b0C)", min_value=0.0, max_value=50.0, value=30.0, step=0.5)
        hour = f4.number_input("Hour of Day", min_value=0.0, max_value=23.75, value=13.0, step=0.25)
        current_soc_input = st.slider(
            "Current Battery SOC (%)", min_value=10, max_value=90,
            value=int(current_soc / BATTERY_CAPACITY * 100)
        )
        submitted = st.form_submit_button("\u26A1 Get Live Prediction + EMS Decision")

    if submitted:
        if LIVE_MODEL_AVAILABLE:
            # Build a real input sequence: last (SEQ_LEN - 1) actual readings + this new manual one
            recent = predictions_df.tail(SEQ_LEN - 1)
            hist = pd.read_csv(os.path.join(DATA_DIR, 'plant1_merged.csv'), parse_dates=['DATE_TIME'])
            hist = hist.sort_values('DATE_TIME').tail(SEQ_LEN - 1)
            hist_features = hist[['IRRADIATION', 'MODULE_TEMPERATURE', 'AMBIENT_TEMPERATURE']].copy()
            hist_features['HOUR'] = hist['DATE_TIME'].dt.hour

            new_row = pd.DataFrame([{
                'IRRADIATION': irradiation, 'MODULE_TEMPERATURE': module_temp,
                'AMBIENT_TEMPERATURE': ambient_temp, 'HOUR': hour
            }])
            seq_input = pd.concat([hist_features, new_row], ignore_index=True)

            scaled_seq = feat_scaler.transform(seq_input[['IRRADIATION', 'MODULE_TEMPERATURE', 'AMBIENT_TEMPERATURE', 'HOUR']])
            scaled_seq = scaled_seq.reshape(1, SEQ_LEN, 4)

            pred_scaled = live_model.predict(scaled_seq, verbose=0)
            predicted_power = target_scaler.inverse_transform(pred_scaled)[0][0]
            source_label = "LSTM Model (real inference)"
        else:
            # Fallback: simple physics-informed estimate, clearly labeled as NOT the trained model
            predicted_power = irradiation * 29000  # rough scale match to observed max output
            source_label = "Fallback estimate (NOT the trained LSTM \u2014 model file missing)"

        load_estimate = simulate_load(np.array([hour]), seed=None)[0]
        battery_soc_actual = current_soc_input / 100 * BATTERY_CAPACITY
        outcome = ems_decision(predicted_power, load_estimate, battery_soc_actual)

        st.markdown(f"**Prediction source:** {source_label}")
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Predicted Generation", f"{predicted_power:,.0f}")
        r2.metric("Estimated Load", f"{load_estimate:,.0f}")
        r3.metric("EMS Action", outcome['action'])
        r4.metric("New Battery SOC", f"{outcome['battery_soc']:,.0f} ({outcome['battery_soc']/BATTERY_CAPACITY*100:.0f}%)")

        if outcome['grid_buy'] > 0:
            st.error(f"Buying {outcome['grid_buy']:,.0f} units from grid \u2014 cost: {outcome['cost']:,.2f}")
        elif outcome['grid_sell'] > 0:
            st.success(f"Selling {outcome['grid_sell']:,.0f} units to grid \u2014 revenue: {-outcome['cost']:,.2f}")
        else:
            st.info("Battery fully absorbing the imbalance \u2014 no grid interaction needed this step.")

# ---------------------------------------------------------------
# Live "current timestep" simulator
# ---------------------------------------------------------------
st.divider()
st.subheader("Live Timestep Simulator")
st.caption("Move the slider to inspect the EMS decision at any point in time \u2014 useful for walking through the logic during your viva.")

idx = st.slider("Timestep", 0, len(ems_results) - 1, len(ems_results) // 2)
row = ems_results.iloc[idx]

lc1, lc2, lc3, lc4, lc5 = st.columns(5)
lc1.metric("Time", row['DATE_TIME'].strftime("%d %b, %H:%M"))
lc2.metric("Generation", f"{row['GENERATION']:,.0f}")
lc3.metric("Load", f"{row['LOAD']:,.0f}")
lc4.metric("Battery SOC", f"{row['battery_soc']:,.0f} ({row['battery_soc']/BATTERY_CAPACITY*100:.0f}%)")
lc5.metric("Action", row['action'])

st.divider()
st.caption("AI-Based Microgrid Energy Optimization System \u2014 B.Tech Minor Project")
