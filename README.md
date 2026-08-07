# AI-Based Microgrid Energy Optimization System

LSTM solar generation forecasting + rule-based Energy Management System (EMS)
+ interactive Streamlit dashboard.

## Folder Structure
```
final_app/
|-- data/
|   |-- plant1_merged.csv       # cleaned, merged generation + weather data
|   |-- predictions.csv         # LSTM model output (generated in Colab, read by dashboard)
|-- src/
|   |-- preprocess.py           # cleaning, scaling, sequence creation
|   |-- train_lstm.py           # LSTM model definition, training, evaluation, export
|   |-- ems_module.py           # reusable EMS decision logic (no TensorFlow dependency)
|-- app/
|   |-- app.py                  # Streamlit dashboard
|-- requirements.txt
|-- README.md
```

## How to Run (two environments, by design)

**Why two environments?** Training needs TensorFlow + GPU (Colab). The
dashboard only needs to read a CSV and run lightweight logic - keeping it
separate makes the dashboard fast and easy to run anywhere, including a
laptop with no GPU.

### Step 1 - Train the model (Google Colab, one-time or whenever retraining)
1. Upload `src/preprocess.py`, `src/train_lstm.py`, and `data/plant1_merged.csv` to Colab.
2. Run `preprocess.py` first (creates X_train.npy, X_test.npy, scalers, etc).
3. Run `train_lstm.py` (trains the model, evaluates it, and exports three files:
   `solar_lstm_model.keras`, `predictions.csv`, and the scalers are reused from Step 2).
4. Download `predictions.csv` and place it in `data/predictions.csv`, replacing
   the placeholder that ships with this repo.
5. Download `solar_lstm_model.keras` and place it in `models/solar_lstm_model.keras`,
   and copy `feat_scaler.pkl` / `target_scaler.pkl` into `data/` as well - this
   enables the dashboard's **live prediction** feature (Step 2 below explains why).

### Step 2 - Run the dashboard (locally, or wherever you present from)
```bash
pip install -r requirements.txt
cd app
streamlit run app.py
```
Opens at `http://localhost:8501`.

## Live Data Feed (new)
The dashboard now includes a **Live Data Feed** section with two modes:
- **Simulated Live Stream** - replays recent readings one at a time (with a
  short delay between each), as if they were arriving live from the plant.
  Works with just `predictions.csv` - no model file needed.
- **Manual Sensor Input** - type in a fresh reading (irradiation, temperatures,
  hour) and get an instant forecast + EMS decision.
  - If `models/solar_lstm_model.keras` + the scalers are present, this runs
    **real LSTM inference** using your actual trained model.
  - If not present, it falls back to a simple estimate (clearly labeled as
    such in the UI) so the feature still works for demos, just without the
    real model's accuracy.

## Data Leakage Audit

Every claim below was verified programmatically, not just by inspection -
see `audit_log.txt` for the actual verification output.

| Check | Result |
|---|---|
| Chronological train/test split (no shuffling) | PASS - train period ends strictly before test period begins |
| `DC_POWER` excluded from model features | PASS - correlates 0.9999 with target (`AC_POWER`), would leak the label |
| Scaler (`MinMaxScaler`) fit only on training data | PASS - test data uses `.transform()` only, never `.fit()` |
| Sequence construction has no future leakage | PASS - by construction, each sequence's target timestep always comes strictly after its input window |

## Key Design Assumptions (state these explicitly in your report)
- Load demand is **simulated** (residential-style curve), since the dataset
  has no real demand/load column.
- Battery capacity, charge/discharge rate limits, and grid tariff prices are
  **assumed values**, documented in `src/ems_module.py`.
- Trained on a single plant/location, 34 days of data - no seasonal coverage.

## Known Limitations / Future Scope
- Extend training data across seasons for better generalization.
- Replace simulated load with real smart-meter data if available.
- Integrate a live weather API instead of static historical weather.
- Explore battery sizing optimization and reinforcement-learning-based EMS.
