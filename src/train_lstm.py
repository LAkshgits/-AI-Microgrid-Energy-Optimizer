"""
Solar Power Generation Forecasting using LSTM
Microgrid Energy Optimization Project

Run this in Google Colab. Before running, upload these 6 files
(generated in preprocessing) to your Colab session:
  X_train.npy, y_train.npy, X_test.npy, y_test.npy,
  feat_scaler.pkl, target_scaler.pkl
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ---------------------------------------------------------------
# STEP 1: Load preprocessed data (created earlier in preprocessing step)
# ---------------------------------------------------------------
X_train = np.load('X_train.npy')
y_train = np.load('y_train.npy')
X_test = np.load('X_test.npy')
y_test = np.load('y_test.npy')
test_timestamps = np.load('test_timestamps.npy', allow_pickle=True)
target_scaler = joblib.load('target_scaler.pkl')

print("X_train shape:", X_train.shape)   # (samples, timesteps, features)
print("y_train shape:", y_train.shape)

# ---------------------------------------------------------------
# STEP 2: Build the LSTM model
# ---------------------------------------------------------------
# Sequential = layers stacked one after another, simplest way to build a model.
def build_lstm_model(input_shape):
    model = Sequential([
        # First LSTM layer: 64 units = 64 "memory cells" learning patterns.
        # return_sequences=True because we're stacking another LSTM after this one
        # (the next LSTM layer needs a full sequence as input, not just the last output).
        LSTM(64, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),  # randomly "turns off" 20% of neurons during training to prevent overfitting

        # Second LSTM layer: return_sequences=False because this is the LAST LSTM layer -
        # we only need its final summarized output, not the full sequence.
        LSTM(32, return_sequences=False),
        Dropout(0.2),

        # Dense layer: standard fully-connected layer to further process features
        Dense(16, activation='relu'),

        # Output layer: 1 neuron = 1 predicted value (AC_POWER), no activation
        # because this is regression (predicting a continuous number, not a class).
        Dense(1)
    ])

    model.compile(
        optimizer='adam',       # adaptive optimizer, good default choice for most problems
        loss='mse',              # Mean Squared Error - standard loss for regression
        metrics=['mae']           # Mean Absolute Error - easier to interpret alongside MSE
    )
    return model

model = build_lstm_model(input_shape=(X_train.shape[1], X_train.shape[2]))
model.summary()

# ---------------------------------------------------------------
# STEP 3: Train the model
# ---------------------------------------------------------------
# EarlyStopping: if validation loss doesn't improve for 5 epochs straight,
# stop training and restore the best weights seen so far.
# This prevents overfitting AND saves time - exactly what we need in a 3-day timeline.
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)

history = model.fit(
    X_train, y_train,
    validation_split=0.1,     # holds out 10% of training data to monitor overfitting during training
    epochs=50,                # upper limit - EarlyStopping will likely stop earlier
    batch_size=32,
    callbacks=[early_stop],
    verbose=1
)

# ---------------------------------------------------------------
# STEP 4: Plot training history (include this in your report!)
# ---------------------------------------------------------------
plt.figure(figsize=(10, 5))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Training History')
plt.xlabel('Epoch')
plt.ylabel('Loss (MSE)')
plt.legend()
plt.savefig('training_history.png', dpi=110)
plt.show()

# ---------------------------------------------------------------
# STEP 5: Evaluate on test set
# ---------------------------------------------------------------
y_pred_scaled = model.predict(X_test)

# Inverse transform back to real AC_POWER units (undo the 0-1 scaling)
y_pred = target_scaler.inverse_transform(y_pred_scaled)
y_actual = target_scaler.inverse_transform(y_test)

rmse = np.sqrt(mean_squared_error(y_actual, y_pred))
mae = mean_absolute_error(y_actual, y_pred)
r2 = r2_score(y_actual, y_pred)

print(f"\n--- TEST SET RESULTS (real AC_POWER units) ---")
print(f"RMSE: {rmse:.2f}")
print(f"MAE:  {mae:.2f}")
print(f"R2 Score: {r2:.4f}")

# ---------------------------------------------------------------
# STEP 6: Plot Predicted vs Actual (your most important report/viva graph)
# ---------------------------------------------------------------
plt.figure(figsize=(14, 6))
plt.plot(y_actual, label='Actual AC Power', color='navy')
plt.plot(y_pred, label='Predicted AC Power', color='orangered', alpha=0.7)
plt.title('LSTM Forecast: Predicted vs Actual Solar Power Output')
plt.xlabel('Time Step (15-min intervals)')
plt.ylabel('AC Power')
plt.legend()
plt.savefig('predicted_vs_actual.png', dpi=110)
plt.show()

# ---------------------------------------------------------------
# STEP 7: Save the trained model for deployment
# ---------------------------------------------------------------
model.save('solar_lstm_model.keras')   # modern Keras 3 format - use this, not the old .h5
print("\nModel saved as solar_lstm_model.keras")

# ---------------------------------------------------------------
# STEP 8: Export predictions.csv - the bridge file for the Streamlit dashboard
# ---------------------------------------------------------------
# The dashboard does NOT need TensorFlow installed - it just reads this CSV.
# This keeps the deployed app lightweight and avoids re-running the model
# every time the dashboard opens.
predictions_df = pd.DataFrame({
    'DATE_TIME': pd.to_datetime(test_timestamps),
    'ACTUAL_AC_POWER': y_actual.flatten(),
    'PREDICTED_AC_POWER': y_pred.flatten()
})
predictions_df.to_csv('predictions.csv', index=False)
print("Saved predictions.csv -", predictions_df.shape[0], "rows")
print(predictions_df.head())
