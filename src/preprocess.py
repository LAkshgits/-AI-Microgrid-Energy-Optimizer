"""
Preprocessing Script (v2)
Microgrid Energy Optimization Project

Same as before, but now also saves the DATE_TIME values aligned with each
test sequence, so the dashboard can plot predictions against real dates.
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import joblib

df = pd.read_csv('data/plant1_merged.csv', parse_dates=['DATE_TIME'])
df = df.sort_values('DATE_TIME').reset_index(drop=True)

df['HOUR'] = df['DATE_TIME'].dt.hour

features = ['IRRADIATION', 'MODULE_TEMPERATURE', 'AMBIENT_TEMPERATURE', 'HOUR']
target = 'AC_POWER'

model_df = df[['DATE_TIME'] + features + [target]].copy()

split_idx = int(len(model_df) * 0.8)
train_df = model_df.iloc[:split_idx].reset_index(drop=True)
test_df = model_df.iloc[split_idx:].reset_index(drop=True)

feat_scaler = MinMaxScaler()
target_scaler = MinMaxScaler()

train_features_scaled = feat_scaler.fit_transform(train_df[features])
test_features_scaled = feat_scaler.transform(test_df[features])

train_target_scaled = target_scaler.fit_transform(train_df[[target]])
test_target_scaled = target_scaler.transform(test_df[[target]])

def create_sequences(features_data, target_data, timestamps, seq_len):
    X, y, ts = [], [], []
    for i in range(len(features_data) - seq_len):
        X.append(features_data[i:i+seq_len])
        y.append(target_data[i+seq_len])
        ts.append(timestamps[i+seq_len])   # timestamp of the TARGET step, not the input window
    return np.array(X), np.array(y), np.array(ts)

SEQ_LEN = 16

X_train, y_train, _ = create_sequences(
    train_features_scaled, train_target_scaled, train_df['DATE_TIME'].values, SEQ_LEN
)
X_test, y_test, test_timestamps = create_sequences(
    test_features_scaled, test_target_scaled, test_df['DATE_TIME'].values, SEQ_LEN
)

print("X_train:", X_train.shape, " X_test:", X_test.shape)
print("test_timestamps:", test_timestamps.shape, test_timestamps[0], "to", test_timestamps[-1])

np.save('data/X_train.npy', X_train)
np.save('data/y_train.npy', y_train)
np.save('data/X_test.npy', X_test)
np.save('data/y_test.npy', y_test)
np.save('data/test_timestamps.npy', test_timestamps)
joblib.dump(feat_scaler, 'data/feat_scaler.pkl')
joblib.dump(target_scaler, 'data/target_scaler.pkl')

print("All preprocessing artifacts saved (including test_timestamps.npy).")
