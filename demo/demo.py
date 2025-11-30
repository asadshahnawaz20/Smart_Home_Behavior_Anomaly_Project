
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model


#  Load trained model
# -----------------------------
MODEL_PATH = 'model/smart_home_model.keras'
model = load_model(MODEL_PATH)
print("Model loaded successfully.")


# Load sample sensor data
# -----------------------------
DATA_FILE = 'data_separted_by_sensor/sensor_301.csv'  
df = pd.read_csv(DATA_FILE, header=None)

# Keep only first 4 columns
df = df.iloc[:, :4]
df.columns = ['timestamp', 'sensor', 'value', 'type']


# Preprocessing
# -----------------------------

# Convert timestamp
df['timestamp'] = pd.to_datetime(df['timestamp'])

# Convert ON/OFF and other states to numeric
value_map = {
    'ON': 1, 'OFF': 0,
    'OPEN': 1, 'CLOSE': 0,
    'PRESENT': 1, 'ABSENT': 0
}
df['value'] = df['value'].replace(value_map)

# For any value still not numeric → set to 0
df['value'] = pd.to_numeric(df['value'], errors='coerce').fillna(0)

# Extract time features
df['hour'] = df['timestamp'].dt.hour
df['minute'] = df['timestamp'].dt.minute
df['weekday'] = df['timestamp'].dt.weekday
df['day'] = df['timestamp'].dt.day

# Encode sensors
sensor_map = {name: idx for idx, name in enumerate(df['sensor'].unique())}
df['sensor_id'] = df['sensor'].map(sensor_map)

# Features in same order as training
features = ['sensor_id', 'value', 'hour', 'minute', 'weekday', 'day']

# Convert to numeric
df[features] = df[features].apply(pd.to_numeric, errors='coerce').fillna(0)

# Convert to float32 NumPpy array
data = df[features].astype(np.float32).values
print("Data dtype:", data.dtype)


# Create LSTM sequences
# -----------------------------
SEQ_LENGTH = 50
X_demo = []

for i in range(len(data) - SEQ_LENGTH):
    X_demo.append(data[i:i + SEQ_LENGTH])

X_demo = np.array(X_demo, dtype=np.float32)
print(f"Input shape for prediction: {X_demo.shape}")


# Predict anomalies
# -----------------------------
predictions = model.predict(X_demo, verbose=0)
predictions = (predictions > 0.5).astype(int)

print("Predictions completed.")
print("Sample predictions (0=normal, 1=anomaly):")
print(predictions[:20])
