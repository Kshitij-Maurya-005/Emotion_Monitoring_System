import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def preprocess_live_ecg(file_path='data/live_data_log.csv', window_size=187):
    """
    Reads ECG data from a CSV, splits it into fixed-size windows, and scales the features.
    Returns a 2D NumPy array of scaled windows.
    """

    # Step 1: Load the live ECG data
    try:
        df = pd.read_csv(file_path)
        signal = df['ecg_value'].values
    except Exception as e:
        print(f"[ERROR] Failed to read ECG data: {e}")
        return np.array([])

    # Step 2: Split into windows
    windows = []
    for i in range(0, len(signal) - window_size + 1, window_size):
        window = signal[i:i + window_size]
        windows.append(window)

    if not windows:
        print("[WARNING] No valid ECG windows found.")
        return np.array([])

    X = np.array(windows)

    # Step 3: Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled

# Test the function independently
if __name__ == "__main__":
    features = preprocess_live_ecg()
    print("✅ Processed ECG feature shape:", features.shape)
