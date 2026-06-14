# ecg_model_train.py
# Located in: src/ecg_model_train.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

# Path to dataset
data_path = os.path.join('data', 'mitbih_train.csv')
df = pd.read_csv(data_path)

# Separate features and labels (assuming last column is label)
X = df.iloc[:, :-1]  # all columns except last
y = df.iloc[:, -1]   # last column is the target

# Split dataset into train and test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Initialize model
model = RandomForestClassifier(n_estimators=100, random_state=42)

print("\n[INFO] Training model...")
model.fit(X_train, y_train)

# Evaluate
print("\n[INFO] Evaluating model...")
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\n[RESULT] Accuracy: {acc:.4f}")
print("\n[CLASSIFICATION REPORT]:")
print(classification_report(y_test, y_pred))

# Save model
model_path = os.path.join('models', 'ecg_emotion_model.pkl')
joblib.dump(model, model_path)
print(f"\n[INFO] Model saved to {model_path}")
