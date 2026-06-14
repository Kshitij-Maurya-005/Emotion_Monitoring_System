import joblib
from data_preprocessing import preprocess_live_ecg
from collections import Counter

def predict_emotion():
    model = joblib.load('models/ecg_emotion_model.pkl')
    X_scaled = preprocess_live_ecg()
    predictions = model.predict(X_scaled)

    print("🧠 Emotion Predictions (Window-wise):")
    for i, pred in enumerate(predictions):
        print(f"  ➤ Window {i+1}: {pred}")

    most_common = Counter(predictions).most_common(1)[0][0]
    return most_common

if __name__ == "__main__":
    emotion = predict_emotion()
    print("Detected Emotion:", emotion)
