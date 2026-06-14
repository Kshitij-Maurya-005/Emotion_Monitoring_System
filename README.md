# Emotion Monitoring System

A real-time multimodal emotion detection system that combines:

- 🎥 Facial Emotion Recognition (FER)
- ❤️ ECG Signal Analysis (AD8232 + Arduino)
- 📈 Live ECG Visualization
- 🧠 ECG-based Emotion Prediction using Machine Learning
- 🖥️ PyQt5 Dashboard Interface

The system performs emotion monitoring using both facial expressions and physiological signals to provide a more robust emotion assessment.

---

## Features

### Facial Emotion Detection
- Real-time webcam feed
- Face detection
- Emotion recognition using FER
- Smooth emotion tracking
- Bounding box visualization

### ECG Emotion Detection
- Live ECG acquisition from Arduino
- Real-time ECG plotting
- ECG signal preprocessing
- Machine Learning based emotion prediction

### Dashboard
- Live webcam feed
- Live ECG graph
- Face emotion display
- ECG emotion display
- Overall emotion indicator
- Single-window PyQt interface

---

## Project Structure

```text
emotion_monitoring_project/
│
├── data/
│   └── live_data_log.csv
│
├── models/
│   └── ecg_emotion_model.pkl
│
├── src/
│   ├── main_gui.py
│   ├── face_emotion.py
│   ├── emotion_predictor.py
│   ├── data_preprocessing.py
│   ├── arduino_reader.py
│   ├── ecg_model_train.py
│   └── ...
│
├── run_project.py
├── requirements.txt
└── README.md
```

---

## Hardware Requirements

### Components

- Arduino Uno/Nano
- AD8232 ECG Sensor
- ECG Electrodes
- USB Cable
- Webcam

### AD8232 Connections

| AD8232 | Arduino |
|----------|----------|
| OUTPUT | A0 |
| LO+ | D10 |
| LO- | D11 |
| 3.3V | 3.3V |
| GND | GND |

---

## Software Requirements

- Python 3.10+
- Arduino IDE
- Windows 10/11

---

## Installation

### 1. Clone Repository

```bash
git clone <repository_url>
cd emotion_monitoring_project
```

### 2. Create Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate Environment

Windows:

```bash
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Project

### Start GUI

```bash
python run_project.py
```

---

## ECG Data Collection

Upload Arduino code:

```cpp
void setup() {
  Serial.begin(9600);
  pinMode(10, INPUT);
  pinMode(11, INPUT);
}

void loop() {

  if ((digitalRead(10) == 1) || (digitalRead(11) == 1)) {
    Serial.println("!");
  }

  else {
    int ecg = analogRead(A0);
    Serial.println(ecg);
  }

  delay(1);
}
```

---

## Machine Learning Model

### ECG Emotion Classification

Algorithm:
- Random Forest Classifier

Pipeline:
1. ECG Collection
2. Signal Preprocessing
3. Window Extraction
4. Feature Scaling
5. Model Prediction

---

## Dashboard Preview

The dashboard displays:

- Webcam Feed
- Facial Emotion
- ECG Signal Plot
- ECG Emotion
- Overall Emotion

---

## Future Improvements

- Deep Learning ECG Models
- HRV Feature Extraction
- Emotion Fusion Network
- Cloud Storage
- Mobile App Integration
- Session Recording

---

## Technologies Used

- Python
- PyQt5
- OpenCV
- FER
- TensorFlow
- Scikit-learn
- NumPy
- Pandas
- PyQtGraph
- Arduino
- AD8232

---

## Author

Kshitij Maurya

Emotion Monitoring System Project