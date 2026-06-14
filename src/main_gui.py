# src/main_gui.py
import os, sys, time, csv, threading
from collections import deque

import numpy as np
import pandas as pd
import cv2
from fer import FER
import joblib

from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtWidgets import QGraphicsDropShadowEffect
import pyqtgraph as pg

# ------- CONFIG -------
SERIAL_PORT = os.environ.get("ECG_COM", "COM3")
BAUD_RATE   = 9600
USE_SERIAL  = True
CSV_PATH    = os.path.join("data", "live_data_log.csv")
MODEL_PATH  = os.path.join("models", "ecg_emotion_model.pkl")
ECG_WINDOW  = 187
PLOT_BUFFER = 2000
CAM_INDEX   = 0

try:
    import serial
except Exception:
    serial = None
    USE_SERIAL = False

def map_class_to_emotion(c):
    mapping = {0: "Calm/Neutral", 1: "Stress/Anxious", 2: "Aroused/Excited", 3: "Other"}
    try: return mapping.get(int(c), str(c))
    except Exception: return str(c)


# ------- ECG READER THREAD -------
class ECGReader(threading.Thread):
    def __init__(self, buffer_deque: deque):
        super().__init__(daemon=True)
        self.buffer = buffer_deque
        self._stop = threading.Event()

    def run(self):
        ser = None
        if USE_SERIAL and serial is not None:
            try:
                ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
                print(f"[ECG] Serial connected: {SERIAL_PORT} @ {BAUD_RATE}")
            except Exception as e:
                print(f"[ECG] Serial failed: {e} → CSV fallback.")
                ser = None

        if ser:
            while not self._stop.is_set():
                try:
                    line = ser.readline().decode("utf-8", errors="ignore").strip()
                    if not line or line == "!" or not line.isdigit():
                        continue
                    val = int(line)
                    self.buffer.append(val)
                    self._append_csv(val)
                except Exception:
                    pass
            try: ser.close()
            except Exception: pass
        else:
            last_len = 0
            while not self._stop.is_set():
                try:
                    if os.path.exists(CSV_PATH):
                        df = pd.read_csv(CSV_PATH)
                        vals = df["ecg_value"].astype(int).values
                        if len(vals) > last_len:
                            for v in vals[last_len:]:
                                self.buffer.append(int(v))
                            last_len = len(vals)
                    time.sleep(0.05)
                except Exception:
                    time.sleep(0.2)

    def stop(self): self._stop.set()

    def _append_csv(self, val: int):
        try:
            os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
            write_header = not os.path.exists(CSV_PATH)
            with open(CSV_PATH, "a", newline="") as f:
                w = csv.writer(f)
                if write_header: w.writerow(["timestamp", "ecg_value"])
                w.writerow([time.strftime("%H:%M:%S.%f"), val])
        except Exception:
            pass


# ------- MAIN WINDOW -------
class EmotionApp(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Emotion Monitor — Face + ECG")
        self.resize(1280, 780)
        self._apply_dark_style()

        # State
        self.ecg_buffer = deque(maxlen=PLOT_BUFFER)
        self.video = cv2.VideoCapture(CAM_INDEX)
        self.video.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
        self.video.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        # FER + cascade
        self.fer = FER(mtcnn=False)  # set True if your PC is strong
        self.cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

        # face stability
        self.frame_idx = 0
        self.detect_every = 2
        self.on_thr = 0.55
        self.off_thr = 0.45
        self.last_emo = None
        self.last_score = 0.0
        self.smooth_box = None
        self.box_alpha = 0.30
        self.miss_tolerance = 10
        self.miss_count = 0

        # ECG model
        self.model = self._load_model(MODEL_PATH)
        self.ecg_emotion = "—"

        # UI
        self._build_ui()

        # Timers
        self.video_timer = QtCore.QTimer(self); self.video_timer.setInterval(33); self.video_timer.timeout.connect(self.update_video)
        self.plot_timer  = QtCore.QTimer(self); self.plot_timer.setInterval(60); self.plot_timer.timeout.connect(self.update_plot_and_predict)
        self.ecg_thread = None

    # ---------- UI ----------
    def _apply_dark_style(self):
        self.setStyleSheet("""
            QMainWindow { background:#0e1117; color:#e9eef7; }
            QLabel { color:#e9eef7; }
            QPushButton { height:38px; border-radius:10px; padding:6px 14px; }
            QFrame { background:#111723; border:1px solid #1e2636; border-radius:16px; }
            QToolBar { background:#0e1117; spacing:12px; padding:6px; border:0; }
        """)

    def _shadow(self, w, blur=24, dx=0, dy=4, color=QtGui.QColor(0,0,0,110)):
        eff = QGraphicsDropShadowEffect(self)
        eff.setBlurRadius(blur); eff.setOffset(dx, dy); eff.setColor(color)
        w.setGraphicsEffect(eff)

    def _metric_chip(self, title, value):
        box = QtWidgets.QFrame()
        box.setStyleSheet("QFrame{background:#121a2a; border:1px solid #223149; border-radius:12px;}")
        self._shadow(box, blur=20, dy=2)
        lay = QtWidgets.QVBoxLayout(box); lay.setContentsMargins(12,10,12,12); lay.setSpacing(2)
        t = QtWidgets.QLabel(title); t.setStyleSheet("color:#8aa1b4; font-size:12px;")
        v = QtWidgets.QLabel(value); v.setStyleSheet("font-size:20px; font-weight:600;")
        lay.addWidget(t); lay.addWidget(v)
        return box, v

    def _btn(self, text, kind="primary"):
        b = QtWidgets.QPushButton(text)
        if kind == "danger":
            b.setStyleSheet("""QPushButton{background:#c34a4a; color:#fff; border:none;}
                               QPushButton:hover{background:#d15858;}""")
        elif kind == "ghost":
            b.setStyleSheet("""QPushButton{background:transparent; color:#e9eef7; border:1px solid #2a3750;}
                               QPushButton:hover{background:#162033;}""")
        else:
            b.setStyleSheet("""QPushButton{background:#2a6eea; color:#fff; border:none;}
                               QPushButton:hover{background:#3878ec;}""")
        return b

    def _card(self, title_text):
        card = QtWidgets.QFrame()
        self._shadow(card)
        v = QtWidgets.QVBoxLayout(card); v.setContentsMargins(16,14,16,16); v.setSpacing(10)
        title = QtWidgets.QLabel(title_text); title.setStyleSheet("font-size:18px; font-weight:600;")
        v.addWidget(title)
        return card, v

    def _build_ui(self):
        central = QtWidgets.QWidget(); self.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central); root.setContentsMargins(18,18,18,18); root.setSpacing(14)

        # Header
        header = QtWidgets.QHBoxLayout(); header.setSpacing(12)
        title = QtWidgets.QLabel("Emotion Monitoring Dashboard")
        title.setStyleSheet("font-size:28px; font-weight:700; letter-spacing:0.2px;")
        header.addWidget(title, 1)
        self.overall_chip = QtWidgets.QLabel("Overall: —")
        self.overall_chip.setAlignment(QtCore.Qt.AlignCenter)
        self.overall_chip.setMinimumWidth(180); self.overall_chip.setFixedHeight(40)
        self.overall_chip.setStyleSheet("QLabel{padding:6px 14px; border-radius:20px; background:#1a2440; color:#e9eef7; font-weight:600;}")
        header.addWidget(self.overall_chip, 0)
        root.addLayout(header)

        # Toolbar
        toolbar = QtWidgets.QToolBar(); toolbar.setIconSize(QtCore.QSize(18,18))
        root.addWidget(toolbar)
        self.start_btn = self._btn("Start")
        self.clear_btn = self._btn("Clear", kind="ghost")
        self.stop_btn  = self._btn("Stop", kind="danger")
        tool_wrap = QtWidgets.QWidget(); tl = QtWidgets.QHBoxLayout(tool_wrap); tl.setContentsMargins(0,0,0,0); tl.setSpacing(12)
        tl.addWidget(self.start_btn); tl.addWidget(self.clear_btn); tl.addStretch(1); tl.addWidget(self.stop_btn)
        toolbar.addWidget(tool_wrap)

        # Split panes
        split = QtWidgets.QSplitter(QtCore.Qt.Horizontal); split.setHandleWidth(10)
        root.addWidget(split, 1)

        # Left: Webcam
        cam_card, cam_layout = self._card("Webcam — Facial Emotion")
        self.video_lbl = QtWidgets.QLabel()
        self.video_lbl.setMinimumSize(720, 440)
        self.video_lbl.setAlignment(QtCore.Qt.AlignCenter)
        self.video_lbl.setStyleSheet("background:#0b0f18; border-radius:14px;")
        cam_layout.addWidget(self.video_lbl)
        split.addWidget(cam_card)

        # Right: Metrics + Plot
        right_wrap = QtWidgets.QWidget()
        rcol = QtWidgets.QVBoxLayout(right_wrap); rcol.setContentsMargins(0,0,0,0); rcol.setSpacing(14)

        metrics_row = QtWidgets.QHBoxLayout(); metrics_row.setSpacing(14)
        chip1, self.face_val_lbl   = self._metric_chip("Face Emotion", "—")
        chip2, self.face_conf_lbl  = self._metric_chip("Confidence", "—")
        chip3, self.ecg_val_lbl    = self._metric_chip("ECG Emotion", "—")
        chip4, self.samples_lbl    = self._metric_chip("Samples", "0")
        metrics_row.addWidget(chip1); metrics_row.addWidget(chip2)
        metrics_row.addWidget(chip3); metrics_row.addWidget(chip4)
        rcol.addLayout(metrics_row)

        plot_card, plot_layout = self._card("ECG Signal (Live)")
        self.plot = pg.PlotWidget()
        self.plot.setBackground("#0b0f18")
        self.plot.showGrid(x=True, y=True, alpha=0.18)
        self.plot.getAxis('left').setPen(pg.mkPen("#8aa1b4"))
        self.plot.getAxis('bottom').setPen(pg.mkPen("#8aa1b4"))
        self.ecg_curve = self.plot.plot(pen=pg.mkPen(width=2))
        plot_layout.addWidget(self.plot, 1)
        rcol.addWidget(plot_card, 1)

        split.addWidget(right_wrap)
        split.setStretchFactor(0, 6); split.setStretchFactor(1, 4)

        # Actions
        self.start_btn.clicked.connect(self.start_all)
        self.stop_btn.clicked.connect(self.stop_all)
        self.clear_btn.clicked.connect(self.clear_data)

    # ---------- Lifecycle ----------
    def start_all(self):
        if not hasattr(self, "ecg_thread") or self.ecg_thread is None:
            self.ecg_thread = ECGReader(self.ecg_buffer)
            self.ecg_thread.start()
        self.video_timer.start()
        self.plot_timer.start()

    def stop_all(self):
        self.video_timer.stop()
        self.plot_timer.stop()
        if hasattr(self, "ecg_thread") and self.ecg_thread:
            self.ecg_thread.stop()
            self.ecg_thread = None

    def clear_data(self):
        self.ecg_buffer.clear()
        self.ecg_curve.setData([])
        self.samples_lbl.setText("0")
        self.ecg_val_lbl.setText("—")
        self.ecg_emotion = "—"

    def closeEvent(self, e):
        self.stop_all()
        try:
            if self.video and self.video.isOpened():
                self.video.release()
        except Exception:
            pass
        cv2.destroyAllWindows()
        super().closeEvent(e)

    # ---------- Video + face emotion ----------
    def update_video(self):
        ok, frame = self.video.read()
        if not ok: return
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        if self.frame_idx % self.detect_every == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces_haar = self.cascade.detectMultiScale(gray, 1.2, 5, minSize=(60,60))
            try:
                detections = self.fer.detect_emotions(rgb) or []
            except Exception:
                detections = []

            best_emo, best_score, best_box = None, 0.0, None
            for det in detections:
                box = det.get("box", None)
                emos = det.get("emotions", {})
                if box is None or len(emos) == 0:
                    continue
                emo = max(emos, key=emos.get)
                score = float(emos[emo] or 0.0)
                if score > best_score:
                    best_emo, best_score, best_box = emo, score, box

            if best_box is None and len(faces_haar) > 0:
                best_box = tuple(map(int, faces_haar[0]))

            # hysteresis
            if best_emo is not None:
                if self.last_emo is None:
                    if best_score >= self.on_thr:
                        self.last_emo, self.last_score = best_emo, best_score
                else:
                    if best_emo == self.last_emo:
                        self.last_score = 0.7*self.last_score + 0.3*best_score
                    else:
                        if best_score >= self.on_thr or self.last_score < self.off_thr:
                            self.last_emo, self.last_score = best_emo, best_score

            # smooth/hold bbox
            self._ema_box(best_box if best_box is not None else None)

        self.frame_idx += 1

        # draw smoothed bbox
        if self.smooth_box is not None and self.miss_count <= self.miss_tolerance:
            sx, sy, sw, sh = map(int, self.smooth_box)
            cv2.rectangle(frame, (sx, sy), (sx+sw, sy+sh), (80,220,100), 2)
        else:
            self.smooth_box = None

        # overlay emotion
        if self.last_emo:
            txt = f"{self.last_emo} ({self.last_score:.2f})"
            cv2.putText(frame, txt, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (80,220,100), 2)
            self.face_val_lbl.setText(self.last_emo.title())
            self.face_conf_lbl.setText(f"{self.last_score:.2f}")
        else:
            self.face_val_lbl.setText("—")
            self.face_conf_lbl.setText("—")

        # show in QLabel
        disp = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = disp.shape
        qimg = QtGui.QImage(disp.data, w, h, ch*w, QtGui.QImage.Format_RGB888)
        pix = QtGui.QPixmap.fromImage(qimg).scaled(
            self.video_lbl.width(), self.video_lbl.height(),
            QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation
        )
        self.video_lbl.setPixmap(pix)

    # ---------- ECG plot & prediction ----------
    def update_plot_and_predict(self):
        if len(self.ecg_buffer) > 0:
            y = np.array(self.ecg_buffer, dtype=float)
            self.ecg_curve.setData(y)
            self.samples_lbl.setText(str(len(self.ecg_buffer)))

        if len(self.ecg_buffer) >= ECG_WINDOW and self.model is not None:
            window = np.array(list(self.ecg_buffer)[-ECG_WINDOW:], dtype=float).reshape(1, -1)
            try:
                pred = self.model.predict(window)[0]
                self.ecg_emotion = map_class_to_emotion(pred)
                self.ecg_val_lbl.setText(self.ecg_emotion)
            except Exception:
                self.ecg_val_lbl.setText("Error")

        # fusion
        overall = "—"
        if self.last_emo and self.last_score >= 0.55:
            overall = self.last_emo.title()
        elif self.ecg_emotion != "—":
            overall = self.ecg_emotion
        self.overall_chip.setText(f"Overall: {overall}")

    # ---------- helpers ----------
    def _ema_box(self, new_box):
        if new_box is None:
            self.miss_count += 1
            return self.smooth_box
        self.miss_count = 0
        x, y, w, h = map(float, new_box)
        if self.smooth_box is None:
            self.smooth_box = (x, y, w, h)
        else:
            sx, sy, sw, sh = self.smooth_box
            a = self.box_alpha
            self.smooth_box = (a*x + (1-a)*sx,
                               a*y + (1-a)*sy,
                               a*w + (1-a)*sw,
                               a*h + (1-a)*sh)
        return self.smooth_box

    def _load_model(self, path):
        if not os.path.exists(path):
            print(f"[WARN] Model not found: {path} (ECG emotion will be '—').")
            return None
        try:
            m = joblib.load(path)
            n = getattr(m, "n_features_in_", ECG_WINDOW)
            if n != ECG_WINDOW:
                print(f"[WARN] Model expects {n} features, GUI uses {ECG_WINDOW}. Adjust ECG_WINDOW.")
            return m
        except Exception as e:
            print(f"[ERROR] Load model failed: {e}")
            return None


def main():
    app = QtWidgets.QApplication(sys.argv)
    win = EmotionApp()
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
