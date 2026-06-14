# src/pyqt_face_emotion.py
import sys
import cv2
from fer import FER
from PyQt5.QtWidgets import QApplication, QLabel, QWidget, QVBoxLayout
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import QTimer, Qt

class FaceEmotionApp(QWidget):
    def __init__(self, cam_index=0, use_mtcnn=False):
        super().__init__()
        self.setWindowTitle("😊 Face Emotion (PyQt + FER)")
        self.resize(960, 600)

        # ---------- UI ----------
        layout = QVBoxLayout(self)
        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet("background:#0f1116; border-radius:12px;")
        layout.addWidget(self.video_label, 1)

        self.info_label = QLabel("Emotion: —    Confidence: —")
        self.info_label.setStyleSheet("font-size:18px; padding:8px; color:#e9eef7;")
        layout.addWidget(self.info_label)

        # ---------- Camera ----------
        self.cap = cv2.VideoCapture(cam_index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  960)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

        # ---------- FER ----------
        # mtcnn=False is faster/more stable on many setups; set True if your system is powerful
        self.detector = FER(mtcnn=use_mtcnn)

        # ---------- Haar cascade for boxes (reliable & fast) ----------
        self.cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

        # ---------- Stability controls ----------
        self.frame_idx = 0
        self.detect_every = 2     # run heavy detection every N frames (2–4 recommended)
        self.on_thr = 0.55        # emotion switch ON threshold
        self.off_thr = 0.45       # emotion switch OFF threshold (hysteresis)
        self.last_emo = None
        self.last_score = 0.0

        # bbox smoothing / hold
        self.smooth_box = None    # (x,y,w,h) floats
        self.box_alpha = 0.35     # EMA factor (lower = smoother)
        self.miss_tolerance = 8   # keep last box for N missed frames
        self.miss_count = 0

        # ---------- Timer ----------
        self.timer = QTimer(self)
        self.timer.setInterval(33)  # ~30 FPS
        self.timer.timeout.connect(self.update_frame)
        self.timer.start()

    # ---------------- helpers ----------------
    def _ema_box(self, new_box):
        """Exponential moving average smoothing for bbox; holds past box on brief misses."""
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

    # ---------------- main loop ----------------
    def update_frame(self):
        ok, frame = self.cap.read()
        if not ok:
            return

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        if self.frame_idx % self.detect_every == 0:
            # 1) quick face boxes with Haar
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces_haar = self.cascade.detectMultiScale(
                gray, scaleFactor=1.2, minNeighbors=5, minSize=(60, 60)
            )

            # 2) per-face emotions via FER
            try:
                detections = self.detector.detect_emotions(rgb) or []
            except Exception:
                detections = []

            best_emo, best_score, best_box = None, 0.0, None

            # evaluate detections from FER
            for det in detections:
                box = det.get("box", None)
                emos = det.get("emotions", {})
                if box is None or len(emos) == 0:
                    continue
                emo = max(emos, key=emos.get)
                score = float(emos[emo] or 0.0)
                if score > best_score:
                    best_emo, best_score, best_box = emo, score, box

            # fallback: if FER gave no box but Haar found faces, pick the first Haar box
            if best_box is None and len(faces_haar) > 0:
                best_box = tuple(map(int, faces_haar[0]))

            # hysteresis for stable emotion text
            if best_emo is not None:
                if self.last_emo is None:
                    if best_score >= self.on_thr:
                        self.last_emo, self.last_score = best_emo, best_score
                else:
                    if best_emo == self.last_emo:
                        # smooth the confidence
                        self.last_score = 0.7*self.last_score + 0.3*best_score
                    else:
                        # switch only if new is strong OR current decayed enough
                        if best_score >= self.on_thr or self.last_score < self.off_thr:
                            self.last_emo, self.last_score = best_emo, best_score

            # smooth/hold bbox
            _ = self._ema_box(best_box if best_box is not None else None)

        self.frame_idx += 1

        # draw smoothed bbox (if not missed too long)
        if self.smooth_box is not None and self.miss_count <= self.miss_tolerance:
            sx, sy, sw, sh = map(int, self.smooth_box)
            cv2.rectangle(frame, (sx, sy), (sx+sw, sy+sh), (80, 220, 100), 2)
        else:
            self.smooth_box = None  # drop after too many misses

        # overlay emotion text
        if self.last_emo:
            txt = f"{self.last_emo} ({self.last_score:.2f})"
            cv2.putText(frame, txt, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (80, 220, 100), 2)
            self.info_label.setText(f"Emotion: {self.last_emo.title()}    Confidence: {self.last_score:.2f}")
        else:
            cv2.putText(frame, "No face / No emotion", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (60, 60, 200), 2)
            self.info_label.setText("Emotion: —    Confidence: —")

        # show in QLabel (no extra OpenCV window)
        disp = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = disp.shape
        qimg = QImage(disp.data, w, h, ch*w, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qimg).scaled(
            self.video_label.width(), self.video_label.height(),
            Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.video_label.setPixmap(pix)

    def closeEvent(self, e):
        try:
            if self.cap and self.cap.isOpened():
                self.cap.release()
        except Exception:
            pass
        e.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    # Set use_mtcnn=True if your machine is fast and you want potentially better detection
    win = FaceEmotionApp(cam_index=0, use_mtcnn=False)
    win.show()
    sys.exit(app.exec_())
