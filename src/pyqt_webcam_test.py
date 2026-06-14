# src/pyqt_webcam_test.py

import sys
import cv2
from PyQt5.QtWidgets import QApplication, QLabel, QWidget, QVBoxLayout
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import QTimer

class WebcamApp(QWidget):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("🎥 Webcam Test - PyQt")
        self.setGeometry(200, 200, 800, 600)

        # Layout
        self.layout = QVBoxLayout()
        self.setLayout(self.layout)

        # Webcam display label
        self.label = QLabel("Webcam feed will appear here")
        self.layout.addWidget(self.label)

        # OpenCV camera
        self.cap = cv2.VideoCapture(0)

        # Timer for updating frames
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)  # ~33 FPS

    def update_frame(self):
        ret, frame = self.cap.read()
        if ret:
            # Convert frame to RGB (OpenCV uses BGR by default)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # Convert to QImage
            h, w, ch = rgb_frame.shape
            bytes_per_line = ch * w
            qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)

            # Set QImage to QLabel
            self.label.setPixmap(QPixmap.fromImage(qt_image))

    def closeEvent(self, event):
        self.cap.release()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = WebcamApp()
    win.show()
    sys.exit(app.exec_())
