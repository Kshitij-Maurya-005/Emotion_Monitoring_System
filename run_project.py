# run_project.py
import os, sys
src_path = os.path.join(os.path.dirname(__file__), 'src')
if src_path not in sys.path: sys.path.append(src_path)

from main_gui import EmotionApp
from PyQt5 import QtWidgets

if __name__ == "__main__":
    print("🚀 Starting Emotion Monitoring Project GUI...\n")
    qt = QtWidgets.QApplication(sys.argv)
    win = EmotionApp()
    win.show()
    sys.exit(qt.exec_())
