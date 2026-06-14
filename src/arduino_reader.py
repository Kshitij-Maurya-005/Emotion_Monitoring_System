import serial
import time
import csv
from datetime import datetime

def read_serial_data(port='COM3', baud_rate=9600, duration=10):
    ser = serial.Serial(port, baud_rate)
    print("📡 Connected to Arduino on", port)
    
    start_time = time.time()
    filename = 'data/live_data_log.csv'
    
    with open(filename, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['timestamp', 'ecg_value'])

        while time.time() - start_time < duration:
            line = ser.readline().decode('utf-8', errors='ignore').strip()
            if line != "!" and line.isdigit():
                ecg = int(line)
                timestamp = datetime.now().strftime("%H:%M:%S.%f")
                writer.writerow([timestamp, ecg])
                print(f"{timestamp} -> {ecg}")
    
    ser.close()
    print(f"\n✅ Data collection complete. Saved to {filename}")

def read_ecg_data():
    read_serial_data(port='COM3', baud_rate=9600, duration=10)
    return 'data/live_data_log.csv'
