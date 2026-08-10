import csv
import os
import sys
import time
import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets
import serial

# --- Serial Configuration ---
ser = serial.Serial(
    "COM5", 6000000, timeout=0.1
)  # needs to match the baud rate set on MCU

NUM_FLOATS = 256
PAYLOAD_SIZE = NUM_FLOATS * 4  # 1024 bytes
FRAME_SIZE = 2 + PAYLOAD_SIZE + 2  # 1028 bytes total

HEADER = b"\xaa\xbb"
FOOTER = b"\xcc\xdd"

# Slice settings (inclusive)
BIN_START = 125
BIN_END = 255

rx_buffer = bytearray()
latest_fft_data = None  # Cache for the most recent frame
is_recording = False  # Track recording state


def read_fft_frame():
    global rx_buffer

    if ser.in_waiting:
        rx_buffer.extend(ser.read(ser.in_waiting))

    while len(rx_buffer) >= FRAME_SIZE:
        header_pos = rx_buffer.find(HEADER)

        if header_pos == -1:
            rx_buffer = rx_buffer[-1:]
            return None

        if header_pos > 0:
            rx_buffer = rx_buffer[header_pos:]

        if len(rx_buffer) < FRAME_SIZE:
            return None

        frame = rx_buffer[:FRAME_SIZE]
        if frame[-2:] == FOOTER:
            rx_buffer = rx_buffer[FRAME_SIZE:]
            payload = frame[2 : 2 + PAYLOAD_SIZE]
            return np.frombuffer(payload, dtype=np.float32)
        else:
            rx_buffer = rx_buffer[1:]

    return None


# --- Plot GUI Setup ---
app = pg.mkQApp("FFT Spectrum GUI")

main_win = QtWidgets.QWidget()
main_win.setWindowTitle("Real-Time FFT Spectrum GUI")
main_win.resize(1000, 600)
main_layout = QtWidgets.QVBoxLayout(main_win)

win = pg.GraphicsLayoutWidget()
plot = win.addPlot(title=f"FFT Bins {BIN_START} to {BIN_END}")
plot.setLabel("bottom", "Bin Index")
plot.setLabel("left", "Magnitude")
plot.showGrid(x=True, y=True)

plot.setXRange(BIN_START, BIN_END)
plot.setYRange(0, 1)

x_data = np.arange(BIN_START, BIN_END + 1)
curve = plot.plot(x_data, np.zeros(len(x_data)), pen=pg.mkPen("c", width=1.5))

main_layout.addWidget(win)

# --- Control Panel Setup ---
control_layout = QtWidgets.QHBoxLayout()

filename_label = QtWidgets.QLabel("CSV Filename:")
filename_input = QtWidgets.QLineEdit("fft_log.csv")

# --- Label Toggle Controls ---
label_tag = QtWidgets.QLabel("Label:")
label_combo = QtWidgets.QComboBox()
label_combo.addItems(["0", "1"])  # Add more label options here if needed
toggle_label_btn = QtWidgets.QPushButton("Toggle Label (0/1)")

snapshot_btn = QtWidgets.QPushButton("Take Snapshot")
record_btn = QtWidgets.QPushButton("Start Recording")  # Record Button

status_label = QtWidgets.QLabel("Status: Idle")
status_label.setStyleSheet("color: gray;")

# Assembly
control_layout.addWidget(filename_label)
control_layout.addWidget(filename_input)
control_layout.addWidget(label_tag)
control_layout.addWidget(label_combo)
control_layout.addWidget(toggle_label_btn)
control_layout.addWidget(snapshot_btn)
control_layout.addWidget(record_btn)
control_layout.addWidget(status_label)

main_layout.addLayout(control_layout)
main_win.show()


# --- Label Toggle Function ---
def toggle_label_value():
    current_index = label_combo.currentIndex()
    new_index = (current_index + 1) % label_combo.count()
    label_combo.setCurrentIndex(new_index)


toggle_label_btn.clicked.connect(toggle_label_value)


# --- Save Helper Function ---
def append_frame_to_csv(filename, data_array, label_val):
    """Appends a single FFT frame to the specified CSV, creating headers if new."""
    sliced_bins = data_array[BIN_START : BIN_END + 1]
    file_exists = os.path.exists(filename)

    with open(filename, mode="a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            # Header includes 'Label' right after 'Timestamp'
            header_row = ["Timestamp", "label"] + [
                f"Bin {i}" for i in range(BIN_START, BIN_END + 1)
            ]
            writer.writerow(header_row)

        data_row = [time.time(), label_val] + list(sliced_bins)
        writer.writerow(data_row)


# --- Snapshot Logic ---
def take_snapshot():
    global latest_fft_data
    if latest_fft_data is None:
        status_label.setText("Status: No data available yet!")
        status_label.setStyleSheet("color: red;")
        return

    filename = filename_input.text().strip() or "fft_snapshot.csv"
    current_label = label_combo.currentText()

    try:
        append_frame_to_csv(filename, latest_fft_data, current_label)
        status_label.setText(
            f"Status: Snapshot saved (Label: {current_label}) to {filename}"
        )
        status_label.setStyleSheet("color: green; font-weight: bold;")
    except Exception as e:
        status_label.setText(f"Error: {e}")
        status_label.setStyleSheet("color: red;")


# --- Recording Logic ---
def toggle_recording():
    global is_recording
    is_recording = not is_recording

    if is_recording:
        record_btn.setText("Stop Recording")
        record_btn.setStyleSheet(
            "background-color: #d9534f; color: white; font-weight: bold;"
        )
        status_label.setText(f"Status: Recording (Label: {label_combo.currentText()})...")
        status_label.setStyleSheet("color: red; font-weight: bold;")
    else:
        record_btn.setText("Start Recording")
        record_btn.setStyleSheet("")
        status_label.setText("Status: Recording stopped.")
        status_label.setStyleSheet("color: gray;")


snapshot_btn.clicked.connect(take_snapshot)
record_btn.clicked.connect(toggle_recording)


# --- Update Loop ---
def update():
    global latest_fft_data
    fft_data = read_fft_frame()

    if fft_data is not None:
        latest_fft_data = fft_data

        sliced_bins = fft_data[BIN_START : BIN_END + 1]
        curve.setData(x_data, sliced_bins)

        # Log to file continuously if recording is active
        if is_recording:
            filename = filename_input.text().strip() or "fft_log.csv"
            current_label = label_combo.currentText()
            try:
                append_frame_to_csv(filename, fft_data, current_label)
            except Exception as e:
                toggle_recording()  # Stop recording on file write failure
                status_label.setText(f"Record Error: {e}")
                status_label.setStyleSheet("color: red;")


timer = QtCore.QTimer()
timer.timeout.connect(update)
timer.start(1)  # ~60 FPS = 16ms, but using 1ms for faster updates

if __name__ == "__main__":
    pg.exec()