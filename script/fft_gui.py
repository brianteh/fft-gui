import csv
import os
import sys
import time
import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets
import serial

# --- Global State Variables ---
ser = None
rx_buffer = bytearray()
latest_fft_data = None
is_recording = False

# CSV Recording File Handles
csv_file_handle = None
csv_writer = None

# Serial & Frame Parameters
com_port = "COM5"
baud_rate = 6000000
num_floats = 256
payload_size = num_floats * 4
frame_size = 2 + payload_size + 2
header = b"\xaa\xbb"
footer = b"\xcc\xdd"

# Slice Settings
bin_start = 125
bin_end = 255


def parse_hex_string(hex_str: str) -> bytes:
    """Parses hex representations like 'AABB', 'AA BB', '0xAA 0xBB', or '\xaa\xbb'."""
    cleaned = (
        hex_str.strip()
        .replace("0x", "")
        .replace("\\x", "")
        .replace(" ", "")
        .replace(",", "")
    )
    return bytes.fromhex(cleaned)


def apply_settings():
    """Reads settings from the UI, reconfigures variables, and reopens serial port."""
    global ser, com_port, baud_rate, num_floats, payload_size, frame_size
    global header, footer, bin_start, bin_end, rx_buffer, latest_fft_data

    # Stop recording if active before changing port configuration
    if is_recording:
        toggle_recording()

    try:
        # 1. Parse Serial Settings
        com_port = com_port_input.text().strip()
        baud_rate = int(baud_rate_input.text().strip())

        # 2. Parse Frame Format Settings
        num_floats = int(num_floats_input.text().strip())
        header = parse_hex_string(header_input.text())
        footer = parse_hex_string(footer_input.text())

        payload_size = num_floats * 4
        frame_size = len(header) + payload_size + len(footer)

        # 3. Parse Bin Settings
        bin_start = int(bin_start_input.text().strip())
        bin_end = int(bin_end_input.text().strip())

        if bin_start < 0 or bin_end >= num_floats or bin_start > bin_end:
            raise ValueError(
                f"Invalid bin slice range: [{bin_start}, {bin_end}] for total floats ({num_floats})"
            )

        # 4. Re-initialize Plot Axis & Curve Data
        plot.setXRange(bin_start, bin_end)
        plot.setTitle(f"FFT Bins {bin_start} to {bin_end}")
        x_data = np.arange(bin_start, bin_end + 1)
        curve.setData(x_data, np.zeros(len(x_data)))

        # 5. Safely close existing serial connection
        if ser is not None:
            try:
                if ser.is_open:
                    ser.close()
            except Exception:
                pass
            ser = None

        rx_buffer = bytearray()
        latest_fft_data = None

        # 6. Open Serial Port with Buffer Protection
        ser = serial.Serial(com_port, baud_rate, timeout=0.01)
        ser.set_buffer_size(rx_size=2048576)  # Expanded input buffer
        ser.reset_input_buffer()  # Flush stale/corrupted bytes on connection

        status_label.setText(f"Status: Connected to {com_port} @ {baud_rate} baud")
        status_label.setStyleSheet("color: green;")

    except Exception as e:
        ser = None
        status_label.setText(f"Settings Error: {e}")
        status_label.setStyleSheet("color: red;")


def read_fft_frame():
    """Reads ALL pending serial data and returns ONLY the newest valid frame (Zero Latency)."""
    global rx_buffer, ser

    if ser is None or not ser.is_open:
        return None

    try:
        # 1. Read EVERYTHING currently waiting in the OS serial buffer
        waiting_bytes = ser.in_waiting
        if waiting_bytes > 0:
            rx_buffer.extend(ser.read(waiting_bytes))

        # 2. Fast-forward through the buffer to extract the LAST complete frame
        newest_payload = None

        while len(rx_buffer) >= frame_size:
            header_pos = rx_buffer.find(header)

            if header_pos == -1:
                # Retain trailing bytes in case header was split across reads
                rx_buffer = rx_buffer[-(len(header) - 1):] if len(header) > 1 else bytearray()
                break

            # Discard stale noise prior to header
            if header_pos > 0:
                rx_buffer = rx_buffer[header_pos:]

            if len(rx_buffer) < frame_size:
                break

            frame = rx_buffer[:frame_size]
            footer_len = len(footer)

            # Check footer validity
            if frame[-footer_len:] == footer:
                # Advance buffer past frame
                rx_buffer = rx_buffer[frame_size:]
                # Overwrite newest_payload with the most recent frame in this tick
                newest_payload = frame[len(header): len(header) + payload_size]
            else:
                # False header match, step 1 byte forward
                rx_buffer = rx_buffer[1:]

        if newest_payload is not None:
            return np.frombuffer(newest_payload, dtype=np.float32)

    except (serial.SerialException, OSError) as e:
        # Prevent Windows ClearCommError crashes on port reset/reconnect
        status_label.setText(f"Status: Connection Lost ({e})")
        status_label.setStyleSheet("color: red;")
        try:
            if ser and ser.is_open:
                ser.close()
        except Exception:
            pass
        ser = None

    return None


# --- Plot GUI Setup ---
app = pg.mkQApp("FFT Spectrum GUI")

main_win = QtWidgets.QWidget()
main_win.setWindowTitle("Real-Time Configurable FFT Spectrum GUI")
main_win.resize(1100, 700)
main_layout = QtWidgets.QVBoxLayout(main_win)

# --- Configuration Panel ---
settings_group = QtWidgets.QGroupBox("Hardware & Frame Configuration")
settings_layout = QtWidgets.QGridLayout()

# Row 0: Serial Port & Baud Rate
settings_layout.addWidget(QtWidgets.QLabel("COM Port:"), 0, 0)
com_port_input = QtWidgets.QLineEdit("COM5")
settings_layout.addWidget(com_port_input, 0, 1)

settings_layout.addWidget(QtWidgets.QLabel("Baud Rate:"), 0, 2)
baud_rate_input = QtWidgets.QLineEdit("6000000")
settings_layout.addWidget(baud_rate_input, 0, 3)

# Row 1: Floats, Header, Footer
settings_layout.addWidget(QtWidgets.QLabel("Total Floats:"), 1, 0)
num_floats_input = QtWidgets.QLineEdit("256")
settings_layout.addWidget(num_floats_input, 1, 1)

settings_layout.addWidget(QtWidgets.QLabel("Header (Hex):"), 1, 2)
header_input = QtWidgets.QLineEdit("AABB")
settings_layout.addWidget(header_input, 1, 3)

settings_layout.addWidget(QtWidgets.QLabel("Footer (Hex):"), 1, 4)
footer_input = QtWidgets.QLineEdit("CCDD")
settings_layout.addWidget(footer_input, 1, 5)

# Row 2: Bin Range & Reconnect Button
settings_layout.addWidget(QtWidgets.QLabel("Bin Start:"), 2, 0)
bin_start_input = QtWidgets.QLineEdit("125")
settings_layout.addWidget(bin_start_input, 2, 1)

settings_layout.addWidget(QtWidgets.QLabel("Bin End:"), 2, 2)
bin_end_input = QtWidgets.QLineEdit("255")
settings_layout.addWidget(bin_end_input, 2, 3)

apply_btn = QtWidgets.QPushButton("Apply Settings & Reconnect")
apply_btn.setStyleSheet("font-weight: bold; background-color: #0275d8; color: white;")
apply_btn.clicked.connect(apply_settings)
settings_layout.addWidget(apply_btn, 2, 4, 1, 2)

settings_group.setLayout(settings_layout)
main_layout.addWidget(settings_group)

# --- Plot Setup ---
win = pg.GraphicsLayoutWidget()
plot = win.addPlot(title=f"FFT Bins {bin_start} to {bin_end}")
plot.setLabel("bottom", "Bin Index")
plot.setLabel("left", "Magnitude")
plot.showGrid(x=True, y=True)
plot.setXRange(bin_start, bin_end)
plot.setYRange(0, 1)

x_data = np.arange(bin_start, bin_end + 1)
curve = plot.plot(x_data, np.zeros(len(x_data)), pen=pg.mkPen("c", width=1.5))
main_layout.addWidget(win)

# --- Logging & Recording Controls ---
control_layout = QtWidgets.QHBoxLayout()

filename_label = QtWidgets.QLabel("CSV Filename:")
filename_input = QtWidgets.QLineEdit("fft_log.csv")

label_tag = QtWidgets.QLabel("Label:")
label_combo = QtWidgets.QComboBox()
label_combo.addItems(["0", "1"])
toggle_label_btn = QtWidgets.QPushButton("Toggle Label (0/1)")

snapshot_btn = QtWidgets.QPushButton("Take Snapshot")
record_btn = QtWidgets.QPushButton("Start Recording")

status_label = QtWidgets.QLabel("Status: Unconnected")
status_label.setStyleSheet("color: gray;")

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


# --- Logic Handlers ---
def toggle_label_value():
    current_index = label_combo.currentIndex()
    new_index = (current_index + 1) % label_combo.count()
    label_combo.setCurrentIndex(new_index)


toggle_label_btn.clicked.connect(toggle_label_value)


def take_snapshot():
    """Appends a single frame snapshot to disk without disturbing streaming."""
    global latest_fft_data
    if latest_fft_data is None:
        status_label.setText("Status: No data available yet!")
        status_label.setStyleSheet("color: red;")
        return

    filename = filename_input.text().strip() or "fft_snapshot.csv"
    current_label = label_combo.currentText()
    sliced_bins = latest_fft_data[bin_start: bin_end + 1]
    file_exists = os.path.exists(filename)

    try:
        with open(filename, mode="a", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                header_row = ["Timestamp", "label"] + [
                    f"Bin {i}" for i in range(bin_start, bin_end + 1)
                ]
                writer.writerow(header_row)

            data_row = [time.time(), current_label] + sliced_bins.tolist()
            writer.writerow(data_row)

        status_label.setText(f"Status: Snapshot saved (Label: {current_label}) to {filename}")
        status_label.setStyleSheet("color: green; font-weight: bold;")
    except Exception as e:
        status_label.setText(f"Error: {e}")
        status_label.setStyleSheet("color: red;")


def toggle_recording():
    """Starts/Stops persistent stream logging with a non-blocking open file handle."""
    global is_recording, csv_file_handle, csv_writer
    is_recording = not is_recording

    filename = filename_input.text().strip() or "fft_log.csv"
    current_label = label_combo.currentText()

    if is_recording:
        try:
            file_exists = os.path.exists(filename)
            csv_file_handle = open(filename, mode="a", newline="")
            csv_writer = csv.writer(csv_file_handle)

            if not file_exists:
                header_row = ["Timestamp", "label"] + [
                    f"Bin {i}" for i in range(bin_start, bin_end + 1)
                ]
                csv_writer.writerow(header_row)

            record_btn.setText("Stop Recording")
            record_btn.setStyleSheet("background-color: #d9534f; color: white; font-weight: bold;")
            status_label.setText(f"Status: Recording (Label: {current_label})...")
            status_label.setStyleSheet("color: red; font-weight: bold;")
        except Exception as e:
            is_recording = False
            status_label.setText(f"Record Error: {e}")
            status_label.setStyleSheet("color: red;")
    else:
        if csv_file_handle:
            try:
                csv_file_handle.close()
            except Exception:
                pass
            csv_file_handle = None
            csv_writer = None

        record_btn.setText("Start Recording")
        record_btn.setStyleSheet("")
        status_label.setText("Status: Recording stopped.")
        status_label.setStyleSheet("color: gray;")


snapshot_btn.clicked.connect(take_snapshot)
record_btn.clicked.connect(toggle_recording)


# --- Real-Time Update Loop ---
def update():
    global latest_fft_data
    fft_data = read_fft_frame()

    if fft_data is not None:
        latest_fft_data = fft_data
        sliced_bins = fft_data[bin_start: bin_end + 1]

        # 1. Update plot curve instantaneously
        x_data = np.arange(bin_start, bin_end + 1)
        curve.setData(x_data, sliced_bins)

        # 2. Stream log frame using active handle (Zero file-open lag)
        if is_recording and csv_writer is not None:
            try:
                data_row = [time.time(), label_combo.currentText()] + sliced_bins.tolist()
                csv_writer.writerow(data_row)
            except Exception as e:
                toggle_recording()
                status_label.setText(f"Record Error: {e}")
                status_label.setStyleSheet("color: red;")


# Initialize connection on startup
apply_settings()

# 60 FPS UI Timer (16 ms) prevents CPU starvation and eliminates display lag
timer = QtCore.QTimer()
timer.timeout.connect(update)
timer.start(16)

if __name__ == "__main__":
    try:
        pg.exec()
    finally:
        # Clean up open file handle on application exit
        if csv_file_handle:
            csv_file_handle.close()