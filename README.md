# PART I: Real-Time FFT Spectrum Analyzer GUI

---

## Features

- **Live Spectrum Display**: Real-time rendering of FFT bin magnitudes with customizable bin ranges and grid axes using `pyqtgraph`.
- **Custom Packet Framing**: Handles high-speed binary streams with customizable header (`0xAABB`) and footer (`0xCCDD`) bytes.
- **CSV Snapshots**: Save individual frame snapshots to a specified CSV file with a single click.
- **Continuous Recording**: Toggle active recording to stream all incoming FFT frames directly into a CSV file with Unix timestamps.
- **Auto-Header Management**: Appends data cleanly to existing CSV files without duplicating header rows.

---

## System Requirements

- **Python**: 3.8 or higher
- **Microcontroller**: A serial-connected device sending float32 array frames matching the expected packet structure.

---

## Installation

1. **Clone or download this repository** to your local machine.

2. **Set up a virtual environment (optional but recommended):**
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On Linux/macOS:
   source venv/bin/activat
3. **Install the dependencies**<br>
   ```pip install -r requirements.txt```
4. **Customize variables to suit your usecase**<br>
   Configure baud rate and port: ```ser = serial.Serial("COM5",6000000, timeout=0.1)```
   <br>
   Set visible range of frequency bin: ```BIN_START, BIN_END```
   <br>
   Set how many values to be received(needs to match with your serial data): ```NUM_FLOATS```
   <br>
   Set header and footer for frame: 
   ``` bash
   HEADER = b"\xaa\xbb"
   FOOTER = b"\xcc\xdd"
5. **To run**
   ```cd script && python fft_gui.py```


# PART II: 1D CNN model that takes in the frequency bins and analyses it

### arc_fault_model.ipynb 
## NOTE: <br>
We need to convert the model to .tflite (function included in the .ipynb) to be able to convert it on the ST EDGE AI platform: **<a>https://stm32ai-cs.st.com/</a>** 