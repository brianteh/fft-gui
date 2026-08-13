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


# PART III: Running the Arc Fault Model (Jupyter Notebook)

This section covers setting up a conda environment and running **`arc_fault_model.ipynb`**, which trains a 1D CNN that takes in FFT frequency bins and classifies them as **0 = Normal** or **1 = Arc Fault**. The notebook also exports the trained model as a fully quantized `.tflite` for use on the ST EDGE AI platform.

## 1. Install Miniconda (if not already installed)

Download and install Miniconda for your operating system:

- **Miniconda download**: <a href="https://docs.conda.io/en/latest/miniconda.html">https://docs.conda.io/en/latest/miniconda.html</a>

Verify the installation:
```bash
conda --version
```

## 2. Create and activate the conda environment

TensorFlow supports Python 3.9 - 3.12, so we create the environment with **Python 3.12**:

```bash
conda create -n arc_fault python=3.12 -y
conda activate arc_fault
```

## 3. Install the dependencies

```bash
pip install tensorflow
pip install -r requirements.txt
```

> **Note:** TensorFlow is installed via `pip` because the `conda`/`pip` packages for Python 3.12 may not be available in the default channels. Installing it first also ensures it is not downgraded by the generic `tensorflow` entry in `requirements.txt`.

This installs everything the notebook imports: `numpy`, `pandas`, `scikit-learn`, `tensorflow`, plus `ipykernel` and `jupyter` for running the notebook.

## 4. Register the kernel and launch Jupyter

```bash
python -m ipykernel install --user --name=arc_fault --display-name "Arc Fault (arc_fault)"
jupyter notebook
```

Jupyter will open in your browser. Navigate to the folder containing **`arc_fault_model.ipynb`** (this repository's `python/` directory) and open it.

## 5. Run the notebook

1. In the notebook, select the kernel by clicking **Kernel > Change kernel** and choosing **"Arc Fault (arc_fault)"**.
2. Run the cells **in order, top to bottom** (`Cell > Run All`). Later cells depend on functions and variables defined by earlier cells.

What each cell does:

| Cell | Purpose |
|------|---------|
| 1 | Defines and builds the 1D CNN architecture (`build_arc_fault_model`). |
| 2 | Defines the `tf.data.Dataset` pipeline (`create_dataset`). |
| 3 | Defines the training routine with class imbalance handling (`train_arc_fault_model`). |
| 4 | Loads the dataset from `training_dataset/arc_dataset.csv` or your own file(recommended). |
| 5 | Splits data, builds the model, and trains it (30 epochs). |
| 6 | Tests the trained model on samples from `fft_sst_processed.csv` or your own file(recommended). |
| 7 | Saves the model to `model/arc_fault_detector_256.keras` and `.h5`. |
| 8 | Defines the TFLite quantization function (`convert_to_tflite_quantized`). |
| 9 | Converts the best model to a fully quantized `model/best_arc_fault_131_stm32.tflite` for ST EDGE AI. |

## 6. Notes and gotchas

- **File paths are relative**: the training cell reads `training_dataset/arc_dataset.csv`, so start Jupyter from this repository's `python/` directory (or adjust the paths in the cells).
- **The testing cell** reads `fft_sst_processed.csv`. If it is not found, update the path in that cell (an example copy exists at `script/fft_sst_processed.csv`).
- **Training output**: the best model is saved to `model/best_arc_fault_model.keras` via `ModelCheckpoint`.
- **TFLite conversion**: the final cell produces `model/best_arc_fault_131_stm32.tflite`, which can be uploaded to <a href="https://stm32ai-cs.st.com/">ST EDGE AI</a>.
- **GPU (optional)**: to train on a GPU, install the GPU build with `pip install tensorflow[and-cuda]` and confirm CUDA is available via `tf.config.list_physical_devices('GPU')`.
- **Leaving the environment**: run `conda deactivate` when finished.
- **Removing the environment**: `conda env remove -n arc_fault`.