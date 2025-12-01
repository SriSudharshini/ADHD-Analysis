import os
import numpy as np
import mne
from scipy.io import loadmat
import logging

# Logging setup
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def load_eeg_data(file_path):
    """Load EEG from .mat file and auto-detect correct array orientation."""
    try:
        mat_data = loadmat(file_path, squeeze_me=True, struct_as_record=False)

        logging.info(f"\n🔍 Inspecting contents of: {file_path}")
        for key, val in mat_data.items():
            if not key.startswith("__"):
                if isinstance(val, np.ndarray):
                    logging.info(f"  {key}: ndarray, shape={val.shape}, dtype={val.dtype}")
                else:
                    logging.info(f"  {key}: type={type(val)}")

        eeg_data = None
        for key, val in mat_data.items():
            if isinstance(val, np.ndarray) and val.ndim == 2:
                ch_first = val.shape[0]
                ch_last = val.shape[1]
                if 8 <= ch_first <= 64:  # (channels, samples)
                    eeg_data = val
                    logging.info(f"✅ Selected EEG array (channels first): {key}, shape={val.shape}")
                    break
                elif 8 <= ch_last <= 64:  # (samples, channels)
                    eeg_data = val.T
                    logging.info(f"✅ Selected EEG array (channels last → transposed): {key}, original shape={val.shape}, new shape={eeg_data.shape}")
                    break

        if eeg_data is None:
            raise ValueError("No suitable EEG array found in file.")

        sfreq = None
        for key, val in mat_data.items():
            if isinstance(val, (int, float, np.number)) and 10 <= val <= 2000:
                sfreq = float(val)
                logging.info(f"📏 Found sampling frequency: {sfreq} Hz")
                break
            if isinstance(val, np.ndarray) and val.size == 1:
                num = float(val.squeeze())
                if 10 <= num <= 2000:
                    sfreq = num
                    logging.info(f"📏 Found sampling frequency: {sfreq} Hz")
                    break
        if sfreq is None:
            logging.warning(f"No sampling frequency found in {file_path}, defaulting to 128 Hz")
            sfreq = 128.0

        eeg_data = eeg_data - np.mean(eeg_data, axis=1, keepdims=True)

        if np.max(np.abs(eeg_data)) > 1e-4:
            logging.info("⚡ Converting µV → V")
            eeg_data = eeg_data * 1e-6

        channels = ['FP1', 'FP2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4', 'O1', 'O2',
                    'F7', 'F8', 'T3', 'T4', 'T5', 'T6', 'FZ', 'CZ', 'PZ']
        if eeg_data.shape[0] != len(channels):
            raise ValueError(f"Data has {eeg_data.shape[0]} channels, expected {len(channels)}.")

        info = mne.create_info(ch_names=channels, sfreq=sfreq, ch_types='eeg')
        raw = mne.io.RawArray(eeg_data, info)

        logging.info(f"📦 Loaded {file_path} | Shape: {raw.get_data().shape} | "
                     f"Sfreq: {sfreq} Hz | Amp range: {raw.get_data().min()} to {raw.get_data().max()} V")
        return raw

    except Exception as e:
        logging.error(f"❌ Error loading {file_path}: {e}")
        return None

def preprocess_eeg(raw_data, l_freq=0.5, h_freq=40.0):
    """Bandpass FIR filter."""
    try:
        return raw_data.filter(l_freq=l_freq, h_freq=h_freq, fir_design='firwin',
                               skip_by_annotation='edge', verbose=False)
    except Exception as e:
        logging.error(f"❌ Error filtering EEG: {e}")
        return None


def process_all_mat_files(root_dir, folders):
    """Process and save all filtered EEG .fif files."""
    for folder in folders:
        folder_path = os.path.join(root_dir, folder)
        logging.info(f"📂 Checking folder: {folder_path}")
        
        if not os.path.isdir(folder_path):
            logging.warning(f"Folder not found: {folder_path}")
            continue

        filtered_folder = os.path.join(root_dir, f"{folder}_filtered")
        os.makedirs(filtered_folder, exist_ok=True)

        mat_files = [os.path.join(folder_path, f) for f in os.listdir(folder_path) if f.endswith('.mat')]
        logging.info(f"Found {len(mat_files)} .mat files in {folder_path}")

        if not mat_files:
            continue

        for file_path in mat_files:
            logging.info(f"⚙ Processing file: {file_path}")
            raw_data = load_eeg_data(file_path)

            if raw_data is None:
                continue

            filtered_data = preprocess_eeg(raw_data)
            if filtered_data is None:
                continue

            output_filename = os.path.splitext(os.path.basename(file_path))[0] + '_filtered.fif'
            output_path = os.path.join(filtered_folder, output_filename)

            try:
                filtered_data.save(output_path, overwrite=True)
                logging.info(f"✅ Saved filtered EEG to: {output_path}")
            except Exception as e:
                logging.error(f"❌ Error saving {output_path}: {e}")


if __name__ == "__main__":
    root_directory = r"C:\\Users\\Sri Sudharshini KB\\ADHD-final"
    specific_folders = ["ADHD_part1", "ADHD_part2", "Control_part1", "Control_part2"]
    process_all_mat_files(root_directory, specific_folders)
