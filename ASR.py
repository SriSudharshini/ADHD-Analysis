import os
import logging
import mne
from asrpy import ASR # type: ignore

# -------------------------------
# Logging setup
# -------------------------------
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# -------------------------------
# Apply ASR Artifact Removal
# -------------------------------
def apply_asr_to_filtered_file(file_path, cutoff=20):
    """
    Apply Artifact Subspace Reconstruction (ASR) to a filtered EEG .fif file.
    :param file_path: Path to the .fif file (filtered EEG from Task 1)
    :param cutoff: ASR cutoff parameter (default 20, EEGLAB standard)
    :return: cleaned Raw object or None if failed
    """
    try:
        logging.info(f"📂 Loading filtered EEG: {file_path}")
        raw = mne.io.read_raw_fif(file_path, preload=True, verbose=False)

        sfreq = raw.info['sfreq']
        logging.info(f"✅ Loaded | Sampling rate: {sfreq} Hz | Channels: {len(raw.ch_names)}")

        # Initialize ASR
        logging.info(f"⚙ Initializing ASR with cutoff={cutoff}")
        asr = ASR(sfreq=sfreq, cutoff=cutoff)

        # Calibrate ASR using the entire dataset (or ideally clean segments)
        asr.fit(raw)

        # Apply ASR cleaning
        logging.info("🧹 Applying ASR artifact reconstruction...")
        cleaned_raw = asr.transform(raw)

        logging.info(f"✅ ASR cleaning complete for {file_path}")
        return cleaned_raw

    except Exception as e:
        logging.error(f"❌ Error processing {file_path}: {e}")
        return None

# -------------------------------
# Process all filtered files
# -------------------------------
def process_all_filtered_files(filtered_root_dir, output_suffix="_asr_cleaned", cutoff=20):
    """
    Apply ASR to all filtered EEG .fif files in the given root directory.
    :param filtered_root_dir: Path containing *_filtered folders
    :param output_suffix: Suffix for ASR cleaned files
    :param cutoff: ASR cutoff threshold
    """
    for folder in os.listdir(filtered_root_dir):
        folder_path = os.path.join(filtered_root_dir, folder)
        if not os.path.isdir(folder_path) or not folder.endswith("_filtered"):
            continue

        logging.info(f"📂 Checking folder: {folder_path}")
        output_folder = os.path.join(filtered_root_dir, folder.replace("_filtered", output_suffix))
        os.makedirs(output_folder, exist_ok=True)

        fif_files = [f for f in os.listdir(folder_path) if f.endswith(".fif")]
        logging.info(f"Found {len(fif_files)} filtered EEG files in {folder_path}")

        for fif_file in fif_files:
            file_path = os.path.join(folder_path, fif_file)
            cleaned_raw = apply_asr_to_filtered_file(file_path, cutoff=cutoff)

            if cleaned_raw is None:
                continue

            output_path = os.path.join(output_folder, fif_file.replace("_filtered", output_suffix))
            try:
                cleaned_raw.save(output_path, overwrite=True)
                logging.info(f"💾 Saved ASR cleaned EEG to: {output_path}")
            except Exception as e:
                logging.error(f"❌ Error saving {output_path}: {e}")

# -------------------------------
# Main Execution
# -------------------------------
if __name__ == "__main__":
    # Root directory where *_filtered folders exist (output from Task 1)
    root_directory = r"C:\Users\\Sri Sudharshini KB\\ADHD-final"
    process_all_filtered_files(root_directory, output_suffix="_asr_cleaned", cutoff=20)
