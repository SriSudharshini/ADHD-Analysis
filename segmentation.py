import os
import scipy.io
import numpy as np
import mne

# Define sampling frequency
SFREQ = 128
ROOT_DIR = r"C:\\Users\Sri Sudharshini KB\ADHD-final"

INPUT_DIRS = [
    "ADHD_part1",
    "ADHD_part2",
    "Control_part1",
    "Control_part2",
    "ADHD_part1_filtered",
    "ADHD_part2_filtered",
    "Control_part1_filtered",
    "Control_part2_filtered",
    "ADHD_part1_asr_cleaned",
    "ADHD_part2_asr_cleaned",
    "Control_part1_asr_cleaned",
    "Control_part2_asr_cleaned",
    "ADHD_part1_asr_cleaned_ICA",
    "ADHD_part2_asr_cleaned_ICA",
    "Control_part1_asr_cleaned_ICA",
    "Control_part2_asr_cleaned_ICA",
]

# Number of segments to create
SEGMENTS = [1, 2, 3, 4, 5, 20]

def load_mat_file(filepath):
    """Load EEG data from .mat file (raw, in µV)"""
    mat = scipy.io.loadmat(filepath)
    print(f"Keys in {os.path.basename(filepath)}: {list(mat.keys())}")  # 👀 show all variables

    for key, val in mat.items():
        if key.startswith("__"):  # skip metadata (__header__, __globals__, etc.)
            continue
        if isinstance(val, np.ndarray) and val.ndim == 2:
            print(f"  Candidate array: {key}, shape={val.shape}")
            return val

    raise ValueError(f"No valid EEG array found in {filepath}")

def segment_array(data, n_segments):
    """Segment data array into n_segments"""
    samples, channels = data.shape
    seg_length = samples // n_segments
    segments = []
    for i in range(n_segments):
        start = i * seg_length
        end = (i + 1) * seg_length if i < n_segments - 1 else samples
        segments.append(data[start:end, :])
    return segments

def save_segments(segments, out_dir, base_name, sfreq=SFREQ, in_microvolts=True):
    """
    Save segments as FIF files.
    If data is in µV, convert to Volts. If already in Volts, save directly.
    """
    os.makedirs(out_dir, exist_ok=True)
    for idx, seg in enumerate(segments, start=1):
        info = mne.create_info(
            ch_names=[f"EEG{i+1}" for i in range(seg.shape[1])],
            sfreq=sfreq,
            ch_types="eeg"
        )
        # Convert µV → Volts if required
        seg_to_save = seg.T / 1e6 if in_microvolts else seg.T
        raw = mne.io.RawArray(seg_to_save, info)
        out_path = os.path.join(out_dir, f"{base_name}_seg{idx}.fif")
        raw.save(out_path, overwrite=True, verbose=False)

def should_process_file(fname, is_ica_dir):
    """Determine if a file should be processed based on directory type"""
    if is_ica_dir:
        return fname.endswith("_raw.fif")
    else:
        return fname.endswith(".mat") or (fname.endswith(".fif") and not fname.endswith("-ica.fif"))

def process_directory(in_dir):
    """Process all valid files in a directory"""
    abs_in_dir = os.path.join(ROOT_DIR, in_dir)
    out_dir = abs_in_dir + "_segmented"
    os.makedirs(out_dir, exist_ok=True)

    # Check if this is an ICA directory
    is_ica_dir = "ica" in in_dir.lower()

    processed_count = 0
    skipped_count = 0

    for fname in os.listdir(abs_in_dir):
        # Skip files that shouldn't be processed
        if not should_process_file(fname, is_ica_dir):
            print(f"⏭  Skipped {fname} (filtered out)")
            skipped_count += 1
            continue

        fpath = os.path.join(abs_in_dir, fname)
        base_name, _ = os.path.splitext(fname)

        try:
            # Load data based on file type
            if fname.endswith(".mat"):
                print(f"📊 Loading MAT file: {fname}")
                data = load_mat_file(fpath)
                in_microvolts = True  # Raw data → µV

            elif fname.endswith(".fif"):
                print(f"🧠 Loading FIF file: {fname}")
                raw = mne.io.read_raw_fif(fpath, preload=True, verbose=False, allow_maxshield=True)
                data = raw.get_data().T  # FIF already in Volts → no scaling
                in_microvolts = False

            else:
                raise ValueError(f"Unsupported file type: {fname}")

            print(f"   Data shape: {data.shape} (samples × channels)")

            # Create segments for each segment count
            for n in SEGMENTS:
                segments = segment_array(data, n)
                seg_out_dir = os.path.join(out_dir, f"{n}_segments")
                save_segments(segments, seg_out_dir, base_name, in_microvolts=in_microvolts)
                print(f"   ✅ Created {n} segments in {seg_out_dir}")

            print(f"✅ Successfully processed {fname}")
            processed_count += 1

        except Exception as e:
            print(f"❌ Failed to process {fname}: {e}")
            skipped_count += 1

    print(f"📋 Directory {in_dir} summary: {processed_count} processed, {skipped_count} skipped")
    print(f"   Output directory: {out_dir}")
    print("-" * 60)

if __name__ == "__main__":
    print("🚀 Starting EEG segmentation process...")
    print(f"Root directory: {ROOT_DIR}")
    print(f"Segment counts: {SEGMENTS}")
    print("=" * 60)

    for d in INPUT_DIRS:
        print(f"🔄 Processing directory: {d}")
        abs_dir = os.path.join(ROOT_DIR, d)

        if not os.path.exists(abs_dir):
            print(f"⚠  Directory does not exist: {abs_dir}")
            continue

        try:
            process_directory(d)
        except Exception as e:
            print(f"❌ Error processing directory {d}: {e}")

    print("🎯 All directories processed!")
    print("=" * 60)