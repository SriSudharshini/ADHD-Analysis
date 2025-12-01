import os
import logging
import pandas as pd
import mne
from mne.preprocessing import ICA
from mne_icalabel import label_components

# ---------------- logging ----------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# ---------------- paths ----------------
base_path = r"C:\\Users\Sri Sudharshini KB\ADHD-final"
folders_to_process = [
    "ADHD_part1_asr_cleaned",
    "ADHD_part2_asr_cleaned",
    "Control_part1_asr_cleaned",
    "Control_part2_asr_cleaned"
]

# ---------------- helper ----------------
def choose_ica_method():
    methods = [
        ("infomax", dict(extended=True)),
        ("picard", dict(ortho=False, extended=True)),
        ("fastica", dict())  # last resort
    ]
    return methods

def fix_channel_names(raw):
    """Fix common channel naming issues for standard_1020 montage"""
    # Create mapping for common naming variations
    rename_mapping = {}
    
    for ch_name in raw.ch_names:
        new_name = ch_name.upper()
        # Common fixes
        if new_name == 'FP1':
            rename_mapping[ch_name] = 'Fp1'
        elif new_name == 'FP2':
            rename_mapping[ch_name] = 'Fp2'
        elif new_name == 'FZ':
            rename_mapping[ch_name] = 'Fz'
        elif new_name == 'CZ':
            rename_mapping[ch_name] = 'Cz'
        elif new_name == 'PZ':
            rename_mapping[ch_name] = 'Pz'
    
    if rename_mapping:
        logging.info(f"Renaming channels: {rename_mapping}")
        raw.rename_channels(rename_mapping)
    
    return raw

def set_montage_safely(raw):
    """Attempt to set montage with error handling and fallbacks"""
    # First try to fix channel names
    raw = fix_channel_names(raw)
    
    # Try to set standard montage
    try:
        raw.set_montage("standard_1020", on_missing='ignore')
        logging.info("Successfully set standard_1020 montage")
        return True
    except Exception as e:
        logging.warning(f"Could not set standard_1020 montage: {e}")
        
        # Fallback: try to create a simple montage with available channels
        try:
            # Get available standard positions
            montage = mne.channels.make_standard_montage("standard_1020")
            available_channels = [ch for ch in raw.ch_names if ch in montage.ch_names]
            
            if len(available_channels) > 10:  # Need sufficient channels
                # Create subset montage
                positions = {ch: montage._get_ch_pos()[ch] for ch in available_channels}
                custom_montage = mne.channels.make_dig_montage(ch_pos=positions)
                raw.set_montage(custom_montage, on_missing='ignore')
                logging.info(f"Set custom montage with {len(available_channels)} channels")
                return True
        except Exception as e2:
            logging.warning(f"Custom montage also failed: {e2}")
    
    return False

# ---------------- main processing ----------------
for folder in folders_to_process:
    input_folder = os.path.join(base_path, folder)
    if not os.path.isdir(input_folder):
        logging.warning(f"Folder not found, skipping: {input_folder}")
        continue

    # Create a single combined output folder for this dataset
    out_folder = os.path.join(base_path, f"{folder}_ICA")
    os.makedirs(out_folder, exist_ok=True)

    logging.info(f"Processing folder: {folder}")

    for fname in sorted(os.listdir(input_folder)):
        if not fname.endswith(".fif"):
            continue

        in_path = os.path.join(input_folder, fname)
        logging.info(f"📂 Loading: {in_path}")

        try:
            raw = mne.io.read_raw_fif(in_path, preload=True, verbose=False)
            
            logging.info(f"Loaded data: {len(raw.ch_names)} channels, {len(raw.times)} time points")
            logging.info(f"Channels: {raw.ch_names}")
            logging.info(f"Sampling frequency: {raw.info['sfreq']} Hz")

            # ---- prepare data for ICALabel ----
            
            # 1. Set montage (critical for ICALabel)
            montage_set = set_montage_safely(raw)
            if not montage_set:
                logging.error(f"Failed to set any montage for {fname}. Skipping ICALabel.")
                # Still save ICA but skip classification
                ica = ICA(method="infomax", fit_params=dict(extended=True), random_state=97, n_components=None)
                ica.fit(raw)
                ica_fname = fname.replace(".fif", "-ica.fif")
                ica_save_path = os.path.join(out_folder, ica_fname)
                ica.save(ica_save_path, overwrite=True)
                logging.info(f"ICA saved to: {ica_save_path} (without classification)")
                continue

            # 2. Set reference
            try:
                raw.set_eeg_reference("average", projection=False)
                logging.info("Set average reference")
            except Exception as e:
                logging.warning(f"Reference change failed: {e}")

            # 3. Filter properly for ICALabel (1-100 Hz)
            try:
                # Check current sampling rate
                sfreq = raw.info['sfreq']
                nyquist = sfreq / 2
                
                # Adjust high frequency based on Nyquist
                h_freq = min(100.0, nyquist - 1)
                
                # Check if already filtered
                if raw.info.get('lowpass') is None or raw.info.get('highpass') is None:
                    logging.info(f"Filtering data: 1-{h_freq} Hz (Nyquist: {nyquist} Hz)")
                    raw.filter(l_freq=1.0, h_freq=h_freq, fir_design="firwin")
                else:
                    # Check if current filtering is appropriate
                    current_low = raw.info.get('highpass', 0)
                    current_high = raw.info.get('lowpass', sfreq/2)
                    if current_low < 1.0 or current_high > h_freq:
                        logging.info(f"Re-filtering data: 1-{h_freq} Hz")
                        raw.filter(l_freq=1.0, h_freq=h_freq, fir_design="firwin")
                    else:
                        logging.info(f"Data already filtered appropriately: {current_low}-{current_high} Hz")
                        
            except Exception as e:
                logging.warning(f"Filtering failed: {e}")

            # ---- fit ICA ----
            ica = None
            for method, fit_params in choose_ica_method():
                try:
                    logging.info(f"⚙ Attempting ICA using method='{method}'")
                    ica = ICA(method=method, fit_params=fit_params, random_state=97, n_components=None)
                    ica.fit(raw)
                    logging.info(f"✅ ICA succeeded with method='{method}' - {ica.n_components_} components")
                    break
                except Exception as e:
                    logging.warning(f"ICA method '{method}' failed: {e}")
                    ica = None

            if ica is None:
                raise RuntimeError("All ICA methods failed.")

            # Save ICA object
            ica_fname = fname.replace(".fif", "-ica.fif")
            ica_save_path = os.path.join(out_folder, ica_fname)
            ica.save(ica_save_path, overwrite=True)
            logging.info(f"ICA saved to: {ica_save_path}")

            # ---- label components ----
            logging.info("🏷 Running ICALabel classification...")
            
            try:
                labels_dict = label_components(raw, ica, method="iclabel")
                
                if isinstance(labels_dict, tuple) and len(labels_dict) == 2:
                    labels_list, scores = labels_dict
                    labels_out = {"labels": labels_list, "scores": scores}
                else:
                    labels_out = labels_dict

                scores = labels_out.get("scores", None)
                labels = labels_out.get("labels", None)
                
                logging.info(f"ICALabel completed. Found {len(labels)} component labels")
                logging.info(f"Label distribution: {pd.Series(labels).value_counts().to_dict()}")

                # Save classification results
                if scores is not None:
                    # ICALabel typically returns: brain, muscle, eye, heart, line_noise, channel_noise, other
                    class_names = ['brain', 'muscle', 'eye', 'heart', 'line_noise', 'channel_noise', 'other']
                    if scores.shape[1] != len(class_names):
                        class_names = [f"class_{i}" for i in range(scores.shape[1])]
                    
                    df_scores = pd.DataFrame(scores, columns=class_names)
                    df_scores["component"] = range(scores.shape[0])
                    if labels is not None:
                        df_scores["predicted_label"] = labels
                    
                    csv_name = fname.replace(".fif", "_icalabel_scores.csv")
                    csv_path = os.path.join(out_folder, csv_name)
                    df_scores.to_csv(csv_path, index=False)
                    logging.info(f"Saved ICALabel scores to: {csv_path}")

                # ---- brain-only reconstruction ----
                if labels is None:
                    logging.warning("ICLabel did not return labels; skipping brain-only reconstruction.")
                    continue

                brain_idx = [i for i, lbl in enumerate(labels) if str(lbl).lower() == "brain"]
                logging.info(f"Identified {len(brain_idx)} brain components out of {len(labels)} total")

                if len(brain_idx) == 0:
                    logging.warning("No brain components identified! This might indicate an issue.")
                    # Save a summary for inspection
                    summary_path = os.path.join(out_folder, fname.replace(".fif", "_component_summary.txt"))
                    with open(summary_path, 'w') as f:
                        f.write(f"File: {fname}\n")
                        f.write(f"Total components: {len(labels)}\n")
                        f.write(f"Label distribution:\n")
                        for label, count in pd.Series(labels).value_counts().items():
                            f.write(f"  {label}: {count}\n")
                    continue

                # Create brain-only reconstruction
                all_idx = list(range(ica.n_components_))
                exclude_idx = sorted(set(all_idx) - set(brain_idx))
                
                logging.info(f"Excluding {len(exclude_idx)} non-brain components: {exclude_idx}")
                
                # Create a copy for reconstruction
                raw_brain = raw.copy()
                ica_copy = ica.copy()
                ica_copy.exclude = exclude_idx
                raw_brain = ica_copy.apply(raw_brain, exclude=exclude_idx)

                out_fname = fname.replace(".fif", "_ica_brain_raw.fif")
                out_brain_path = os.path.join(out_folder, out_fname)
                raw_brain.save(out_brain_path, overwrite=True)
                logging.info(f"💾 Saved brain-only EEG to: {out_brain_path}")
                
            except Exception as e:
                logging.error(f"ICALabel classification failed for {fname}: {e}")
                logging.info("ICA file was still saved, but no component classification performed.")

        except Exception as e:
            logging.error(f"❌ Error processing {in_path}: {e}")
            import traceback
            logging.error(f"Full traceback: {traceback.format_exc()}")

logging.info("🎉 All processing completed!")