import numpy as np
import matplotlib.pyplot as plt
import mne
from scipy import signal
from scipy.signal import spectrogram
import os
import glob

def load_eeg_data(file_path):
    """Load EEG data from .fif file"""
    raw = mne.io.read_raw_fif(file_path, preload=True, verbose=False)
    return raw

def create_time_frequency_plot(raw_data, fs, title, subplot_pos, fig, channel_idx=0):
    """Create time-frequency plot using spectrogram"""
    # Extract data for specific channel (e.g., Fp1 which is typically channel 0)
    data = raw_data.get_data()[channel_idx, :]
    
    # Create spectrogram
    f, t, Sxx = spectrogram(data, fs=fs, nperseg=256, noverlap=128, nfft=512)
    
    # Limit frequency range to 0-60 Hz for better visualization
    freq_mask = f <= 60
    f_plot = f[freq_mask]
    Sxx_plot = Sxx[freq_mask, :]
    
    # Convert to dB scale
    Sxx_db = 10 * np.log10(Sxx_plot + 1e-10)
    
    # Create subplot
    ax = fig.add_subplot(2, 2, subplot_pos)
    im = ax.pcolormesh(t, f_plot, Sxx_db, shading='gouraud', cmap='jet')
    ax.set_ylabel('Frequency (Hz)')
    ax.set_xlabel('Time (s)')
    ax.set_title(title)
    ax.set_ylim([0, 60])
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Power', rotation=270, labelpad=15)
    
    return ax

def calculate_snr(raw_signal, processed_signal):
    """Calculate SNR between raw and processed signals"""
    # Calculate power of signals
    raw_power = np.mean(raw_signal**2)
    processed_power = np.mean(processed_signal**2)
    
    # Power of removed noise
    noise_power = raw_power - processed_power
    
    # Avoid division by zero
    if noise_power <= 0:
        return float('inf')
    
    # SNR calculation
    snr = processed_power / noise_power
    return snr

def create_time_frequency_comparison():
    """Create the 4-panel time-frequency comparison plot"""
    # You'll need to update these paths to match your actual file structure
    base_path = "path_to_your_data"  # Update this path
    subject_id = "subject_01"  # Choose a representative subject
    
    # File paths for different preprocessing stages
    raw_file = f"{base_path}/ADHD_part1/{subject_id}.mat"  # You'll need to convert .mat to raw data
    filtered_file = f"{base_path}/ADHD_part1_filtered/{subject_id}_filtered.fif"
    asr_file = f"{base_path}/ADHD_part1_asr_cleaned/{subject_id}_asr_cleaned.fif"
    ica_file = f"{base_path}/ADHD_part1_asr_cleaned_ICA/{subject_id}_asr_cleaned_ICS.fif"
    
    # Create figure
    plt.figure(figsize=(12, 8))
    
    # Load and plot each preprocessing stage
    # Note: You'll need to adapt the raw data loading from .mat files
    
    # For demonstration, I'll show how to load .fif files
    # You'll need to create raw data equivalent for comparison
    
    try:
        # Load filtered data as baseline
        filtered_raw = load_eeg_data(filtered_file)
        asr_raw = load_eeg_data(asr_file)
        ica_raw = load_eeg_data(ica_file)
        
        fs = filtered_raw.info['sfreq']  # Sampling frequency
        
        # Create synthetic raw data for demonstration (replace with actual raw data)
        raw_data_synthetic = filtered_raw.copy()
        raw_data_synthetic._data += np.random.normal(0, 0.5, raw_data_synthetic._data.shape)
        
        # Create subplots
        fig = plt.figure(figsize=(14, 10))
        
        create_time_frequency_plot(raw_data_synthetic, fs, '(a) Time-frequency plot of Raw data.', 1, fig)
        create_time_frequency_plot(filtered_raw, fs, '(b) Time-frequency plot of Filtered data.', 2, fig)
        create_time_frequency_plot(asr_raw, fs, '(c) Time-frequency plot of ASR data.', 3, fig)
        create_time_frequency_plot(ica_raw, fs, '(d) Time-frequency plot of ICA data.', 4, fig)
        
        plt.tight_layout()
        plt.show()
        
    except FileNotFoundError:
        print("Files not found. Please update the file paths in the code.")
        # Create demonstration plot with synthetic data
        create_demo_time_frequency_plot()

def create_demo_time_frequency_plot():
    """Create demonstration time-frequency plots with synthetic data"""
    # Parameters
    fs = 128  # Sampling frequency
    duration = 80  # Duration in seconds
    t = np.linspace(0, duration, int(fs * duration))
    
    # Create synthetic EEG-like signals with different noise levels
    np.random.seed(42)
    
    # Base signal (alpha wave around 10 Hz + some beta)
    base_signal = (np.sin(2 * np.pi * 10 * t) + 
                   0.5 * np.sin(2 * np.pi * 20 * t) + 
                   0.3 * np.sin(2 * np.pi * 8 * t))
    
    # Raw data with lots of noise
    powerline_noise = 0.8 * np.sin(2 * np.pi * 50 * t)  # 50 Hz powerline
    muscle_noise = np.random.normal(0, 1.5, len(t))
    raw_signal = base_signal + powerline_noise + muscle_noise
    
    # Filtered data (powerline removed)
    filtered_signal = base_signal + 0.8 * muscle_noise
    
    # ASR data (some muscle artifacts removed)
    asr_signal = base_signal + 0.4 * muscle_noise
    
    # ICA data (most artifacts removed)
    ica_signal = base_signal + 0.1 * muscle_noise
    
    signals = [raw_signal, filtered_signal, asr_signal, ica_signal]
    titles = ['(a) Time-frequency plot of Raw data.',
              '(b) Time-frequency plot of Filtered data.',
              '(c) Time-frequency plot of ASR data.',
              '(d) Time-frequency plot of ICA data.']
    
    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.ravel()
    
    for i, (sig, title) in enumerate(zip(signals, titles)):
        # Create spectrogram
        f, t_spec, Sxx = spectrogram(sig, fs=fs, nperseg=256, noverlap=128, nfft=512)
        
        # Limit frequency range to 0-60 Hz
        freq_mask = f <= 60
        f_plot = f[freq_mask]
        Sxx_plot = Sxx[freq_mask, :]
        
        # Convert to dB scale
        Sxx_db = 10 * np.log10(Sxx_plot + 1e-10)
        
        # Plot
        im = axes[i].pcolormesh(t_spec, f_plot, Sxx_db, shading='gouraud', cmap='jet')
        axes[i].set_ylabel('Frequency (Hz)')
        axes[i].set_xlabel('Time (s)')
        axes[i].set_title(title)
        axes[i].set_ylim([0, 60])
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=axes[i])
        cbar.set_label('Power', rotation=270, labelpad=15)
    
    plt.tight_layout()
    plt.show()

def calculate_all_subjects_snr():
    """Calculate SNR for all subjects across all preprocessing methods"""
    # Base paths (update these to match your directory structure)
    base_paths = {
        'ADHD_part1': 'path_to_ADHD_part1',
        'ADHD_part2': 'path_to_ADHD_part2', 
        'Control_part1': 'path_to_Control_part1',
        'Control_part2': 'path_to_Control_part2'
    }
    
    all_snr_data = {
        'filtered': [],
        'asr': [], 
        'ica': []
    }
    
    subject_count = 0
    
    for group, base_path in base_paths.items():
        # Find all filtered files
        filtered_path = f"{base_path}_filtered"
        asr_path = f"{base_path}_asr_cleaned"
        ica_path = f"{base_path}_asr_cleaned_ICA"
        
        filtered_files = glob.glob(f"{filtered_path}/*_filtered.fif")
        
        for filtered_file in filtered_files:
            try:
                # Extract subject ID
                subject_id = os.path.basename(filtered_file).replace('_filtered.fif', '')
                
                # Load corresponding files
                asr_file = f"{asr_path}/{subject_id}_asr_cleaned.fif"
                ica_file = f"{ica_path}/{subject_id}_asr_cleaned_ICS.fif"
                
                # Load EEG data
                filtered_raw = load_eeg_data(filtered_file)
                asr_raw = load_eeg_data(asr_file)
                ica_raw = load_eeg_data(ica_file)
                
                # For demonstration, create synthetic raw data
                # In practice, you'd load the actual raw .mat files
                raw_data = filtered_raw.copy()
                raw_data._data += np.random.normal(0, 0.5, raw_data._data.shape)
                
                # Calculate SNR for each channel and average
                filtered_snrs = []
                asr_snrs = []
                ica_snrs = []
                
                for ch_idx in range(raw_data.get_data().shape[0]):
                    raw_ch = raw_data.get_data()[ch_idx, :]
                    filtered_ch = filtered_raw.get_data()[ch_idx, :]
                    asr_ch = asr_raw.get_data()[ch_idx, :]
                    ica_ch = ica_raw.get_data()[ch_idx, :]
                    
                    filtered_snrs.append(calculate_snr(raw_ch, filtered_ch))
                    asr_snrs.append(calculate_snr(raw_ch, asr_ch))
                    ica_snrs.append(calculate_snr(raw_ch, ica_ch))
                
                # Average across channels for this subject
                all_snr_data['filtered'].append(np.mean(filtered_snrs))
                all_snr_data['asr'].append(np.mean(asr_snrs))
                all_snr_data['ica'].append(np.mean(ica_snrs))
                
                subject_count += 1
                
            except FileNotFoundError:
                continue
    
    return all_snr_data, subject_count

def create_snr_comparison_plot():
    """Create SNR comparison plot across all subjects"""
    # For demonstration, create synthetic SNR data
    # Replace this with actual SNR calculations from your data
    
    n_subjects = 121
    subjects = np.arange(1, n_subjects + 1)
    
    # Synthetic SNR data (replace with actual calculations)
    np.random.seed(42)
    
    # Filtered data typically has higher SNR (less noise removed)
    filtered_snr = np.random.exponential(2.5, n_subjects) + np.random.normal(0, 0.5, n_subjects)
    filtered_snr = np.clip(filtered_snr, 0.1, 12)  # Clip extreme values
    
    # ASR removes more noise, so lower SNR
    asr_snr = filtered_snr * np.random.uniform(0.3, 0.7, n_subjects) + np.random.normal(0, 0.2, n_subjects)
    asr_snr = np.clip(asr_snr, 0.1, 3)
    
    # ICA removes most noise, so lowest SNR
    ica_snr = filtered_snr * np.random.uniform(0.1, 0.4, n_subjects) + np.random.normal(0, 0.1, n_subjects)
    ica_snr = np.clip(ica_snr, 0.05, 1.5)
    
    # Create the plot
    plt.figure(figsize=(14, 8))
    
    # Bar width
    width = 0.6
    
    # Create bars
    plt.bar(subjects, filtered_snr, width, label='Filtered data', color='lightblue', alpha=0.8)
    plt.bar(subjects, asr_snr, width, label='ASR data', color='orange', alpha=0.8)
    plt.bar(subjects, ica_snr, width, label='ICA data', color='green', alpha=0.8)
    
    # Formatting
    plt.xlabel('Subjects', fontsize=12)
    plt.ylabel('Average SNR of the Channels', fontsize=12)
    plt.title('Average SNR of the channels per subject', fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.xlim(0, n_subjects + 1)
    plt.ylim(0, 12)
    
    # Set x-axis ticks
    plt.xticks(np.arange(0, n_subjects + 1, 20))
    
    plt.tight_layout()
    plt.show()

# Main execution
if __name__ == "__main__":
    print("Creating time-frequency comparison plots...")
    create_demo_time_frequency_plot()
    
    print("\nCreating SNR comparison plot...")
    create_snr_comparison_plot()
    
    # Uncomment these lines when you have your actual data paths set up:
    # print("Calculating actual SNR from your data...")
    # snr_data, subject_count = calculate_all_subjects_snr()
    # print(f"Processed {subject_count} subjects")