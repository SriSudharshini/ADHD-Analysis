import os
import numpy as np
import mne
import pywt
from scipy import stats, signal
from sklearn.linear_model import LinearRegression
import antropy as ant
from concurrent.futures import ProcessPoolExecutor, as_completed

# --------------------------
# Feature List (fixed order)
# --------------------------
FEATURES = [
    "variance", "std", "ptp_amp", "skewness", "kurtosis", "rms", "quantile",
    "hurst", "approx_entropy", "decorr_time",
    "psd_delta", "psd_theta", "psd_alpha", "psd_beta",
    "hjorth_mobility_psd", "hjorth_complexity_psd",
    "hjorth_mobility", "hjorth_complexity",
    "higuchi_fd", "katz_fd",
    "zero_crossings", "line_length",
    "psd_intercept", "psd_slope", "psd_mse", "psd_r2",
    "spectral_entropy",
    "delta_energy", "theta_energy", "alpha_energy", "beta_energy",
    "spectral_edge_freq"
] + [f"db4_wavelet_e{i}" for i in range(1, 7)] \
  + [f"teager_k{i}" for i in range(1, 15)]  # total = 53

# --------------------------
# Helper Functions
# --------------------------
def bandpower(data, sf, band):
    f, Pxx = signal.welch(data, sf, nperseg=min(256, len(data)))
    idx = np.logical_and(f >= band[0], f <= band[1])
    return np.trapz(Pxx[idx], f[idx])

def psd_features(data, sf):
    f, Pxx = signal.welch(data, sf, nperseg=min(256, len(data)))
    log_f, log_pxx = np.log10(f[1:]), np.log10(Pxx[1:])
    X = log_f.reshape(-1, 1)
    model = LinearRegression().fit(X, log_pxx)
    slope, intercept = model.coef_[0], model.intercept_
    pred = model.predict(X)
    mse = np.mean((log_pxx - pred)**2)
    r2 = model.score(X, log_pxx)
    return intercept, slope, mse, r2

def hjorth_params(data):
    diff1 = np.diff(data)
    diff2 = np.diff(diff1)
    var0 = np.var(data)
    var1 = np.var(diff1)
    var2 = np.var(diff2)
    mobility = np.sqrt(var1/var0) if var0 > 0 else 0
    complexity = np.sqrt(var2/var1)/mobility if var1 > 0 and mobility > 0 else 0
    return mobility, complexity

def wavelet_energy(data, wavelet="db4", level=6):
    coeffs = pywt.wavedec(data, wavelet, level=level)
    energies = [np.sum(c**2) for c in coeffs[1:level+1]]
    return energies

def teager_kaiser(data, levels=14):
    feats = []
    for k in range(1, levels+1):
        down = data[::k]
        if len(down) < 3:
            feats.append(0)
            continue
        psi = down[1:-1]**2 - down[:-2]*down[2:]
        feats.append(np.mean(np.abs(psi)))
    return feats

# --------------------------
# Main Feature Extraction
# --------------------------
def extract_features_window(data, sf):
    feats = []
    feats.append(np.var(data))
    feats.append(np.std(data))
    feats.append(np.ptp(data))
    feats.append(stats.skew(data))
    feats.append(stats.kurtosis(data))
    feats.append(np.sqrt(np.mean(data**2)))
    feats.append(np.quantile(data, 0.5))

    try: feats.append(ant.hurst_exp(data))
    except: feats.append(0)
    try: feats.append(ant.app_entropy(data))
    except: feats.append(0)
    try: feats.append(ant.decorr_time(data))
    except: feats.append(0)

    feats.append(bandpower(data, sf, (1,4)))
    feats.append(bandpower(data, sf, (4,8)))
    feats.append(bandpower(data, sf, (8,13)))
    feats.append(bandpower(data, sf, (13,30)))

    # Hjorth
    psd_mob, psd_comp = hjorth_params(np.abs(np.fft.rfft(data)))
    feats.append(psd_mob)
    feats.append(psd_comp)
    mob, comp = hjorth_params(data)
    feats.append(mob)
    feats.append(comp)

    feats.append(ant.higuchi_fd(data, kmax=10))
    feats.append(ant.katz_fd(data))
    feats.append(((data[:-1] * data[1:]) < 0).sum())
    feats.append(np.sum(np.abs(np.diff(data))))

    intercept, slope, mse, r2 = psd_features(data, sf)
    feats.extend([intercept, slope, mse, r2])

    try: feats.append(ant.spectral_entropy(data, sf, method='welch', normalize=True))
    except: feats.append(0)

    feats.append(np.sum(np.square(signal.filtfilt(*signal.butter(4, [1,4], btype="band", fs=sf), data))))
    feats.append(np.sum(np.square(signal.filtfilt(*signal.butter(4, [4,8], btype="band", fs=sf), data))))
    feats.append(np.sum(np.square(signal.filtfilt(*signal.butter(4, [8,13], btype="band", fs=sf), data))))
    feats.append(np.sum(np.square(signal.filtfilt(*signal.butter(4, [13,30], btype="band", fs=sf), data))))

    f, Pxx = signal.welch(data, sf, nperseg=min(256, len(data)))
    cum_power = np.cumsum(Pxx)
    total_power = cum_power[-1]
    idx_edge = np.where(cum_power >= 0.95*total_power)[0]
    feats.append(f[idx_edge[0]] if len(idx_edge) > 0 else 0)

    feats.extend(wavelet_energy(data, "db4", 6))
    feats.extend(teager_kaiser(data, 14))

    return np.array(feats)

def extract_features_channel(raw, ch_idx, sf, win_size=1.0, step=0.5, target_len=121):
    data = raw.get_data(picks=[ch_idx])[0]
    n_samples = len(data)
    win_samp = int(win_size * sf)
    step_samp = int(step * sf)
    feats = []
    for start in range(0, n_samples - win_samp, step_samp):
        seg = data[start:start+win_samp]
        feats.append(extract_features_window(seg, sf))
    feats = np.array(feats)

    # resample to fixed length (121 windows)
    if feats.shape[0] > 0:
        idx = np.linspace(0, feats.shape[0]-1, target_len).astype(int)
        feats = feats[idx]
    else:
        feats = np.zeros((target_len, len(FEATURES)))
    return feats

def process_file(fpath, root_dir, output_dir, sf=128):
    """Process one .fif file, extract features for all channels, and save npy outputs."""
    try:
        # preserve relative structure
        subdir = os.path.dirname(fpath)
        rel_path = os.path.relpath(subdir, root_dir)
        save_dir = os.path.join(output_dir, rel_path)
        os.makedirs(save_dir, exist_ok=True)

        subj_id = os.path.splitext(os.path.basename(fpath))[0]

        # check if all channel files already exist
        all_exist = all(
            os.path.exists(os.path.join(save_dir, f"{subj_id}_ch{ch}.npy"))
            for ch in range(19)
        )
        if all_exist:
            return f"⏩ Skipped {os.path.basename(fpath)} (already done)"

        # load raw only if needed
        raw = mne.io.read_raw_fif(fpath, preload=True, verbose="ERROR")

        for ch_idx, ch in enumerate(raw.ch_names[:19]):
            out_path = os.path.join(save_dir, f"{subj_id}_ch{ch_idx}.npy")
            if os.path.exists(out_path):
                continue  # skip individual channel if exists
            feats = extract_features_channel(raw, ch_idx, sf)
            np.save(out_path, feats)

        return f"✅ Processed {os.path.basename(fpath)}"

    except Exception as e:
        return f"❌ Error in {os.path.basename(fpath)}: {e}"


def process_all_parallel(root_dir, output_dir, sf=128, n_jobs=6):
    """Parallel version with resume support."""
    fif_files = []
    for subdir, _, files in os.walk(root_dir):
        for file in files:
            if file.endswith(".fif"):
                fif_files.append(os.path.join(subdir, file))

    print(f"Found {len(fif_files)} .fif files. Starting with {n_jobs} workers...")

    with ProcessPoolExecutor(max_workers=n_jobs) as executor:
        futures = [executor.submit(process_file, f, root_dir, output_dir, sf) for f in fif_files]
        for fut in as_completed(futures):
            print(fut.result())


if __name__ == "__main__":
    ROOT = r"C:\\Users\Sri Sudharshini KB\ADHD-final\segmented_data"
    OUT = r"C:\\Users\Sri Sudharshini KB\ADHD-final\\features"
    process_all_parallel(ROOT, OUT, sf=128, n_jobs=6)  # adjust n_jobs = CPU cores
