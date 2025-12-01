import numpy as np
import mne

# Load original
orig = mne.io.read_raw_fif("ADHD_part1_filtered\\v1p_filtered.fif", preload=True)
orig_data = orig.get_data()

# Load all segments
seg_data = []
for i in range(1, 6):   # if you used 5 segments
    seg = mne.io.read_raw_fif(f"ADHD_part1_filtered_segmented\\5_segments\\v1p_filtered_seg{i}.fif", preload=True)
    seg_data.append(seg.get_data())

reconstructed = np.hstack(seg_data)

# Compare shapes and values
print("Original:", orig_data.shape)
print("Reconstructed:", reconstructed.shape)
print("Difference (mean abs):", np.mean(np.abs(orig_data - reconstructed)))
