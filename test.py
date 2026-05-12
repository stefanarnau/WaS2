# Imports
import h5py
import numpy as np
from scipy.ndimage import binary_closing
from skimage.morphology import remove_small_objects
import matplotlib.pyplot as plt
from scipy.signal import firwin, filtfilt, find_peaks
from scipy.signal import butter, sosfiltfilt




# Pathvars
path_in = "/mnt/data_fast/WaS2_test/"

# Set sampling rate
fs = 500

# Get the filled matrix
f= h5py.File(path_in + 'WaS2_018_v03_predictmissing_heeltoe_xyz.mat', 'r')
FootMarkers = f['FootMarkers']
segments = FootMarkers['segments']
seg0_ref = segments[0, 3]
seg0 = f[seg0_ref]
data_filled = seg0['filled_matrix'][:]

# Crop in time for now...
data_filled = data_filled[:, :100*fs]


# Marker columns (the vertical y-axis, zero-based indexing):
# Left Heel  = 1
# Right Heel = 4
# Left Toe   = 7
# Right Toe  = 10
heelL = data_filled[1, :]
heelR = data_filled[4, :]
toeL  = data_filled[7, :]
toeR  = data_filled[10, :]



sos_slow = butter(
    4,
    0.2,          # keep all components below 0.35 Hz
    btype="lowpass",
    fs=fs,
    output="sos"
)

heelL_slow = sosfiltfilt(sos_slow, heelL)
toeL_slow  = sosfiltfilt(sos_slow, toeL)
heelR_slow = sosfiltfilt(sos_slow, heelR)
toeR_slow  = sosfiltfilt(sos_slow, toeR)

heelL = heelL - heelL_slow
toeL  = toeL  - toeL_slow
heelR = heelR - heelR_slow
toeR  = toeR  - toeR_slow


# ---------------------------------------------------
# Low-pass filter
# ---------------------------------------------------

b = firwin(
    numtaps=int(fs * 0.2),
    cutoff=6,
    fs=fs
)

heelL = filtfilt(b, [1], heelL)
toeL  = filtfilt(b, [1], toeL)
heelR = filtfilt(b, [1], heelR)
toeR  = filtfilt(b, [1], toeR)


# ---------------------------------------------------
# Heel-strike detection
# ---------------------------------------------------

t = np.arange(len(heelL)) / fs

min_step_interval = int(0.45 * fs)

hsL, _ = find_peaks(
    -heelL,
    prominence=0.02,
    distance=min_step_interval
)

hsR, _ = find_peaks(
    -heelR,
    prominence=0.02,
    distance=min_step_interval
)


# ---------------------------------------------------
# Toe-off detection:
# onset of sustained upward toe velocity
# ---------------------------------------------------

def contact_from_hs_to_toe_lift_onset(
    n, hs, toe, fs,
    min_stance_sec=0.35,
    max_stance_frac=0.90,
    vel_thresh=0.035,
    sustain_sec=0.05,
    min_lift=0.025
):
    contact = np.zeros(n, dtype=bool)
    toe_offs = []

    vtoe = np.gradient(toe) * fs

    min_stance = int(min_stance_sec * fs)
    sustain = int(sustain_sec * fs)

    for i in range(len(hs) - 1):
        start = hs[i]
        next_hs = hs[i + 1]

        search_start = start + min_stance
        search_end = start + int(max_stance_frac * (next_hs - start))

        if search_end <= search_start + sustain:
            continue

        base = np.percentile(toe[start:search_start], 20)

        idx = None

        for k in range(search_start, search_end - sustain):
            sustained_up = np.all(vtoe[k:k+sustain] > vel_thresh)

            future_end = min(k + int(0.15 * fs), n)
            meaningful_lift = np.max(toe[k:future_end]) > base + min_lift

            if sustained_up and meaningful_lift:
                idx = k
                break

        if idx is None:
            continue

        contact[start:idx] = True
        toe_offs.append(idx)

    return contact, np.array(toe_offs, dtype=int)


leftOnGround, toL_selected = contact_from_hs_to_toe_lift_onset(
    len(heelL), hsL, toeL, fs,
    min_stance_sec=0.35,
    vel_thresh=0.035,
    sustain_sec=0.05,
    min_lift=0.025
)

rightOnGround, toR_selected = contact_from_hs_to_toe_lift_onset(
    len(heelR), hsR, toeR, fs,
    min_stance_sec=0.4,
    vel_thresh=0.035,
    sustain_sec=0.05,
    min_lift=0.035
)


# ---------------------------------------------------
# Support state
# 0 = none
# 1 = left
# 2 = right
# 3 = double
# ---------------------------------------------------

footContact = np.zeros(len(heelL), dtype=int)

footContact[leftOnGround & ~rightOnGround] = 1
footContact[rightOnGround & ~leftOnGround] = 2
footContact[leftOnGround & rightOnGround] = 3


# ---------------------------------------------------
# Plot
# ---------------------------------------------------

fig, ax = plt.subplots(3, 1, figsize=(18, 9), sharex=True)

ax[0].plot(t, heelL, label="Left heel")
ax[0].plot(t, toeL, label="Left toe")
ax[0].plot(t[hsL], heelL[hsL], "v", label="Left heel strike")
ax[0].plot(t[toL_selected], toeL[toL_selected], "^", label="Left toe off")

ax[0].step(
    t,
    leftOnGround.astype(float) * np.max(heelL),
    where="post",
    linewidth=2,
    label="Left contact"
)

ax[0].set_ylabel("Height [m]")
ax[0].set_title("Left foot")
ax[0].legend()
ax[0].grid(True, alpha=0.3)


ax[1].plot(t, heelR, label="Right heel")
ax[1].plot(t, toeR, label="Right toe")
ax[1].plot(t[hsR], heelR[hsR], "v", label="Right heel strike")
ax[1].plot(t[toR_selected], toeR[toR_selected], "^", label="Right toe off")

ax[1].step(
    t,
    rightOnGround.astype(float) * np.max(heelR),
    where="post",
    linewidth=2,
    label="Right contact"
)

ax[1].set_ylabel("Height [m]")
ax[1].set_title("Right foot")
ax[1].legend()
ax[1].grid(True, alpha=0.3)


ax[2].step(t, footContact, where="post", linewidth=2)

ax[2].set_yticks([0, 1, 2, 3])
ax[2].set_yticklabels(["none", "left", "right", "double"])

ax[2].set_xlabel("Time [s]")
ax[2].set_ylabel("Support")
ax[2].set_title("Support state")
ax[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()


aa=bb



# ---------------------------------------------------
# Moving floor estimate
# ---------------------------------------------------

win = int(3 * fs)

floorHeelL = moving_percentile(heelL, 5, win)
floorToeL  = moving_percentile(toeL,  5, win)

floorHeelR = moving_percentile(heelR, 5, win)
floorToeR  = moving_percentile(toeR,  5, win)


# ---------------------------------------------------
# Clearance above local floor
# ---------------------------------------------------

heelClearanceL = heelL - floorHeelL
toeClearanceL  = toeL  - floorToeL

heelClearanceR = heelR - floorHeelR
toeClearanceR  = toeR  - floorToeR


# ---------------------------------------------------
# Contact detection
# ---------------------------------------------------

heelThresh = 0.01
toeThresh  = 0.01

leftOnGround = (
    (heelClearanceL < heelThresh) |
    (toeClearanceL  < toeThresh)
)

rightOnGround = (
    (heelClearanceR < heelThresh) |
    (toeClearanceR  < toeThresh)
)


# ---------------------------------------------------
# Cleanup
# ---------------------------------------------------

min_samples = int(0.12 * fs)

leftOnGround = remove_small_objects(
    leftOnGround,
    min_size=min_samples
)

rightOnGround = remove_small_objects(
    rightOnGround,
    min_size=min_samples
)

leftOnGround = binary_closing(
    leftOnGround,
    structure=np.ones(min_samples)
)

rightOnGround = binary_closing(
    rightOnGround,
    structure=np.ones(min_samples)
)


# ---------------------------------------------------
# Support state
# ---------------------------------------------------

footContact = np.zeros(len(heelL), dtype=int)

footContact[leftOnGround  & ~rightOnGround] = 1
footContact[rightOnGround & ~leftOnGround] = 2
footContact[leftOnGround  & rightOnGround] = 3




t = np.arange(len(heelL)) / fs

fig, ax = plt.subplots(
    3,
    1,
    figsize=(14,8),
    sharex=True
)

# ---------------------------------------------------
# Left foot
# ---------------------------------------------------

ax[0].plot(t, heelL, label="Left heel")
ax[0].plot(t, toeL,  label="Left toe")

ax[0].plot(
    t,
    leftOnGround.astype(float) * np.max(heelL),
    linewidth=2,
    label="Left contact"
)

ax[0].set_ylabel("Height [m]")
ax[0].set_title("Left foot")
ax[0].legend()

# ---------------------------------------------------
# Right foot
# ---------------------------------------------------

ax[1].plot(t, heelR, label="Right heel")
ax[1].plot(t, toeR,  label="Right toe")

ax[1].plot(
    t,
    rightOnGround.astype(float) * np.max(heelR),
    linewidth=2,
    label="Right contact"
)

ax[1].set_ylabel("Height [m]")
ax[1].set_title("Right foot")
ax[1].legend()

# ---------------------------------------------------
# Support state
# ---------------------------------------------------

ax[2].step(
    t,
    footContact,
    where="post",
    linewidth=2
)

ax[2].set_yticks([0,1,2,3])
ax[2].set_yticklabels([
    "none",
    "left",
    "right",
    "double"
])

ax[2].set_ylabel("Support")
ax[2].set_xlabel("Time [s]")
ax[2].set_title("Support state")

plt.tight_layout()
plt.show()