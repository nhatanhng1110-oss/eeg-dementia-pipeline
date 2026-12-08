"""Shared settings for the EEG dementia pipeline (AD / FTD / healthy controls, OpenNeuro ds004504)."""

FS = 128                      # all signals are resampled to this rate (Hz)
WIN_SEC = 4.0                 # window length in seconds
OVERLAP = 0.5                 # 50 % overlap between windows
WIN = int(FS * WIN_SEC)       # samples per window (512)
STEP = int(WIN * (1 - OVERLAP))

WELCH_NPERSEG = 2 * FS        # 2-second Hann segments, 50 % overlap -> 0.5 Hz resolution

BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
TOTAL_BAND = (0.5, 45)
APERIODIC_RANGE = (2, 40)     # Hz range for the straight-line fit of log power vs log frequency

CHANNELS = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T3", "C3", "Cz",
            "C4", "T4", "T5", "P3", "Pz", "P4", "T6", "O1", "O2"]
ALIASES = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}   # newer 10-10 names -> 10-20 names

REGIONS = {
    "frontal": ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8"],
    "central": ["C3", "Cz", "C4"],
    "temporal": ["T3", "T4", "T5", "T6"],
    "parietal": ["P3", "Pz", "P4"],
    "occipital": ["O1", "O2"],
}
CHANNELS_8 = ["Fp1", "Fp2", "F3", "F4", "T3", "T4", "P3", "P4"]
CHANNELS_4 = ["Fp1", "Fp2", "F3", "F4"]

CONNECTIVITY = ("plv",)       # add "wpli" to compute the weighted phase-lag index as well
LABELS = {"A": "AD", "F": "FTD", "C": "CN"}   # Group column of participants.tsv
RANDOM_SEED = 42

# Binary tasks: the first class is the "positive" class for sensitivity and AUROC.
TASKS = {
    "AD_vs_CN": ("AD", "CN"),
    "FTD_vs_CN": ("FTD", "CN"),
    "AD_vs_FTD": ("AD", "FTD"),
    "3class": ("AD", "FTD", "CN"),
}
