MODULATION_CLASSES: list[str] = [
    "AM",
    "FM",
    "BPSK",
    "QPSK",
    "8PSK",
    "16QAM",
    "Noise",
]

ANOMALY_TYPES: list[str] = [
    "none",
    "cw_spur",
    "burst",
    "wideband_jammer",
]

ANOMALY_DISCLAIMER: str = (
    "An anomaly means the signal looks unusual compared with the training data. "
    "It does not indicate malicious activity."
)

ALLOWED_EXTENSIONS: set[str] = {".npy", ".npz", ".csv", ".complex64"}
