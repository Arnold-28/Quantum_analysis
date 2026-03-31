def detect_abnormality(signal):
    from scipy.signal import find_peaks
    import numpy as np

    peaks, _ = find_peaks(signal, distance=50)
    rr_intervals = np.diff(peaks)

    if len(rr_intervals) < 2:
        return "Insufficient Data"

    rr_mean = np.mean(rr_intervals)
    rr_std = np.std(rr_intervals)

    heart_rate = 60 / (rr_mean / 250)  # assuming 250 Hz sampling

    # 🧠 Simple medical logic
    if heart_rate < 60 or heart_rate > 100:
        return "Abnormal ECG ⚠️ (Heart Rate Issue)"

    if rr_std > 50:
        return "Abnormal ECG ⚠️ (Irregular Rhythm)"

    return "Normal ECG ✅"


def extract_ecg_features(signal, fs=360):
    from scipy.signal import find_peaks
    import numpy as np

    features = {}

    # Basic stats
    features["mean"] = float(np.mean(signal))
    features["std"] = float(np.std(signal))
    features["max"] = float(np.max(signal))
    features["min"] = float(np.min(signal))

    # R-peak detection
    peaks, _ = find_peaks(signal, distance=fs * 0.6)

    if len(peaks) > 1:
        rr_intervals = np.diff(peaks) / fs
        features["rr_mean"] = float(np.mean(rr_intervals))
        features["rr_std"] = float(np.std(rr_intervals))
        features["heart_rate"] = float(60 / features["rr_mean"]) if features["rr_mean"] > 0 else 0.0
    else:
        features["rr_mean"] = 0.0
        features["rr_std"] = 0.0
        features["heart_rate"] = 0.0

    # QRS width approximation around each detected R-peak.
    qrs_widths = []
    for p in peaks:
        left = max(0, p - 10)
        right = min(len(signal) - 1, p + 10)
        qrs_widths.append((right - left) / fs)

    features["qrs_mean"] = float(np.mean(qrs_widths)) if qrs_widths else 0.0

    return [
        features["mean"],
        features["std"],
        features["max"],
        features["min"],
        features["rr_mean"],
        features["rr_std"],
        features["heart_rate"],
        features["qrs_mean"],
    ]


def classify_ecg(features, model_pred, model_confidence=None):
    heart_rate = features[6]
    rr_std = features[5]
    qrs_mean = features[7]

    # Use model decision when confidence is reasonably high.
    if model_confidence is not None and model_confidence >= 0.60:
        return "Abnormal ECG ⚠️" if model_pred == 1 else "Normal ECG ✅"

    # Conservative rule-based checks for low-confidence predictions.
    if heart_rate < 40 or heart_rate > 150:
        return "Abnormal ECG ⚠️"

    if rr_std > 0.30 and (heart_rate < 55 or heart_rate > 110):
        return "Abnormal ECG ⚠️"

    if qrs_mean > 0.14:
        return "Abnormal ECG ⚠️"

    return "Abnormal ECG ⚠️" if model_pred == 1 else "Normal ECG ✅"


def cognitive_features(signal):
    from scipy.signal import find_peaks
    import numpy as np

    mean = np.mean(signal)
    std = np.std(signal)
    max_val = np.max(signal)
    min_val = np.min(signal)

    peaks, _ = find_peaks(signal, distance=50)
    rr_intervals = np.diff(peaks)
    rr_mean = np.mean(rr_intervals) if len(rr_intervals) > 0 else 0

    return np.array([mean, std, max_val, min_val, rr_mean])


def extract_ml_features(signal):
    import numpy as np

    # Rich 8-dim feature vector aligned with upgraded training script.
    return np.array(extract_ecg_features(signal), dtype=float)