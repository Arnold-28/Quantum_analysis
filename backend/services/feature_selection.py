import numpy as np
from scipy.signal import find_peaks
from sklearn.feature_selection import mutual_info_regression

def extract_features(signal):
    # Basic statistical features
    mean = np.mean(signal)
    std = np.std(signal)
    max_val = np.max(signal)
    min_val = np.min(signal)

    # Peak detection (ECG specific)
    peaks, _ = find_peaks(signal, distance=50)
    rr_intervals = np.diff(peaks)

    rr_mean = np.mean(rr_intervals) if len(rr_intervals) > 0 else 0
    rr_std = np.std(rr_intervals) if len(rr_intervals) > 0 else 0

    # Feature vector
    features = np.array([mean, std, max_val, min_val, rr_mean, rr_std])

    return features


# 🧠 Cognitive Feature Selection
def cognitive_feature_selection(features):
    """
    Simulates human decision-making:
    1. Remove low-variance features
    2. Remove redundant features (correlation)
    3. Rank using mutual information
    """

    # Step 1: Variance Filtering
    variance = np.var(features)
    if variance < 1e-5:
        return features  # if all features almost same

    # Step 2: Normalize features
    norm_features = (features - np.mean(features)) / (np.std(features) + 1e-8)

    # Step 3: Correlation Filtering (simple version)
    # Remove redundant features
    selected = []
    threshold = 0.9

    for i in range(len(norm_features)):
        keep = True
        for j in selected:
            corr = np.corrcoef(norm_features[i], norm_features[j])[0, 1]
            if abs(corr) > threshold:
                keep = False
                break
        if keep:
            selected.append(i)

    reduced_features = norm_features[selected]

    # Step 4: Mutual Information Ranking (simulate cognitive importance)
    if len(reduced_features) > 1:
        # Fake target (since unsupervised here)
        target = np.arange(len(reduced_features))
        mi = mutual_info_regression(
            reduced_features.reshape(-1, 1),
            target
        )
        ranked_indices = np.argsort(mi)[::-1]
        reduced_features = reduced_features[ranked_indices]

    return reduced_features


# 🔥 Final Combined Function
def cognitive_features(signal):
    features = extract_features(signal)
    selected_features = cognitive_feature_selection(features)
    return selected_features