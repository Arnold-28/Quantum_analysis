import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from qiskit.circuit.library import real_amplitudes, zz_feature_map
from qiskit_machine_learning.algorithms import VQC


def main() -> None:
    np.random.seed(42)

    try:
        from services.feature_extraction import extract_ecg_features
    except Exception:
        from backend.services.feature_extraction import extract_ecg_features

    X_path = "X_10000.npy"
    y_path = "y_10000.npy"
    X_raw = np.load(X_path)
    y = np.load(y_path)

    print("Loaded dataset files:", X_path, y_path)
    print("Raw X shape:", X_raw.shape)
    print("Raw y shape:", y.shape)
    print("Normal:", int(np.sum(y == 0)))
    print("Abnormal:", int(np.sum(y == 1)))

    # Extract robust ECG features used by backend inference.
    X_features = np.array([extract_ecg_features(signal) for signal in X_raw], dtype=float)

    # Balance classes to avoid bias toward the majority class.
    idx_normal = np.where(y == 0)[0]
    idx_abnormal = np.where(y == 1)[0]
    min_count = min(len(idx_normal), len(idx_abnormal))
    if min_count == 0:
        raise RuntimeError("Dataset must contain both normal and abnormal classes.")

    np.random.shuffle(idx_normal)
    np.random.shuffle(idx_abnormal)
    selected = np.concatenate([idx_normal[:min_count], idx_abnormal[:min_count]])
    np.random.shuffle(selected)

    X_features = X_features[selected]
    y = y[selected]

    print("Balanced total:", len(X_features))
    print("Balanced normal:", int(np.sum(y == 0)))
    print("Balanced abnormal:", int(np.sum(y == 1)))

    X_train, X_test, y_train, y_test = train_test_split(
        X_features, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    feature_dim = X_train.shape[1]
    feature_map = zz_feature_map(feature_dimension=feature_dim, reps=2)
    ansatz = real_amplitudes(num_qubits=feature_dim, reps=2)

    vqc = VQC(
        feature_map=feature_map,
        ansatz=ansatz,
    )

    print("Training VQC model...")
    vqc.fit(X_train, y_train)

    score = vqc.score(X_test, y_test)
    print(f"Quantum Model Accuracy: {score:.4f}")

    joblib.dump((vqc, scaler), "quantum_model.pkl")
    print("quantum_model.pkl saved. Backend /analyze will use this model.")


if __name__ == "__main__":
    main()
