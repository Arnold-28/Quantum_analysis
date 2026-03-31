import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

from qiskit.circuit.library import RealAmplitudes, ZZFeatureMap
from qiskit_machine_learning.algorithms import VQC

from dataset_loader import load_mitbih_samples
from services.feature_extraction import extract_ecg_features


def _balance_binary_classes(X, y):
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2:
        return X, y

    min_count = int(np.min(counts))
    selected_indices = []
    for cls in classes:
        cls_indices = np.where(y == cls)[0]
        np.random.shuffle(cls_indices)
        selected_indices.extend(cls_indices[:min_count])

    selected_indices = np.array(selected_indices)
    np.random.shuffle(selected_indices)
    return X[selected_indices], y[selected_indices]


def main():
    print("Loading ECG dataset...")
    X, y = load_mitbih_samples(400)

    print("\n===== DATASET USED =====")
    print("Source: MIT-BIH records ['100', '101', '102', '103', '104', '105']")
    print("Loader: load_mitbih_samples(400)")
    print("Raw X shape:", X.shape)
    print("Raw y shape:", y.shape)
    preview_n = min(5, len(X))
    if preview_n > 0:
        print("Sample labels (first 5):", y[:preview_n].tolist())
        print("First sample, first 10 points:", np.asarray(X[0][:10], dtype=float).tolist())

    print("Total samples:", len(X))
    print("Normal samples:", int(np.sum(y == 0)))
    print("Abnormal samples:", int(np.sum(y == 1)))

    if len(X) < 4:
        raise RuntimeError("Not enough ECG samples to train/test split.")

    X_features = np.array([extract_ecg_features(x) for x in X], dtype=float)
    if len(X_features) > 0:
        print("Feature vector length:", len(X_features[0]))
        print("Feature preview (first 3 rows):", X_features[:3].tolist())

    # Balance classes before splitting.
    X_balanced, y_balanced = _balance_binary_classes(X_features, y)

    print("Balanced total:", len(X_balanced))
    print("Normal:", int(np.sum(y_balanced == 0)))
    print("Abnormal:", int(np.sum(y_balanced == 1)))

    X_train, X_test, y_train_raw, y_test_raw = train_test_split(
        X_balanced,
        y_balanced,
        test_size=0.2,
        random_state=42,
        stratify=y_balanced if len(np.unique(y_balanced)) > 1 else None,
    )

    print("Train size:", len(X_train))
    print("Test size:", len(X_test))

    print("\n===== DATASET INFO =====")
    print("Total samples:", len(X))
    print("Normal:", int(np.sum(y == 0)))
    print("Abnormal:", int(np.sum(y == 1)))

    print("\n===== AFTER BALANCING =====")
    print("Total:", len(X_balanced))
    print("Normal:", int(np.sum(y_balanced == 0)))
    print("Abnormal:", int(np.sum(y_balanced == 1)))

    print("\n===== TRAIN / TEST =====")
    print("Train:", len(X_train))
    print("Test:", len(X_test))

    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    encoder = OneHotEncoder(sparse_output=False)
    y_train = encoder.fit_transform(y_train_raw.reshape(-1, 1))
    y_test = encoder.transform(y_test_raw.reshape(-1, 1))

    feature_dim = X_train.shape[1]
    feature_map = ZZFeatureMap(feature_dimension=feature_dim, reps=2)
    ansatz = RealAmplitudes(feature_dim, reps=2)

    # Import COBYLA across qiskit package variants.
    try:
        from qiskit_algorithms.optimizers import COBYLA
    except Exception:
        from qiskit.algorithms.optimizers import COBYLA

    vqc = VQC(
        feature_map=feature_map,
        ansatz=ansatz,
        optimizer=COBYLA(maxiter=150),
    )

    print("Training Quantum Model...")
    vqc.fit(X_train, y_train)

    try:
        probs = np.asarray(vqc.predict_proba(X_test), dtype=float)
    except Exception:
        preds_fallback = np.asarray(vqc.predict(X_test))
        if preds_fallback.ndim == 1:
            probs = np.zeros((len(preds_fallback), y_test.shape[1]), dtype=float)
            for idx, lbl in enumerate(preds_fallback.astype(int)):
                probs[idx, lbl] = 1.0
        else:
            probs = preds_fallback

    confidence = np.max(probs, axis=1)
    pred_labels = np.argmax(probs, axis=1)
    true_labels = np.argmax(y_test, axis=1)

    accuracy = np.mean(pred_labels == true_labels)
    print("Accuracy:", float(accuracy))
    for i in range(len(pred_labels)):
        print(f"Prediction: {int(pred_labels[i])}, Confidence: {float(confidence[i]):.2f}")

    # Keep saved artifact format compatible with backend loader.
    joblib.dump((vqc, scaler), "quantum_model.pkl")
    print("Model saved as quantum_model.pkl")


if __name__ == "__main__":
    main()
