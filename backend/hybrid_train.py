"""
HYBRID CLASSICAL + QUANTUM ECG TRAINING PIPELINE
Strategy: Feature Engineering -> Classical NN -> VQC -> Evaluate

HOW TO RUN:
    cd backend
    python hybrid_train.py

WHAT IT PRODUCES:
    quantum_model.pkl   - the hybrid model used by main.py /analyze endpoint
    classical_model.pkl - the classical baseline for comparison in viva
"""

# --- Standard Library --------------------------------------------------------
import time
import warnings
warnings.filterwarnings("ignore")

# --- Third-Party -------------------------------------------------------------
import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

# --- Qiskit ------------------------------------------------------------------
from qiskit.circuit.library import RealAmplitudes, ZZFeatureMap
from qiskit_machine_learning.algorithms import VQC

try:
    from qiskit_algorithms.optimizers import COBYLA
except ImportError:
    from qiskit.algorithms.optimizers import COBYLA

# --- Project Imports ---------------------------------------------------------
from services.feature_extraction import extract_ecg_features

def global_parity(x: int) -> int:
    """Global interpret function for VQC to enable joblib pickling."""
    return bin(x).count("1") % 2


# =============================================================================
# SECTION 1 - DATA LOADING
# =============================================================================

def load_dataset():
    """
    Load the pre-generated MIT-BIH dataset (.npy files).
    Falls back to live MIT-BIH download if the .npy files are not found.
    """
    import os

    X_path = "X_10000.npy"
    y_path = "y_10000.npy"

    if os.path.exists(X_path) and os.path.exists(y_path):
        print("[DATA] Loading from saved files: " + X_path + ", " + y_path)
        X_raw = np.load(X_path)
        y     = np.load(y_path)
    else:
        print("[DATA] .npy files not found -- downloading from MIT-BIH (wfdb)...")
        from generate_dataset import generate_ecg_dataset
        X_raw, y = generate_ecg_dataset(target_samples=10000)
        np.save(X_path, X_raw)
        np.save(y_path, y)
        print("[DATA] Saved " + str(len(X_raw)) + " samples to disk.")

    print("[DATA] Raw X shape : " + str(X_raw.shape))
    print("[DATA] Raw y shape : " + str(y.shape))
    print("[DATA] Normal      : " + str(int(np.sum(y == 0))))
    print("[DATA] Abnormal    : " + str(int(np.sum(y == 1))))
    return X_raw, y


# =============================================================================
# SECTION 2 - FEATURE EXTRACTION  (8-dimensional vector per signal)
# =============================================================================

def extract_features(X_raw):
    """
    Convert raw ECG segments into rich 8-dim feature vectors:
      [mean, std, max, min, rr_mean, rr_std, heart_rate, qrs_mean]
    This is the SAME function used in main.py /analyze -- 100% compatible.
    """
    print("[FEAT] Extracting features from raw ECG segments...")
    X_feat = np.array([extract_ecg_features(sig) for sig in X_raw], dtype=float)
    print("[FEAT] Feature matrix shape : " + str(X_feat.shape))
    print("[FEAT] Example (first row)  : " + str(np.round(X_feat[0], 4).tolist()))
    return X_feat


# =============================================================================
# SECTION 3 - DATA AUGMENTATION + NOISE INJECTION
# =============================================================================

def augment_data(X, y, noise_sigma=0.01, copies=1):
    """
    Augment minority class with slight Gaussian noise copies.
    Improves generalisation without needing extra real data.
    """
    idx_minority = np.where(y == 1)[0]
    X_aug, y_aug = [X], [y]

    for _ in range(copies):
        noise = np.random.normal(0, noise_sigma, size=X[idx_minority].shape)
        X_aug.append(X[idx_minority] + noise)
        y_aug.append(y[idx_minority])

    X_out = np.vstack(X_aug)
    y_out = np.concatenate(y_aug)
    print(
        "[AUG]  After augmentation: " + str(len(X_out)) + " samples"
        + "  (Normal: " + str(int(np.sum(y_out == 0)))
        + ", Abnormal: " + str(int(np.sum(y_out == 1))) + ")"
    )
    return X_out, y_out


# =============================================================================
# SECTION 4 - CLASS BALANCING
# =============================================================================

def balance_classes(X, y):
    """Under-sample majority class so both classes are equal."""
    classes, counts = np.unique(y, return_counts=True)
    min_count = int(np.min(counts))
    selected  = []

    for cls in classes:
        idx = np.where(y == cls)[0]
        np.random.shuffle(idx)
        selected.extend(idx[:min_count])

    selected = np.array(selected)
    np.random.shuffle(selected)
    print(
        "[BAL]  Balanced: " + str(len(selected)) + " samples"
        + "  (each class: " + str(min_count) + ")"
    )
    return X[selected], y[selected]


# =============================================================================
# SECTION 5 - PREPROCESSING (MinMax Normalization)
# =============================================================================

def preprocess(X_train, X_test):
    """Normalize features to [0, 1] range -- required for quantum angle encoding."""
    scaler  = MinMaxScaler()
    X_tr_sc = scaler.fit_transform(X_train)
    X_te_sc = scaler.transform(X_test)
    print("[PREP] Normalized to [0, 1] -- scaler fitted on train set only")
    return X_tr_sc, X_te_sc, scaler


# =============================================================================
# SECTION 6 - CLASSICAL BASELINE MODEL (MLP Neural Network)
# =============================================================================

def train_classical_model(X_train, y_train, X_test, y_test):
    """
    Classical MLP baseline:
        Dense(64) -> ReLU -> Dense(32) -> ReLU -> Output(2)
    Serves as the comparison model for viva.
    """
    print("\n" + "-" * 60)
    print("  CLASSICAL MODEL (MLP Neural Network)")
    print("-" * 60)

    clf = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        max_iter=200,
        random_state=42,
        early_stopping=True,
        n_iter_no_change=10,
        validation_fraction=0.1,
    )
    t0      = time.time()
    clf.fit(X_train, y_train)
    elapsed = time.time() - t0

    y_pred = clf.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    prec   = precision_score(y_test, y_pred, zero_division=0)
    rec    = recall_score(y_test, y_pred, zero_division=0)
    f1     = f1_score(y_test, y_pred, zero_division=0)
    cm     = confusion_matrix(y_test, y_pred)

    print(f"  Training time  : {elapsed:.1f}s")
    print(f"  Accuracy       : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"  Precision      : {prec:.4f}")
    print(f"  Recall         : {rec:.4f}")
    print(f"  F1-Score       : {f1:.4f}")
    print(f"  Confusion Mat  :\n{cm}")
    print(classification_report(y_test, y_pred, target_names=["Normal", "Abnormal"]))

    joblib.dump(clf, "classical_model.pkl")
    print("  [SAVE] classical_model.pkl saved")
    return clf, {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


# =============================================================================
# SECTION 7 - PROGRESSIVE QUANTUM TRAINING  (Stage 1 -> 2 -> 3)
# =============================================================================

STAGES = [
    {"name": "Stage 1 (warm-up)", "n": 300, "maxiter": 30},
    {"name": "Stage 2 (medium)",  "n": 600, "maxiter": 50},
    {"name": "Stage 3 (full)",    "n": 1000, "maxiter": 75},
]
# Total circuit evaluations: ~300*30 + 600*50 + 1000*75 = 9000+30000+75000 = 114,000
# Estimated time: ~45-60 minutes  (vs 18+ hours with original settings)

QUBITS = 4   # feature_dim reduced to 4 for the quantum circuit


def train_quantum_model(X_train, y_train, X_test, y_test, scaler):
    """
    Hybrid Quantum Pipeline:
        Features (8-dim) -> PCA (4-dim) -> ZZFeatureMap -> VQC -> Output

    Progressive training prevents gradient crashes and speeds convergence.
    """
    from sklearn.decomposition import PCA

    print("\n" + "-" * 60)
    print("  QUANTUM MODEL  (VQC with ZZFeatureMap + RealAmplitudes)")
    print("-" * 60)

    # Reduce 8-dim features to 4 dimensions for the quantum circuit
    pca    = PCA(n_components=QUBITS)
    X_tr_q = pca.fit_transform(X_train)
    X_te_q = pca.transform(X_test)

    # Re-normalize after PCA so values stay in [0, pi] for angle encoding
    q_scaler = MinMaxScaler(feature_range=(0, np.pi))
    X_tr_q   = q_scaler.fit_transform(X_tr_q)
    X_te_q   = q_scaler.transform(X_te_q)

    print(f"  Quantum feature dim : {QUBITS} qubits  (PCA 8 -> {QUBITS})")

    # One-hot encode labels for VQC
    encoder = OneHotEncoder(sparse_output=False)
    y_tr_oh = encoder.fit_transform(y_train.reshape(-1, 1))
    y_te_oh = encoder.transform(y_test.reshape(-1, 1))

    # Build circuit -- ZZFeatureMap + RealAmplitudes ansatz
    feature_map = ZZFeatureMap(feature_dimension=QUBITS, reps=2)
    ansatz      = RealAmplitudes(QUBITS, reps=2)

    vqc           = None
    final_metrics = {}

    for stage in STAGES:
        n    = stage["n"]
        name = stage["name"]
        itr  = stage["maxiter"]

        # Sub-sample for this stage
        if n is not None and n < len(X_tr_q):
            idx    = np.random.choice(len(X_tr_q), n, replace=False)
            Xs, ys = X_tr_q[idx], y_tr_oh[idx]
        else:
            Xs, ys = X_tr_q, y_tr_oh
            n      = len(Xs)

        print(f"\n  >> {name}  --  {n} samples, COBYLA maxiter={itr}")

        optimizer = COBYLA(maxiter=itr)
        vqc = VQC(
            feature_map=feature_map,
            ansatz=ansatz,
            optimizer=optimizer,
            interpret=global_parity,
            output_shape=2
        )

        t0      = time.time()
        vqc.fit(Xs, ys)
        elapsed = time.time() - t0
        print(f"    Training time : {elapsed:.1f}s")

        # Evaluate on test set after each stage
        try:
            probs = np.asarray(vqc.predict_proba(X_te_q), dtype=float)
        except Exception:
            raw = np.asarray(vqc.predict(X_te_q))
            if raw.ndim == 1:
                probs = np.zeros((len(raw), 2), dtype=float)
                for i, lbl in enumerate(raw.astype(int)):
                    probs[i, min(lbl, 1)] = 1.0
            else:
                probs = raw

        pred = np.argmax(probs, axis=1)
        true = np.argmax(y_te_oh, axis=1)
        acc  = accuracy_score(true, pred)
        prec = precision_score(true, pred, zero_division=0)
        rec  = recall_score(true, pred, zero_division=0)
        f1   = f1_score(true, pred, zero_division=0)

        print(f"    Accuracy  : {acc:.4f}  ({acc*100:.2f}%)")
        print(f"    Precision : {prec:.4f}   Recall : {rec:.4f}   F1 : {f1:.4f}")

        final_metrics = {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}

    # Full classification report from final stage
    true_final = np.argmax(y_te_oh, axis=1)
    try:
        raw_probs = np.asarray(vqc.predict_proba(X_te_q), dtype=float)
    except Exception:
        raw_probs = np.eye(2)[np.asarray(vqc.predict(X_te_q)).astype(int)]
    pred_final = np.argmax(raw_probs, axis=1)

    cm = confusion_matrix(true_final, pred_final)
    print(f"\n  Confusion Matrix:\n{cm}")
    print(classification_report(true_final, pred_final, target_names=["Normal", "Abnormal"]))

    # Save -- wrapped scaler keeps main.py /analyze unchanged
    combined_scaler = _QuantumScalerWrapper(scaler, pca, q_scaler)
    joblib.dump((vqc, combined_scaler, encoder), "quantum_model.pkl")
    print("  [SAVE] quantum_model.pkl saved  (VQC + combined scaler)")

    return vqc, final_metrics


# =============================================================================
# HELPER - Scaler wrapper so main.py stays unchanged
# =============================================================================

class _QuantumScalerWrapper:
    """
    Chains (MinMaxScaler -> PCA -> MinMaxScaler[0,pi]) into a single object
    so that main.py can call: feature_scaler.transform([ml_features])
    and receive the 4-dim quantum-ready vector back.
    """

    def __init__(self, mm_scaler, pca, q_scaler):
        self.mm_scaler = mm_scaler
        self.pca       = pca
        self.q_scaler  = q_scaler

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        X = self.mm_scaler.transform(X)
        X = self.pca.transform(X)
        X = self.q_scaler.transform(X)
        return X


# =============================================================================
# SECTION 8 - COMPARISON TABLE
# =============================================================================

def print_comparison(classical_metrics, quantum_metrics):
    print("\n" + "=" * 60)
    print("  FINAL MODEL COMPARISON  (use this in viva!)")
    print("=" * 60)
    header = f"  {'Metric':<14} {'Classical (MLP)':>16} {'Quantum (VQC)':>16}"
    print(header)
    print("  " + "-" * (len(header) - 2))

    for key in ("accuracy", "precision", "recall", "f1"):
        cv     = classical_metrics.get(key, 0)
        qv     = quantum_metrics.get(key, 0)
        winner = "^ Quantum" if qv > cv else ("= Tie" if qv == cv else "^ Classical")
        print(f"  {key.capitalize():<14} {cv*100:>14.2f}%  {qv*100:>14.2f}%  {winner}")

    print("=" * 60)


# =============================================================================
# MAIN
# =============================================================================

def main():
    np.random.seed(42)

    print("\n" + "=" * 62)
    print("  HYBRID ECG TRAINING PIPELINE - START")
    print("=" * 62 + "\n")

    # 1. Load data
    X_raw, y = load_dataset()

    # 2. Feature extraction (8-dim vector per signal)
    X_feat = extract_features(X_raw)

    # 3. Augment minority class with noise copies
    X_feat, y = augment_data(X_feat, y, noise_sigma=0.01, copies=1)

    # 4. Balance classes (under-sample majority)
    X_feat, y = balance_classes(X_feat, y)

    # 5. Train / test split (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X_feat, y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
    print("[SPLIT] Train: " + str(len(X_train)) + "  Test: " + str(len(X_test)))

    # 6. Normalize to [0, 1]
    X_train, X_test, scaler = preprocess(X_train, X_test)

    # 7. Classical MLP baseline
    _, classical_metrics = train_classical_model(X_train, y_train, X_test, y_test)

    # 8. Hybrid Quantum model (progressive 3-stage training)
    _, quantum_metrics = train_quantum_model(X_train, y_train, X_test, y_test, scaler)

    # 9. Side-by-side comparison table
    print_comparison(classical_metrics, quantum_metrics)

    print("\nTraining complete. Files saved:")
    print("     quantum_model.pkl   -- used by /analyze endpoint")
    print("     classical_model.pkl -- comparison baseline\n")


if __name__ == "__main__":
    main()
