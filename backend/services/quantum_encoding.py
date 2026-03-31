from qiskit import QuantumCircuit
import numpy as np

def encode(features):
    n = len(features)
    qc = QuantumCircuit(n)

    features = np.array(features)
    features = (features - features.min()) / (features.max() - features.min() + 1e-8)
    features = features * np.pi

    for i in range(n):
        qc.ry(features[i], i)

    for i in range(n - 1):
        qc.cx(i, i + 1)

    return qc