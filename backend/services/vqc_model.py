from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
import numpy as np

def run_vqc(features):
    n_qubits = len(features)
    shots = 1024

    if n_qubits == 0:
        return {
            "counts": {},
            "probabilities": {},
            "dominant_state": "",
            "entropy": 0.0
        }

    qc = QuantumCircuit(n_qubits)

    # 🔹 Angle Encoding (data → quantum state)
    for i, val in enumerate(features):
        qc.ry(val, i)

    # 🔹 Entanglement (feature relationships)
    for i in range(n_qubits - 1):
        qc.cx(i, i+1)

    # Simulate directly from the statevector to avoid optional Aer dependency.
    state = Statevector.from_instruction(qc)
    raw_probabilities = state.probabilities_dict()

    probabilities = {
        state_label: float(prob)
        for state_label, prob in raw_probabilities.items()
        if prob > 1e-12
    }

    counts = {
        state_label: int(round(prob * shots))
        for state_label, prob in probabilities.items()
    }

    # 🔬 Quantum Analysis Metrics
    total_counts = sum(counts.values())
    if total_counts == 0:
        return {
            "counts": {},
            "probabilities": {},
            "dominant_state": "",
            "entropy": 0.0
        }

    # 🧠 Dominant state (most likely quantum pattern)
    dominant_state = max(probabilities, key=probabilities.get)

    # 🔍 Entropy (uncertainty in system)
    entropy = -sum(p * np.log2(p) for p in probabilities.values())

    return {
        "counts": counts,
        "probabilities": probabilities,
        "dominant_state": dominant_state,
        "entropy": entropy
    }