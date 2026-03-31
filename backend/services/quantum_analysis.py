from qiskit.quantum_info import Statevector

def analyze(qc):
    state = Statevector.from_instruction(qc)
    return state.probabilities().tolist()