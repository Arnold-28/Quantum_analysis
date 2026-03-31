from fastapi import APIRouter
from services.quantum_encoding import encode
from services.quantum_analysis import analyze

router = APIRouter()

@router.post("/quantum")
def quantum_process(features: list):
    qc = encode(features)
    probs = analyze(qc)

    return {
        "probabilities": probs
    }