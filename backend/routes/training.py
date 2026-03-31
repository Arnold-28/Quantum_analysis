from fastapi import APIRouter
import wfdb

from services.preprocessing import bandpass_filter, normalize
from services.feature_extraction import extract_features
from services.feature_selection import cognitive_feature_selection
from services.vqc_model import VQC

router = APIRouter()

@router.get("/train")
def train_model():
    X, y = [], []

    for i in range(100, 105):
        record = wfdb.rdrecord(str(i), pn_dir='mitdb')
        signal = record.p_signal[:, 0]

        signal = bandpass_filter(signal)
        signal = normalize(signal)

        features = extract_features(signal)
        selected = cognitive_feature_selection(features)

        X.append(selected)
        y.append(i % 2)

    model = VQC(len(X[0]))
    params = model.train(X, y)

    return {
        "status": "Training done",
        "parameters": params.tolist()
    }