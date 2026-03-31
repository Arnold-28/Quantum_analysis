from fastapi import APIRouter
import wfdb

from services.preprocessing import bandpass_filter, normalize
from services.feature_extraction import extract_features
from services.feature_selection import cognitive_feature_selection

router = APIRouter()

@router.get("/process")
def process_ecg():
    record = wfdb.rdrecord('100', pn_dir='mitdb')
    signal = record.p_signal[:, 0]

    signal = bandpass_filter(signal)
    signal = normalize(signal)

    features = extract_features(signal)
    selected = cognitive_feature_selection(features)

    return {
        "features": selected
    }