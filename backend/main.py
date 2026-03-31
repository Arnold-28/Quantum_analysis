from fastapi import FastAPI, UploadFile, File
from fastapi import HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pathlib import Path
import joblib


vqc_model = None
feature_scaler = None


app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
static_dir = Path(__file__).resolve().parent / "static"
static_dir.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

model_path = Path(__file__).resolve().parent / "quantum_model.pkl"
if model_path.exists():
    try:
        vqc_model, feature_scaler = joblib.load(model_path)
    except Exception:
        vqc_model, feature_scaler = None, None


@app.get("/")
def home():
    return {"message": "Quantum ECG Analyzer Running"}


@app.post("/analyze")
async def analyze_ecg(file: UploadFile = File(...)):
    try:
        import io
        import numpy as np

        try:
            from services.preprocessing import preprocess_signal
            from services.feature_extraction import (
                cognitive_features,
                detect_abnormality,
                extract_ml_features,
                classify_ecg,
            )
            from services.vqc_model import run_vqc
        except Exception:
            from backend.services.preprocessing import preprocess_signal
            from backend.services.feature_extraction import (
                cognitive_features,
                detect_abnormality,
                extract_ml_features,
                classify_ecg,
            )
            from backend.services.vqc_model import run_vqc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Backend dependency import failed: {exc}")

    contents = await file.read()
    decoded_text = None
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            decoded_text = contents.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if decoded_text is None:
        raise HTTPException(
            status_code=400,
            detail="Unable to decode uploaded file. Please upload a text CSV/TXT ECG signal.",
        )

    data = None
    for delimiter in (",", None):
        try:
            parsed = np.genfromtxt(io.StringIO(decoded_text), delimiter=delimiter, dtype=float)
            if np.size(parsed) == 0:
                continue
            if np.isnan(parsed).all():
                continue
            arr = np.asarray(parsed, dtype=float).ravel()
            arr = arr[~np.isnan(arr)]
            if arr.size == 0:
                continue
            data = arr
            break
        except Exception:
            continue

    if data is None:
        # Fallback parser: extract numeric tokens from noisy text files.
        import re

        number_tokens = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", decoded_text)
        if number_tokens:
            try:
                data = np.array([float(token) for token in number_tokens], dtype=float)
            except Exception:
                data = None

    if data is None:
        raise HTTPException(
            status_code=400,
            detail="Invalid ECG file format. Expected numeric values in CSV/TXT format.",
        )

    if data.size < 10:
        raise HTTPException(
            status_code=400,
            detail="Not enough ECG samples found in uploaded file.",
        )

    clean_signal = preprocess_signal(data)
    features = cognitive_features(clean_signal)
    status = detect_abnormality(clean_signal)
    result = run_vqc(features)

    prediction_status = None
    prediction_confidence = None
    if vqc_model is not None and feature_scaler is not None:
        try:
            ml_features = extract_ml_features(clean_signal)
            scaled_features = feature_scaler.transform([ml_features])
            try:
                probs = np.asarray(vqc_model.predict_proba(scaled_features), dtype=float)
            except Exception:
                preds = np.asarray(vqc_model.predict(scaled_features))
                if preds.ndim == 1:
                    probs = np.zeros((len(preds), 2), dtype=float)
                    for idx, lbl in enumerate(preds.astype(int)):
                        probs[idx, lbl] = 1.0
                else:
                    probs = preds

            prediction = int(np.argmax(probs[0]))
            prediction_confidence = float(np.max(probs[0]))
            prediction_status = classify_ecg(ml_features, prediction, prediction_confidence)
        except Exception as exc:
            prediction_status = f"Prediction unavailable: {exc}"

    # Always return a strict binary status for frontend display.
    if isinstance(prediction_status, str) and (
        "normal" in prediction_status.lower() or "abnormal" in prediction_status.lower()
    ):
        final_status = "Abnormal ECG ⚠️" if "abnormal" in prediction_status.lower() else "Normal ECG ✅"
    else:
        if isinstance(status, str) and "abnormal" in status.lower():
            final_status = "Abnormal ECG ⚠️"
        elif isinstance(status, str) and "normal" in status.lower():
            final_status = "Normal ECG ✅"
        else:
            final_status = "Need More Data"

    return {
        "features": features.tolist(),
        "quantum_analysis": result,
        "ecg_status": status,
        "quantum_prediction": prediction_status,
        "final_status": final_status,
        "confidence": prediction_confidence,
    }


@app.get("/analyze-sample")
def analyze_sample():
    try:
        try:
            from utils.load_ecg import load_sample_ecg
            from services.preprocessing import preprocess_signal
            from services.feature_selection import cognitive_features
            from services.vqc_model import run_vqc
        except Exception:
            from backend.utils.load_ecg import load_sample_ecg
            from backend.services.preprocessing import preprocess_signal
            from backend.services.feature_selection import cognitive_features
            from backend.services.vqc_model import run_vqc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Backend dependency import failed: {exc}")

    data = load_sample_ecg()
    clean_signal = preprocess_signal(data)
    features = cognitive_features(clean_signal)
    result = run_vqc(features)

    return {
        "features": features.tolist(),
        "quantum_analysis": result,
    }