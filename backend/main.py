from fastapi import FastAPI, UploadFile, File
from fastapi import HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse
from pathlib import Path
import math
import json
import joblib


def _sanitize(obj):
    """Replace NaN / Inf floats with 0.0 so JSON serialization never fails."""
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return 0.0
        return obj
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    return obj



vqc_model = None
feature_scaler = None


app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
static_dir = Path(__file__).resolve().parent / "static"
static_dir.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

model_path = Path(__file__).resolve().parent / "quantum_model.pkl"
if model_path.exists():
    try:
        loaded = joblib.load(model_path)
        # hybrid_train.py saves (vqc, combined_scaler, encoder) — 3-tuple
        # quantum_train_real.py saves (vqc, scaler) — 2-tuple
        if isinstance(loaded, (list, tuple)) and len(loaded) >= 2:
            vqc_model, feature_scaler = loaded[0], loaded[1]
        else:
            vqc_model, feature_scaler = None, None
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
            from services.image_digitizer import digitize_ecg_image, is_image_file
        except Exception:
            from backend.services.preprocessing import preprocess_signal
            from backend.services.feature_extraction import (
                cognitive_features,
                detect_abnormality,
                extract_ml_features,
                classify_ecg,
            )
            from backend.services.vqc_model import run_vqc
            from backend.services.image_digitizer import digitize_ecg_image, is_image_file
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Backend dependency import failed: {exc}")

    contents = await file.read()
    filename = file.filename or ""
    data = None

    # IMAGE PATH: JPG / PNG ECG scan
    if is_image_file(filename):
        try:
            data = digitize_ecg_image(contents)
        except ImportError:
            raise HTTPException(
                status_code=500,
                detail="opencv-python is not installed. Run: pip install opencv-python and restart the server.",
            )
        except ValueError:
            # Provide a standard, user-friendly error message for all image validation failures
            raise HTTPException(status_code=400, detail="Invalid ECG Image (No clear waveform detected)")

    # CSV / TXT PATH: numeric signal file
    else:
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
                detail="Unable to decode uploaded file. Please upload a CSV/TXT ECG signal or a JPG/PNG ECG image.",
            )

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
            import re
            number_tokens = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", decoded_text)
            if number_tokens:
                try:
                    data = np.array([float(t) for t in number_tokens], dtype=float)
                except Exception:
                    data = None

        if data is None:
            raise HTTPException(
                status_code=400,
                detail="Invalid file format. Upload a CSV/TXT with numeric ECG values, or a JPG/PNG ECG image.",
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
    is_abnormal = False
    if isinstance(prediction_status, str) and "abnormal" in prediction_status.lower():
        is_abnormal = True
    elif isinstance(status, str) and "abnormal" in status.lower():
        is_abnormal = True

    final_status = "Abnormal" if is_abnormal else "Normal"

    response_data = _sanitize({
        "features": features.tolist(),
        "quantum_analysis": result,
        "ecg_status": status,
        "quantum_prediction": prediction_status,
        "final_status": final_status,
        "confidence": prediction_confidence,
        "digitized_signal": clean_signal.tolist()
    })
    return JSONResponse(content=response_data)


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