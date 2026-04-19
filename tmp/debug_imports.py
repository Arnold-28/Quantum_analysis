print("Importing fastapi")
from fastapi import FastAPI
print("Importing joblib")
import joblib
print("Importing Path")
from pathlib import Path
print("Importing numpy")
import numpy as np
print("Importing math/json")
import math
import json

print("Setting up paths")
model_path = Path("backend/quantum_model.pkl")
if model_path.exists():
    print(f"Loading model from {model_path}")
    try:
        loaded = joblib.load(model_path)
        print("Model loaded successfully")
    except Exception as e:
        print(f"Error loading model: {e}")
else:
    print("Model path does not exist")

print("Finished debug script")
