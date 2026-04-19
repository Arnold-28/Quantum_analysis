# Quantum-Enhanced Intelligent ECG Signal Analysis

## 📌 Project Overview
The **Quantum-Enhanced Intelligent ECG Signal Analysis** system is a state-of-the-art medical diagnostic tool that bridges the gap between traditional graphical ECG scans and cutting-edge **Quantum Machine Learning (QML)**. By converting scanned ECG paper reports into high-fidelity numerical data, the system performs intelligent feature selection and processes heart signals through a **Variational Quantum Circuit (VQC)** to detect abnormalities with high precision.

---

## 🎯 Objectives
1.  **Digitization**: Collect ECG graphical data and convert it into numerical features suitable for quantum implementation and heart analysis.
2.  **Quantum Encoding**: Apply cognitive-based feature selection and encode the data into quantum form for intelligent ECG signal interpretation.
3.  **QML Analysis**: Analyse ECG patterns using quantum machine learning models and evaluate their performance for real-world healthcare use.

---

## 🚀 Key Features

### 1. Robust ECG Image Digitization
Converts standard JPEG/PNG ECG scans into 1-D numerical signals.
*   **Grid Suppression**: Advanced morphological operations to remove pink/blue grids while preserving the black waveform.
*   **Multi-Lead Support**: Intelligent detection of stacked waveforms (e.g., 12-lead reports).
*   **Strict Validation**: Robust filtering system to reject non-ECG images (photos, objects, etc.) using pixel density and trace-thickness analysis.

### 2. Cognitive Feature Selection
Extracts physiologically meaningful "cognitive" features instead of using raw windows:
*   **RR-Interval Analysis**: Measures heart rate variability and rhythm consistency.
*   **QRS Morphology**: Approximates the width and strength of the QRS complex.
*   **Statistical Variance**: Captures global signal characteristics for abnormality detection.

### 3. Quantum-Classical Hybrid Pipeline
*   **Angle Encoding**: Maps numerical features into the Hilbert space of a Quantum Computer using $RY$ gates.
*   **Entanglement Layer**: Uses $CX$ gates to capture non-linear relationships between physiological features.
*   **VQC Simulator**: Runs on a local quantum simulator (Qiskit based) to generate diagnostic probabilities and quantum entropy metrics.

---

## 🛠 Tech Stack
*   **Frontend**: React (Modern UI), Chart.js (Signal Visualization), Vanilla CSS (Premium Glassmorphism Design).
*   **Backend**: Python (FastAPI), OpenCV (Image Processing), NumPy & SciPy (Signal Analysis).
*   **Quantum Backend**: Qiskit (Quantum Circuits), Statevector Simulation.

---

## 📥 Installation

1.  **Clone the Repository**:
    ```bash
    git clone https://github.com/your-repo/quantum-ecg-analyzer.git
    cd quantum-ecg-analyzer
    ```

2.  **Backend Setup**:
    ```bash
    cd backend
    python -m venv venv
    .\venv\Scripts\activate
    pip install -r requirements.txt
    ```

3.  **Frontend Setup**:
    ```bash
    cd ../frontend
    npm install
    ```

---

## 🏃 Execution

1.  **Start Backend**:
    ```bash
    cd backend
    uvicorn main:app --reload --port 8000
    ```

2.  **Start Frontend**:
    ```bash
    cd frontend
    npm run dev
    ```

3.  **Access App**: Open `http://localhost:5173` in your browser.

---

## ✅ Outcomes
*   **Data Conversion**: ECG signals converted into meaningful numerical data for quantum processing and heart analysis.
*   **Quantum Representation**: Cognitive-based quantum encoding framework developed for efficient ECG data representation.
*   **Healthcare Evaluation**: ECG analysis model evaluated for accuracy and real-world healthcare use on current quantum simulators.

---

## 🏗 System Architecture
1.  **Image Upload** -> 2. **Pre-processing (Grayscale/Denoise)** -> 3. **Trace Extraction** -> 4. **Validation (Thresholding)** -> 5. **Feature Encoding** -> 6. **Quantum Circuit Simulation** -> 7. **Diagnostic Result Output**.

---

## 📜 License
This project is developed for medical research and educational purposes.
