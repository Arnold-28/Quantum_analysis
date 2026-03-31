import React, { useState } from "react";
import { Line } from "react-chartjs-2";
import "chart.js/auto";

function App() {
  const [result, setResult] = useState(null);
  const [ecgData, setEcgData] = useState([]);

  const uploadECG = async (file) => {
    if (!file) {
      return;
    }

    const text = await file.text();
    const values = text
      .split(/\r?\n|,|\s+/)
      .map(Number)
      .filter((v) => Number.isFinite(v));
    setEcgData(values);

    const formData = new FormData();
    formData.append("file", file);

    const res = await fetch("http://127.0.0.1:8000/analyze", {
      method: "POST",
      body: formData,
    });

    const data = await res.json();
    setResult(data);
  };

  const chartData = {
    labels: ecgData.map((_, i) => i),
    datasets: [
      {
        label: "ECG Signal",
        data: ecgData,
        borderColor: "#22c55e",
        borderWidth: 2,
      },
    ],
  };

  const statusText = result?.final_status || result?.quantum_prediction || result?.ecg_status || "Unknown";
  const isAbnormal = statusText.toLowerCase().includes("abnormal");
  const statusColor = isAbnormal ? "#ef4444" : "#22c55e";
  const confidencePct =
    typeof result?.confidence === "number" ? (result.confidence * 100).toFixed(2) : null;

  return (
    <div style={{
      fontFamily: "Arial",
      background: "#0f172a",
      color: "white",
      minHeight: "100vh",
      padding: "30px"
    }}>
      <h1 style={{ textAlign: "center" }}>
        ⚛️ Quantum ECG Analyzer
      </h1>

      {/* Upload */}
      <div style={{ textAlign: "center", marginBottom: "20px" }}>
        <input type="file" onChange={(e) => uploadECG(e.target.files[0])} />
      </div>

      {/* ECG Graph */}
      {ecgData.length > 0 && (
        <div style={card}>
          <h3>📈 ECG Waveform</h3>
          <Line data={chartData} />
        </div>
      )}

      {/* Result */}
      {result && (
        <div style={card}>
          <h2>
            Status: <span style={{ color: statusColor }}>{statusText}</span>
          </h2>
          {confidencePct !== null && <p><b>Confidence:</b> {confidencePct}%</p>}

          <p><b>Dominant Quantum State:</b> {result.quantum_analysis.dominant_state}</p>
          <p><b>Entropy:</b> {result.quantum_analysis.entropy.toFixed(3)}</p>
        </div>
      )}
    </div>
  );
}

const card = {
  background: "#1e293b",
  padding: "20px",
  borderRadius: "12px",
  marginBottom: "20px"
};

export default App;