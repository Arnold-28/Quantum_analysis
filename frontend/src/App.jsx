import React, { useState, useRef, useCallback } from "react";
import { Line } from "react-chartjs-2";
import "chart.js/auto";

const API_URL = "http://127.0.0.1:8000";

function App() {
  const [result, setResult] = useState(null);
  const [ecgData, setEcgData] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [fileName, setFileName] = useState(null);
  const [activeFile, setActiveFile] = useState(null);

  const fileInputRef = useRef(null);

  // ── ANALYSIS LOGIC ──────────────────────────────────────────────────
  const analyzeImage = useCallback(async (file) => {
    if (!file) return;

    setResult(null);
    setEcgData([]);
    setError(null);
    setFileName(file.name);
    setLoading(true);

    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch(`${API_URL}/analyze`, {
        method: "POST",
        body: formData,
      });

      const data = await res.json();
      if (res.ok) {
        setResult(data);
        if (data.digitized_signal && data.digitized_signal.length > 0) {
          setEcgData(data.digitized_signal);
        }
      } else {
        setError(data.detail || "Image analysis failed. Ensure it's a clear ECG scan.");
      }
    } catch (err) {
      console.error(err);
      setError("Cannot connect to backend. Ensure server is on port 8000.");
    } finally {
      setLoading(false);
    }
  }, []);

  const handleAction = () => {
    if (activeFile) {
      analyzeImage(activeFile);
    } else {
      fileInputRef.current?.click();
    }
  };

  // ── CHART CONFIG ─────────────────────────────────────────────────────
  const chartData = {
    labels: ecgData.map((_, i) => i),
    datasets: [
      {
        label: "Digitized Signal",
        data: ecgData,
        borderColor: "#06b6d4",
        backgroundColor: "rgba(6, 182, 212, 0.05)",
        borderWidth: 1.5,
        pointRadius: 0,
        tension: 0.3,
        fill: true,
      },
    ],
  };

  const chartOptions = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: { legend: { display: false } },
    scales: {
      x: { display: false },
      y: { grid: { color: "rgba(255, 255, 255, 0.05)" }, ticks: { color: "#475569" } },
    },
  };

  return (
    <>
      <div className="bg-blobs">
        <div className="blob blob-1" />
        <div className="blob blob-2" />
        <div className="blob blob-3" />
      </div>

      <div className="app-container">
        {/* ── HEADER ──────────────────────────────────────────── */}
        <header className="header-minimal">
          <h1>Quantum ECG Digitizer</h1>
          <p>AI-powered image-to-signal arrhythmia classification</p>
        </header>

        {/* ── INTERACTION BAR ─────────────────────────────────── */}
        <div className="interaction-bar">
          <div className="input-area">
            <input 
              readOnly
              placeholder={fileName ? `Ready: ${fileName}` : "Upload ECG Scan (JPG/PNG)..."}
              onClick={() => fileInputRef.current?.click()}
            />
            <input 
              type="file" 
              ref={fileInputRef} 
              style={{ display: "none" }}
              accept="image/*"
              onChange={(e) => {
                const file = e.target.files[0];
                if (file) {
                  setFileName(file.name);
                  setActiveFile(file);
                }
              }}
            />
          </div>

          <div className="controls-row">
            <div className="left-controls">
              <button 
                className="pill-button active"
                onClick={() => fileInputRef.current?.click()}
              >
                <ImageIcon /> Select Scan
              </button>
              {fileName && (
                <div style={{fontSize: '0.8rem', color: '#94a3b8', marginLeft: '0.5rem'}}>
                  Press → to digitize
                </div>
              )}
            </div>

            <div className="right-controls">
              <button className="icon-btn">
                <MicIcon />
              </button>
              <button className="send-btn" onClick={handleAction}>
                <ArrowRightIcon />
              </button>
            </div>
          </div>
        </div>

        {/* ── ERROR ──────────────────────────────────────────── */}
        {error && (
          <div className="result-card" style={{borderColor: '#ef4444', color: '#ef4444'}}>
            ⚠️ {error}
          </div>
        )}

        {/* ── LOADING ────────────────────────────────────────── */}
        {loading && (
          <div className="loading-overlay">
            <div className="spinner" />
            <p style={{color: '#94a3b8'}}>Numerical Feature Encoding & Quantum State Calculation...</p>
          </div>
        )}

        {/* ── RESULTS ────────────────────────────────────────── */}
        {result && !loading && (
          <div className="results-container">
            {/* Diagnosis Card */}
            <div className="result-card">
              <div className="card-title">
                <BrainIcon /> Quantum ML Diagnosis
              </div>
              <div className={`status-badge ${result.final_status?.toLowerCase() === 'abnormal' ? 'abnormal' : 'normal'}`}>
                {result.final_status || "Normal"}
              </div>
              <div className="metrics-row">
                <div className="metric">
                  <div className="metric-label">Confidence</div>
                  <div className="metric-value">{(result.confidence * 100).toFixed(1)}%</div>
                </div>
                <div className="metric">
                  <div className="metric-label">Quantum State</div>
                  <div className="metric-value">|{result.quantum_analysis?.dominant_state || "—"}⟩</div>
                </div>
                <div className="metric">
                  <div className="metric-label">Entropy</div>
                  <div className="metric-value">
                    {typeof result.quantum_analysis?.entropy === 'number' ? result.quantum_analysis.entropy.toFixed(3) : "0.00"}
                  </div>
                </div>
              </div>
            </div>

            {/* Signal Display */}
            {ecgData.length > 0 && (
              <div className="result-card">
                <div className="card-title">
                  <PulseIcon /> Digitized Waveform
                </div>
                <div className="chart-box">
                  <Line data={chartData} options={chartOptions} />
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </>
  );
}

// ── SVG ICONS ────────────────────────────────────────────────────────
const ImageIcon = () => (
  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><rect x="3" y="3" width="18" height="18" rx="2" ry="2"></rect><circle cx="8.5" cy="8.5" r="1.5"></circle><polyline points="21 15 16 10 5 21"></polyline></svg>
);
const MicIcon = () => (
  <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z"></path><path d="M19 10v2a7 7 0 0 1-14 0v-2"></path><line x1="12" y1="19" x2="12" y2="23"></line><line x1="8" y1="23" x2="16" y2="23"></line></svg>
);
const ArrowRightIcon = () => (
  <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round"><line x1="5" y1="12" x2="19" y2="12"></line><polyline points="12 5 19 12 12 19"></polyline></svg>
);
const BrainIcon = () => (
  <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M9.5 2A5.5 5.5 0 0 0 4 7.5c0 1.63.71 3.1 1.83 4.12.6.51.67 1.38.67 2.38v2a2 2 0 0 0 2 2h4.5a4.5 4.5 0 0 0 4.5-4.5v-10A4.5 4.5 0 0 0 13 4"></path><path d="M8 11.5L9 13"></path><path d="M15 11.5L14 13"></path></svg>
);
const PulseIcon = () => (
  <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M22 12h-4l-3 9L9 3l-3 9H2"></path></svg>
);

export default App;