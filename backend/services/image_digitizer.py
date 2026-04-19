"""
ECG Image Digitizer
-------------------
Converts an uploaded ECG image (JPG/PNG) into a numerical signal array
that can be fed into the existing feature extraction and quantum pipeline.

Pipeline:
    ECG image bytes
        -> OpenCV grayscale
        -> Noise removal + grid suppression
        -> Waveform trace detection (column-scan)
        -> Y-pixel positions -> normalized signal array
        -> Return as numpy array (same format as CSV upload)
"""

import cv2
import numpy as np


def digitize_ecg_image(image_bytes: bytes) -> np.ndarray:
    """
    Convert raw image bytes of an ECG scan into a 1-D numerical signal.

    Parameters
    ----------
    image_bytes : bytes
        Raw bytes of a JPG or PNG ECG image.

    Returns
    -------
    np.ndarray
        1-D float array representing the extracted ECG waveform signal.

    Raises
    ------
    ValueError
        If the image cannot be decoded or no waveform trace is found.
    """
    # ── 1. Decode image from bytes ─────────────────────────────────────────
    nparr = np.frombuffer(image_bytes, np.uint8)
    img   = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None:
        raise ValueError("Cannot decode image. Make sure it is a valid JPG or PNG file.")

    # ── 2. Convert to grayscale ────────────────────────────────────────────
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # ── 3. Crop margins (remove borders/labels that confuse detection) ─────
    h, w   = gray.shape
    margin = int(min(h, w) * 0.05)     # 5% margin crop
    gray   = gray[margin:h - margin, margin:w - margin]
    h, w   = gray.shape

    # ── 4. Suppress grid lines using morphological opening ────────────────
    #    ECG paper has thin horizontal/vertical grid lines.
    #    Opening with a small kernel removes them while preserving the trace.
    kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1))
    kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15))
    grid_h   = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel_h)
    grid_v   = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel_v)
    grid     = cv2.add(grid_h, grid_v)
    
    # Validation: Real ECG paper has a grid. If no grid is detected, it's likely a regular photo.
    grid_density = np.sum(grid > 50) / (h * w)
    # Note: We don't reject purely on grid yet as some digital ECGs might have clean backgrounds,
    # but we store this for later logic if needed.
    
    cleaned  = cv2.subtract(gray, grid)

    # ── 5. Gaussian blur to reduce noise ──────────────────────────────────
    blurred = cv2.GaussianBlur(cleaned, (5, 5), 0)

    # ── 6. Binary threshold — dark trace on light background ─────────────
    #    THRESH_BINARY_INV: dark pixels (trace) → 255, light background → 0
    _, binary = cv2.threshold(
        blurred, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # ── 7. Morphological closing to connect broken trace segments ─────────
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close)

    # ── 8. Column-scan: find the waveform Y-position for each X column ────
    #    For each column, pick the vertical centroid of white pixels (trace).
    signal = []
    for col in range(w):
        column_pixels = binary[:, col]
        white_rows    = np.where(column_pixels > 0)[0]

        if len(white_rows) == 0:
            # No trace found in this column — interpolate later
            signal.append(np.nan)
        else:
            # Use the centroid (mean row) of detected trace pixels
            signal.append(float(np.mean(white_rows)))

    signal = np.array(signal, dtype=float)

    # ── 9. Grid & Density Verification ───────────────────────────────────
    # Presence of a grid is a strong indicator of a real medical scan.
    is_grid_present = grid_density > 0.05
    pixel_density = np.sum(binary > 0) / (h * w)
    
    # We are very lenient if a grid or thin lines are present.
    # We only reject if the image is extremely dense (solid objects).
    max_d = 0.6 if is_grid_present else 0.35
    if pixel_density > max_d:
        raise ValueError("Invalid ECG Image (No clear waveform detected)")

    # ── 10. Multi-Lead Thickness Check ────────────────────────────────────
    # In multi-row ECGs, a column has several segments. 
    # We must check the thickness of EACH segment, not the total spread.
    all_segment_sizes = []
    multi_cluster_cols = 0
    
    for col in range(w):
        white_rows = np.where(binary[:, col] > 0)[0]
        if len(white_rows) > 0:
            diffs = np.diff(white_rows)
            # Split into clusters where gap > 5px
            breaks = np.where(diffs > 5)[0]
            start = 0
            count = 0
            for b in breaks:
                cluster = white_rows[start : b + 1]
                all_segment_sizes.append(np.max(cluster) - np.min(cluster))
                start = b + 1
                count += 1
            # Last cluster
            cluster = white_rows[start:]
            all_segment_sizes.append(np.max(cluster) - np.min(cluster))
            if count > 0:
                multi_cluster_cols += 1

    # Average thickness of an individual waveform lead
    avg_seg_thickness = np.mean(all_segment_sizes) if all_segment_sizes else 0
    
    # A true ECG trace (even if multi-row) consists of THIN lines (usually < 15px)
    # A person or solid object in a photo will have segments hundreds of pixels thick.
    if avg_seg_thickness > (h * 0.08): # Strict lead-thickness check (8% of height)
        raise ValueError("Invalid ECG Image (No clear waveform detected)")

    # ── 11. Validity Thresholds ──────────────────────────────────────────
    valid_cols_count = len([s for s in signal if not np.isnan(s)])
    coverage = valid_cols_count / w
    
    # Require at least some coverage, but be lenient for scanned reports
    if coverage < 0.3:
        raise ValueError("Invalid ECG Image (No clear waveform detected)")

    # Chaos check (relative to lead thickness)
    y_diffs = np.abs(np.diff([s for s in signal if not np.isnan(s)]))
    if len(y_diffs) > 20 and np.mean(y_diffs) > (h * 0.15):
        raise ValueError("Invalid ECG Image (No clear waveform detected)")

    # ── 12. Interpolate ──────────────────────────────────────────────────
    nan_mask  = np.isnan(signal)
    valid_idx = np.where(~nan_mask)[0]

    if len(valid_idx) < 30:
        raise ValueError("Invalid ECG Image (No clear waveform detected)")

    if nan_mask.any():
        signal[nan_mask] = np.interp(
            np.where(nan_mask)[0],
            valid_idx,
            signal[valid_idx]
        )

    # ── 10. Invert Y axis (image Y goes DOWN, ECG voltage goes UP) ────────
    signal = h - signal

    # ── 11. Resample to 500 points (standard length used in training) ─────
    target_len = 500
    x_old  = np.linspace(0, 1, len(signal))
    x_new  = np.linspace(0, 1, target_len)
    signal = np.interp(x_new, x_old, signal)

    # ── 12. Normalize to zero mean, unit std (standard signal normalization)
    mean = np.mean(signal)
    std  = np.std(signal)
    if std > 0:
        signal = (signal - mean) / std
    else:
        signal = signal - mean

    return signal


def is_image_file(filename: str) -> bool:
    """Return True if the filename has an image extension."""
    return filename.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"))
