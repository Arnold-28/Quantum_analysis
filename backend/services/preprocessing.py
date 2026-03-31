import numpy as np
from scipy.signal import butter, filtfilt

def bandpass_filter(signal, lowcut=0.5, highcut=40.0, fs=250):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq

    b, a = butter(2, [low, high], btype='band')
    return filtfilt(b, a, signal)

def normalize(signal):
    return (signal - np.mean(signal)) / np.std(signal)

def preprocess_signal(signal):
    filtered = bandpass_filter(signal)
    normalized = normalize(filtered)
    return normalized