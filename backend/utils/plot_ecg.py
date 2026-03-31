import matplotlib.pyplot as plt
import os

def plot_ecg(signal, filename="ecg_plot.png"):
    plt.figure(figsize=(10, 4))
    plt.plot(signal)
    plt.title("ECG Signal")
    plt.xlabel("Time")
    plt.ylabel("Amplitude")
    plt.grid()

    filepath = os.path.join("static", filename)
    plt.savefig(filepath)
    plt.close()

    return filepath