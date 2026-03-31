import matplotlib.pyplot as plt
import os

def plot_entropy(entropy_values, filename="entropy_plot.png"):
    plt.figure(figsize=(8, 4))
    plt.plot(entropy_values, marker='o')
    plt.title("Quantum Entropy Analysis")
    plt.xlabel("Sample Index")
    plt.ylabel("Entropy")
    plt.grid()

    filepath = os.path.join("static", filename)
    plt.savefig(filepath)
    plt.close()

    return filepath