import numpy as np
import wfdb


def load_mitbih_samples(num_samples=200):
    records = ["100", "101", "102", "103", "104", "105"]

    X = []
    y = []

    for record in records:
        signal, _ = wfdb.rdsamp(record, pn_dir="mitdb")
        annotation = wfdb.rdann(record, "atr", pn_dir="mitdb")

        ecg = signal[:, 0]

        for i in range(1, len(annotation.sample)):
            start = annotation.sample[i - 1]
            end = annotation.sample[i]

            segment = ecg[start:end]
            if len(segment) < 50:
                continue

            # Resize each heartbeat segment to fixed length.
            segment = np.interp(
                np.linspace(0, len(segment), 200),
                np.arange(len(segment)),
                segment,
            )

            # Label: Normal beat (N) vs non-N beat.
            label = 0 if annotation.symbol[i] == "N" else 1

            X.append(segment)
            y.append(label)

            if len(X) >= num_samples:
                return np.array(X), np.array(y)

    return np.array(X), np.array(y)
