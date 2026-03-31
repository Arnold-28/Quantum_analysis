import numpy as np
import wfdb


def generate_ecg_dataset(target_samples=10000):
    records = [
        "100", "101", "102", "103", "104", "105", "106", "107", "108", "109",
        "111", "112", "113", "114", "115", "116", "117", "118", "119", "121",
        "122", "123", "124", "200", "201", "202", "203", "205", "207", "208",
        "209", "210", "212", "213", "214", "215", "217", "219", "220", "221",
        "222", "223", "228", "230", "231", "232", "233", "234",
    ]

    X = []
    y = []

    print("Loading ECG dataset...")

    for record in records:
        signal, _ = wfdb.rdsamp(record, pn_dir="mitdb")
        ann = wfdb.rdann(record, "atr", pn_dir="mitdb")

        ecg = signal[:, 0]

        for i in range(1, len(ann.sample)):
            start = ann.sample[i - 1]
            end = ann.sample[i]

            segment = ecg[start:end]
            if len(segment) < 50:
                continue

            # Resize to fixed length (200)
            segment = np.interp(
                np.linspace(0, len(segment), 200),
                np.arange(len(segment)),
                segment,
            )

            # Label mapping
            label = 0 if ann.symbol[i] == "N" else 1

            X.append(segment)
            y.append(label)

            if len(X) >= target_samples:
                print(f"Collected {len(X)} samples")
                return np.array(X), np.array(y)

    return np.array(X), np.array(y)


if __name__ == "__main__":
    X, y = generate_ecg_dataset(10000)

    print("Total samples:", len(X))
    print("Normal:", int(np.sum(y == 0)))
    print("Abnormal:", int(np.sum(y == 1)))

    np.save("X_10000.npy", X)
    np.save("y_10000.npy", y)

    print("Dataset saved successfully!")
