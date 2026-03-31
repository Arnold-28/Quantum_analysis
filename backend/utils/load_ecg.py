import wfdb

def load_sample_ecg():
    # Load sample record from MIT-BIH
    record = wfdb.rdrecord('100', pn_dir='mitdb')
    signal = record.p_signal[:, 0]  # use first channel
    return signal[:1000]  # take first 1000 samples