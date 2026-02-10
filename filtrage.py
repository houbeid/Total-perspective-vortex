from mne.datasets import eegbci
import mne
import matplotlib
import numpy as np


def extract_windows(file_path, label):
    raw = mne.io.read_raw_edf(file_path, preload=True)
    raw.pick_channels(['C3..', 'C4..', 'Cz..'])
    raw.filter(8., 30.)

    data = raw.get_data()          # (n_channels, n_samples)
    sfreq = raw.info['sfreq']
    window_size = int(sfreq * 1.0) # 1 seconde

    X = []
    y = []

    for start in range(0, data.shape[1] - window_size, window_size):
        window = data[:, start:start + window_size]
        X.append(window.T)   # (n_samples, n_channels)
        y.append(label)      # même label pour toutes les fenêtres

    return np.array(X), np.array(y)


def load_subject_data(subject_id, runs_main, runs_pied):
    X_all, y_all = [], []

    # MAIN
    for run in runs_main:
        file_path = mne.datasets.eegbci.load_data(subject_id, [run], path='C:/Users/pc/mne_data', force_update=False)[0]
        X, y = extract_windows(file_path, label=0)
        X_all.append(X)
        y_all.append(y)

    # PIED
    for run in runs_pied:
        file_path = mne.datasets.eegbci.load_data(subject_id, [run], path='C:/Users/pc/mne_data', force_update=False)[0]
        X, y = extract_windows(file_path, label=1)
        X_all.append(X)
        y_all.append(y)

    X = np.vstack(X_all)
    y = np.hstack(y_all)
    return X, y

