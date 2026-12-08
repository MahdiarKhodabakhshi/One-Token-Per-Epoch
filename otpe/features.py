"""Within-epoch log-power spectra: one global Welch spectrum plus J local frame spectra."""
from __future__ import annotations

import numpy as np

N_BINS = 64
FMIN = 0.5
FMAX = 49.0
EPS = 1e-12


def log_spaced_edges(n_bins: int = N_BINS, fmin: float = FMIN, fmax: float = FMAX) -> np.ndarray:
    return np.geomspace(fmin, fmax, n_bins + 1)


def bin_selections(freqs: np.ndarray, edges: np.ndarray) -> list[np.ndarray]:
    """Fourier lines inside each bin; a bin with no line uses the line nearest its centre."""
    selections = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = np.flatnonzero((freqs >= lo) & (freqs < hi))
        if not len(sel):
            sel = np.array([np.argmin(np.abs(freqs - .5 * (lo + hi)))])
        selections.append(sel)
    return selections


def epoch_spectral_frames(
    eeg: np.ndarray,
    sfreq: float,
    epoch_sec: float = 30.0,
    frame_sec: float = 4.0,
    n_bins: int = N_BINS,
    batch_epochs: int = 64,
    eps: float = EPS,
) -> np.ndarray:
    """Log power spectra of consecutive, non-overlapping epochs.

    Args:
        eeg: channels x samples, in µV.
        sfreq: sampling rate in Hz.
        frame_sec: Hann frame length; frames hop by half a frame and stay inside the epoch.
    Returns:
        (epochs, channels, 1 + J, n_bins) float32 natural-log power. Slot 0 is the
        frame-averaged (Welch) spectrum, slots 1..J the individual frames.
    """
    from scipy import signal

    eeg = np.asarray(eeg)
    if eeg.ndim != 2 or sfreq <= 0 or n_bins <= 0 or batch_epochs <= 0:
        raise ValueError("Expected channels x samples and positive sizes/rate")
    window = int(round(epoch_sec * sfreq))
    nperseg = min(int(round(frame_sec * sfreq)), window)
    if min(window, nperseg) < 2:
        raise ValueError("Epoch and frame must contain at least two samples")
    hop = nperseg - nperseg // 2
    n_frames = 1 + (window - nperseg) // hop
    starts = np.arange(0, max(0, eeg.shape[1] - window + 1), window)
    out = np.empty((len(starts), eeg.shape[0], 1 + n_frames, n_bins), dtype=np.float32)
    freqs = np.fft.rfftfreq(nperseg, 1 / sfreq)
    selections = bin_selections(freqs, log_spaced_edges(n_bins, FMIN, min(FMAX, .98 * sfreq / 2)))
    for start in range(0, len(starts), batch_epochs):
        idx = starts[start:start + batch_epochs, None] + np.arange(window)[None, :]
        chunks = np.asarray(eeg[:, idx].transpose(1, 0, 2), dtype=np.float64)
        _, _, psd = signal.spectrogram(
            chunks, fs=sfreq, window="hann", nperseg=nperseg, noverlap=nperseg // 2,
            detrend="constant", scaling="density", mode="psd", axis=-1,
        )  # epochs, channels, frequencies, frames
        global_psd = psd.mean(-1)
        for b, sel in enumerate(selections):
            out[start:start + len(chunks), :, 0, b] = np.log(np.maximum(global_psd[:, :, sel].mean(-1), eps))
            out[start:start + len(chunks), :, 1:, b] = np.log(np.maximum(psd[:, :, sel, :].mean(-2), eps))
    return out
