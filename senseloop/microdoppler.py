"""RU-level sensing: micro-Doppler from symbol-rate time samples.

SRS arrives once per millisecond, so the slow-time rate (1 kHz) aliases rotor
blade flashes; the RU sees every OFDM symbol (28 kHz at 30 kHz SCS). This module
forms a spectrogram at one target cell and measures two features a classifier
can use without training data:

* Doppler spread: the width of the spectrum around the body line;
* blade-flash periodicity: the period of the spectral-spread envelope, whose
  fundamental is (number of blades) x (rotor rate) for a two-blade rotor.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import stft


def spectrogram(x, fs, nperseg=256, noverlap=224):
    f, t, Z = stft(x, fs=fs, nperseg=nperseg, noverlap=noverlap, return_onesided=False)
    S = np.fft.fftshift(np.abs(Z) ** 2, axes=0)
    return np.fft.fftshift(f), t, S


def features(x, fs, wavelength):
    f, t, S = spectrogram(x, fs)
    psd = S.mean(1)
    psd = psd / psd.sum()
    body = f[np.argmax(psd)]
    # spread measured only over bins clearly above the noise floor
    above = psd > 10 * np.median(psd)
    w = np.where(above, psd, 0.0)
    w = w / max(w.sum(), 1e-30)
    spread_hz = np.sqrt(((f - body) ** 2 * w).sum())
    # envelope of energy outside the body line, over time
    off = np.abs(f - body) > 3 * (fs / 256)
    env = S[off].sum(0)
    env = env - env.mean()
    frame_rate = 1.0 / (t[1] - t[0])
    E = np.abs(np.fft.rfft(env * np.hanning(env.size)))
    fe = np.fft.rfftfreq(env.size, 1 / frame_rate)
    E[fe < 5] = 0
    flash_hz = float(fe[np.argmax(E)]) if E.any() else 0.0
    flash_strength = float(E.max() / (E.mean() + 1e-12)) if E.any() else 0.0
    return {"body_doppler_hz": float(body),
            "body_speed_mps": float(-body * wavelength),
            "spread_hz": float(spread_hz),
            "flash_hz": flash_hz,
            "flash_strength": flash_strength}


def classify(feat, spread_rotor_hz=150.0, flash_min_strength=6.0):
    """Rule: rotors give a wide Doppler spread and a strong periodic flash.

    Only "rotor" vs "no rotor" is decided. The scene model has no limb motion,
    so person-vs-vehicle is not claimed from micro-Doppler here.
    """
    if feat["spread_hz"] > spread_rotor_hz and feat["flash_strength"] > flash_min_strength:
        return "rotor"
    return "no rotor"
