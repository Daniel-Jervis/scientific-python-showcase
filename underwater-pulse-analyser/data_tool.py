'''
Underwater Pulse Analyser for impulsive events in WAV files.
Use by placing this and app.py in a folder, then placing WAV files in a subfolder.
Type "streamlit run app.py" in the terminal to launch the interface.

Note to future user(s):
- Only uses Southall metrics for now. Adjust FREQ_WEIGHTS and freq_weight_gain() if you want to add NMFS or others.
- Change parse_file_start() to handle other naming structures.
'''

import numpy as np
import pandas as pd
import scipy.io.wavfile as wav
import scipy.stats
import scipy.signal
from datetime import datetime
import os

# Configuration
hydrophone_sensitivity = -195 # dB re 1 V/µPa
adc_voltage = 2.5 # V (peak ADC voltage)
input_wav_file = 'AudioFiles/channelA_2026-08-18_12-00-00.wav' # example file
detection_threshold = 24 # adjust this to change number of pulses found (higher number => fewer pulses)

REFERENCE_EPOCH = datetime(2000, 1, 1)
T100_SECONDS = 1.0 # analysis window around each pulse
PEAK_OFFSET_SECONDS = 0.25 # peak is placed this far into the T100 window
MIN_GAP_SECONDS = 0.9375 # minimum separation between two detected pulses

# Southall et al. (2019) frequency weighting parameters:
# (a, b, f1_Hz, f2_Hz, C_dB)
FREQ_WEIGHTS = {
    'LF':  (1,   2, 200,   19000,  0.13),
    'HF':  (1.6, 2, 8800,  110000, 1.20),
    'VHF': (1.8, 2, 12000, 140000, 1.36),
    'SI':  (1.8, 2, 4300,  25000,  2.62),
    'PCW': (1,   2, 1900,  30000,  0.75),
    'OCW': (2,   2, 940,   25000,  0.64),
}

# 1/3 octave band center frequencies (Hz)
OCTAVE_FREQS = [
    20, 25, 32, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400,
    500, 630, 800, 1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000,
    6300, 8000, 10000, 12500, 16000, 20000, 25000
]

def read_wav(wav_path):
    """
    Read a WAV file and return (sample_rate, samples).
    """
    fs, data = wav.read(wav_path)
    if data.ndim > 1:
        data = data[:, 0] # first channel only

    if data.dtype.kind == 'f':
        return fs, data.astype(np.float64) # already normalised

    # scipy returns 24-bit PCM as int32, so full scale follows from the itemsize.
    full_scale = 2 ** (8 * data.dtype.itemsize - 1)
    if data.dtype.kind == 'u':
        # 8-bit WAV is stored unsigned about a mid-scale offset.
        return fs, (data.astype(np.float64) - full_scale) / full_scale
    return fs, data.astype(np.float64) / full_scale

def pressure_scale(sensitivity_dB, adc_voltage_V):
    """Return µPa per unit of full-scale (normalised) sample amplitude."""
    sensitivity_lin = 10 ** (sensitivity_dB / 20) # V/µPa
    return adc_voltage_V / sensitivity_lin

def freq_weight_gain(freqs, a, b, f1, f2, C):
    """Linear (power) gain of the Southall frequency weighting function."""
    f = np.where(freqs == 0, 1e-30, np.abs(freqs))
    W_dB = C + 10 * np.log10(
        (f / f1) ** (2 * a) / ((1 + (f / f1) ** 2) ** a * (1 + (f / f2) ** 2) ** b)
    )
    return 10 ** (W_dB / 10)

def detect_pulses(data, fs, block_ms=10, threshold_factor=detection_threshold, min_gap_s=MIN_GAP_SECONDS):
    """
    Detect impulsive events, returns array of absolute sample indices of each pulse peak.
    """
    block = int(fs * block_ms / 1000)
    n_complete = len(data) // block
    blocks = data[:n_complete * block].reshape(n_complete, block)
    envelope = np.max(np.abs(blocks), axis=1)
    noise_floor = np.percentile(envelope, 50)
    threshold = noise_floor * threshold_factor
    min_dist = max(1, int(round(min_gap_s * fs)) // block)
    peak_blocks, _ = scipy.signal.find_peaks(envelope, height=threshold, distance=min_dist)

    pulse_peaks = []
    for pb in peak_blocks:
        # Refine to exact sample within five blocks of the envelope peak
        s = max(0, (pb - 5) * block)
        e = min(len(data), (pb + 6) * block)
        region = np.abs(data[s:e])
        pulse_peaks.append(s + int(np.argmax(region)))

    return np.array(pulse_peaks)

def compute_t90(t100):
    """
    Find t90 boundaries as 5th and 95th percentile of cumulative energy.
    Returns (t1, t2) as sample indices within the t100 window.
    """
    energy = t100.astype(np.float64) ** 2
    cum = np.cumsum(energy)
    total = cum[-1]
    if total == 0:
        return 0, len(t100) - 1
    t1 = int(np.searchsorted(cum, 0.05 * total))
    t2 = int(np.searchsorted(cum, 0.95 * total))
    return t1, min(t2, len(t100) - 1)

def fft_sel(signal, fs, scale, G=None):
    """
    Compute SEL (dB re 1 µPa²s) from a signal using FFT.
    If G is provided (linear frequency gain array, same length as two-sided FFT),
    computes the frequency-weighted SEL.

    Currently unused, but could be used for frequency-weighted SELs instead of the octave_sels() method.
    """
    N = len(signal)
    X = np.fft.fft(signal.astype(np.float64))
    power = np.abs(X) ** 2
    if G is not None:
        power *= G
    energy = np.sum(power) * scale ** 2 / (N * fs)
    return 10 * np.log10(energy) if energy > 0 else -999.0

def octave_sels(signal, fs, scale, freqs_list, min_length=None):
    """
    Compute 1/3 octave band SELs (dB re 1 µPa²s).
    Uses zero-padded FFT of the signal for adequate frequency resolution.
    Pads to at least min_length samples, defaulting to one second at fs.
    """
    if min_length is None:
        min_length = int(round(fs * T100_SECONDS))
    N_pad = max(len(signal), min_length)
    X = np.fft.rfft(signal.astype(np.float64), n=N_pad)
    freqs = np.fft.rfftfreq(N_pad, 1 / fs)
    # One-sided power (double positive bins, skip DC)
    power = np.abs(X) ** 2
    power[0] = 0.0
    power[1:] *= 2
    if N_pad % 2 == 0:
        power[-1] /= 2 # Nyquist bin is unpaired

    sels = []
    for fc in freqs_list:
        f_lo = fc * 2 ** (-1 / 6)
        f_hi = fc * 2 ** (1 / 6)
        mask = (freqs >= f_lo) & (freqs < f_hi)
        e = np.sum(power[mask]) * scale ** 2 / (N_pad * fs)
        sels.append(round(10 * np.log10(e), 2) if e > 0 else -999.0)
    return sels

def parse_file_start(filepath):
    """Extract start datetime from filename (channelX_YYYY-MM-DD_HH-MM-SS.wav)."""
    name = os.path.basename(filepath).replace('.wav', '')
    parts = name.rsplit('_', 2)
    return datetime.strptime(parts[-2] + '_' + parts[-1], '%Y-%m-%d_%H-%M-%S')

def process_folder(folder_path, sensitivity=hydrophone_sensitivity, adc_voltage_V=adc_voltage,
                   threshold=detection_threshold, on_progress=None):
    """Process all WAV files in a folder and return a combined DataFrame."""
    def _sort_key(fname):
        try:
            return parse_file_start(os.path.join(folder_path, fname))
        except Exception:
            return datetime.min

    wav_files = sorted(
        [f for f in os.listdir(folder_path) if f.lower().endswith('.wav')],
        key=_sort_key,
    )
    if not wav_files:
        return pd.DataFrame()

    all_dfs = []
    for file_num, fname in enumerate(wav_files):
        def make_cb(fn, name):
            def cb(cur, tot):
                if on_progress:
                    on_progress(fn, len(wav_files), cur, tot, name)
            return cb

        df_file = process(
            os.path.join(folder_path, fname),
            sensitivity=sensitivity,
            adc_voltage_V=adc_voltage_V,
            threshold=threshold,
            on_progress=make_cb(file_num, fname),
            save=False,
        )
        all_dfs.append(df_file)

    combined = pd.concat(all_dfs, ignore_index=True)
    combined['Index'] = range(1, len(combined) + 1)
    if len(combined):
        for key in ['UW', 'LF', 'HF', 'VHF', 'SI', 'PCW', 'OCW']:
            linear = np.where(combined[f'{key}ss'] > -999, 10 ** (combined[f'{key}ss'] / 10), 0.0)
            combined[f'{key}cum'] = [
                round(10 * np.log10(v), 2) if v > 0 else -999.0 for v in np.cumsum(linear)
            ]
    out_path = os.path.join(folder_path, 'combined_PileResults.csv')
    combined.to_csv(out_path, index=False)
    print(f'Saved {len(combined)} pulses to {out_path}')
    return combined

def process(wav_path, sensitivity=hydrophone_sensitivity, adc_voltage_V=adc_voltage,
            threshold=detection_threshold, on_progress=None, save=True):
    fs, data = read_wav(wav_path)
    fname = os.path.basename(wav_path)
    scale = pressure_scale(sensitivity, adc_voltage_V)

    file_start = parse_file_start(wav_path)
    file_dt = (file_start - REFERENCE_EPOCH).total_seconds()

    pulse_peaks = detect_pulses(data, fs, threshold_factor=threshold)
    print(f'Detected {len(pulse_peaks)} pulses')

    t100_samples = int(round(fs * T100_SECONDS))
    peak_offset = int(round(fs * PEAK_OFFSET_SECONDS))

    rows = []
    pulse_number = 0
    cum_energy = {k: 0.0 for k in ['UW', 'LF', 'HF', 'VHF', 'SI', 'PCW', 'OCW']}

    for idx, peak in enumerate(pulse_peaks):
        start = int(peak) - peak_offset
        if start < 0 or start + t100_samples > len(data):
            continue

        t100 = data[start:start + t100_samples]

        # T90 boundaries
        t1, t2 = compute_t90(t100)
        t90 = t100[t1:t2 + 1]
        if len(t90) == 0:
            continue

        N_t90 = len(t90)
        p_len = N_t90 / fs

        # Pressure metrics (over full T100 for pk/pk2pk, T90 for rms)
        pk_µPa = float(np.max(np.abs(t100))) * scale
        pk2pk_µPa = float(np.max(t100) - np.min(t100)) * scale
        rms_µPa = float(np.sqrt(np.mean(t90 ** 2))) * scale

        # SEL (unweighted) over T90
        uwss_lin = np.sum(t90 ** 2) * scale ** 2 / fs
        uwss = 10 * np.log10(uwss_lin)
        # SEL over full 1-second T100 (SS1S)
        ss1s = 10 * np.log10(np.sum(t100 ** 2) * scale ** 2 / fs)

        # Frequency-weighted SELss via FFT on T90
        X_t90 = np.fft.fft(t90)
        freqs_t90 = np.fft.fftfreq(N_t90, 1 / fs)

        weighted_ss = {}
        for key, params in FREQ_WEIGHTS.items():
            G = freq_weight_gain(freqs_t90, *params)
            e = np.sum(np.abs(X_t90) ** 2 * G) * scale ** 2 / (N_t90 * fs)
            weighted_ss[key] = 10 * np.log10(e) if e > 0 else -999.0
            cum_energy[key] += e

        # Cumulative unweighted SEL
        cum_energy['UW'] += uwss_lin

        # PeakF: bin index (1-indexed, skip DC) of rfft peak in T90 window
        X_t90_rfft = np.fft.rfft(t90)
        peak_f = int(np.argmax(np.abs(X_t90_rfft[1:])) + 1)

        # 1/3 octave band SELs
        band_sels = octave_sels(t90, fs, scale, OCTAVE_FREQS, min_length=t100_samples)

        # Kurtosis and skewness (over T100)
        kurtosis = float(scipy.stats.kurtosis(t100, fisher=True))
        skewness = float(scipy.stats.skew(t100))

        # Crest factor
        crest_factor = pk_µPa / rms_µPa

        # Cumulative SELs in dB
        def to_dB(e):
            return round(10 * np.log10(e), 2) if e > 0 else -999.0

        pulse_number += 1
        row = {
            'Index':       pulse_number,
            'FName':       fname,
            'DT':          int(file_dt + start / fs),
            'T1':          t1,
            'T2':          t2,
            'P_Len':       round(p_len, 4),
            'pk':          round(20 * np.log10(pk_µPa), 2),
            'pk2pk':       round(20 * np.log10(pk2pk_µPa), 2),
            'rms':         round(20 * np.log10(rms_µPa), 2),
            'UWss':        round(uwss, 2),
            'SS1S':        round(ss1s, 2),
            'LFss':        round(weighted_ss['LF'], 2),
            'HFss':        round(weighted_ss['HF'], 2),
            'VHFss':       round(weighted_ss['VHF'], 2),
            'SIss':        round(weighted_ss['SI'], 2),
            'PCWss':       round(weighted_ss['PCW'], 2),
            'OCWss':       round(weighted_ss['OCW'], 2),
            'UWcum':       to_dB(cum_energy['UW']),
            'LFcum':       to_dB(cum_energy['LF']),
            'HFcum':       to_dB(cum_energy['HF']),
            'VHFcum':      to_dB(cum_energy['VHF']),
            'SIcum':       to_dB(cum_energy['SI']),
            'PCWcum':      to_dB(cum_energy['PCW']),
            'OCWcum':      to_dB(cum_energy['OCW']),
            'Kurtosis':    round(kurtosis, 2),
            'Skew':        round(skewness, 2),
            'StartSample': start,
            't100Len':     t100_samples,
            'crestFactor': round(crest_factor, 6),
            'PeakF':       peak_f,
        }
        for fc, sel_val in zip(OCTAVE_FREQS, band_sels):
            row[f'{fc}_hz'] = sel_val

        rows.append(row)
        if on_progress:
            on_progress(idx + 1, len(pulse_peaks))

    df = pd.DataFrame(rows)
    if save:
        out_path = os.path.splitext(wav_path)[0] + '_PileResults.csv'
        df.to_csv(out_path, index=False)
        print(f'Saved {len(df)} pulses to {out_path}')
    return df

if __name__ == '__main__':
    process(input_wav_file)