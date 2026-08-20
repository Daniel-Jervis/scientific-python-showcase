from datetime import datetime
import numpy as np
import pytest
import scipy.io.wavfile as wav

import data_tool

def test_detect_pulses_finds_every_impulse():
    fs = 64000
    data = np.random.default_rng(0).normal(0, 0.001, 10 * fs)
    peaks = [2 * fs, 5 * fs, 8 * fs]
    for p in peaks:
        data[p] = 1.0

    assert list(data_tool.detect_pulses(data, fs)) == peaks

def test_compute_t90_returns_the_energy_boundaries():
    window = np.zeros(1000)
    window[200:400] = 1.0

    t1, t2 = data_tool.compute_t90(window)

    assert (t1, t2) == (209, 389)

def test_octave_sels_places_a_tone_in_its_own_band():
    fs = 64000
    tone = np.sin(2 * np.pi * 1000 * np.arange(fs) / fs)
    expected = 10 * np.log10(0.5)

    bands = dict(zip(data_tool.OCTAVE_FREQS, data_tool.octave_sels(tone, fs, 1.0, data_tool.OCTAVE_FREQS)))

    assert bands[1000] == pytest.approx(expected, abs=0.01)
    assert max(v for f, v in bands.items() if f != 1000) < expected - 40

def test_read_wav_normalises_samples_and_takes_the_first_channel(tmp_path):
    fs = 8000
    stereo = np.array([[16384, -16384], [-32768, 0]], dtype=np.int16)
    path = tmp_path / "channelA_2026-01-02_03-04-05.wav"
    wav.write(path, fs, stereo)

    fs_read, data = data_tool.read_wav(path)

    assert fs_read == fs
    assert list(data) == [0.5, -1.0]

def test_read_wav_centres_unsigned_samples_about_zero(tmp_path):
    fs = 8000
    path = tmp_path / "channelA_2026-01-02_03-04-05.wav"
    wav.write(path, fs, np.array([128, 192, 0], dtype=np.uint8))

    _, data = data_tool.read_wav(path)

    assert list(data) == [0.0, 0.5, -1.0]

def test_parse_file_start_reads_the_timestamp_from_the_name():
    path = "AudioFiles/channelA_2026-08-18_12-45-00.wav"

    assert data_tool.parse_file_start(path) == datetime(2026, 8, 18, 12, 45)

def test_fft_sel_matches_the_time_domain_energy():
    fs = 1000
    signal = np.random.default_rng(1).normal(0, 1, fs)
    expected = 10 * np.log10(np.sum(signal ** 2) / fs)

    assert data_tool.fft_sel(signal, fs, 1.0) == pytest.approx(expected)
    assert data_tool.fft_sel(signal, fs, 10.0) == pytest.approx(expected + 20)

def test_freq_weight_gain_is_flat_in_band_and_rolls_off_outside():
    freqs = np.array([20.0, 2000.0, 200000.0])

    gain_dB = 10 * np.log10(data_tool.freq_weight_gain(freqs, *data_tool.FREQ_WEIGHTS['LF']))

    assert gain_dB[1] == pytest.approx(0.0, abs=0.5)
    assert gain_dB[0] < -15
    assert gain_dB[2] < -15

def test_freq_weight_gain_peaks_at_zero_db_for_every_group():
    freqs = np.logspace(1, 6, 100001)

    for group, params in data_tool.FREQ_WEIGHTS.items():
        peak_dB = np.max(10 * np.log10(data_tool.freq_weight_gain(freqs, *params)))

        assert peak_dB == pytest.approx(0.0, abs=0.01), group
