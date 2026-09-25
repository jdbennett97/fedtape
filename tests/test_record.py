"""Gate 1b checks on synthetic recordings (no audio hardware needed)."""
import wave

import numpy as np

import record

RATE = 48000


def write_wav(path, samples):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(np.repeat(samples[:, None], 2, 1).astype(np.int16).tobytes())


def write_log(path, rows):
    path.write_text("time_ns,cumulative_frames\n" + "".join(f"{t},{f}\n" for t, f in rows))


def test_clock_drift_passes_for_steady_frames_and_catches_a_gap(tmp_path):
    steady = [(10**18 + i * 10**9, (i + 1) * RATE) for i in range(60)]  # one second of frames per second
    write_log(tmp_path / "a.clock.csv", steady)
    assert np.abs(record.clock_drift(tmp_path / "a.clock.csv", RATE)).max() < 1e-9

    stalled = steady[:30] + [(t + 5 * 10**9, f) for t, f in steady[30:]]  # 5 s of wall clock with no frames
    write_log(tmp_path / "b.clock.csv", stalled)
    assert np.abs(record.clock_drift(tmp_path / "b.clock.csv", RATE)).max() > record.MAX_DRIFT_S


def test_trimmed_seconds_ignores_leading_and_trailing_silence(tmp_path):
    tone = (0.3 * 32767 * np.sin(2 * np.pi * 440 * np.arange(10 * RATE) / RATE))
    samples = np.concatenate([np.zeros(3 * RATE), tone, np.zeros(4 * RATE)])
    write_wav(tmp_path / "x.wav", samples)
    assert abs(record.trimmed_seconds(tmp_path / "x.wav") - 10) <= 0.1


def test_check_reports_both(tmp_path):
    write_wav(tmp_path / "x.wav", np.full(5 * RATE, 3000))
    write_log(tmp_path / "x.clock.csv", [(i * 10**9, (i + 1) * RATE) for i in range(5)])
    r = record.check(tmp_path / "x.wav", video_seconds=5)
    assert r["drift_ok"] and r["duration_ok"], r
