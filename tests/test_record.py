"""Gate 1b checks on synthetic recordings (no audio hardware needed)."""
import wave

import numpy as np
import pytest

import record

RATE = 48000


def write_wav(path, samples):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(np.repeat(samples[:, None], 2, 1).astype(np.int16).tobytes())


def write_log(path, rows):
    if len(rows[0]) == 3:
        path.write_text("time_ns,cumulative_frames,mono_ns\n" + "".join(f"{t},{f},{m}\n" for t, f, m in rows))
    else:
        path.write_text("time_ns,cumulative_frames\n" + "".join(f"{t},{f}\n" for t, f in rows))


def test_monotonic_column_ignores_a_wall_clock_resync_but_catches_a_stall(tmp_path):
    rows = [(10**18 + i * 10**9 + (2 * 10**9 if i >= 30 else 0), (i + 1) * RATE, 5 * 10**12 + i * 10**9) for i in range(60)]
    write_log(tmp_path / "a.clock.csv", rows)  # wall clock jumps +2 s at row 30 (a resync); monotonic doesn't
    assert np.abs(record.clock_drift(tmp_path / "a.clock.csv", RATE)).max() < 1e-9
    assert abs(record.wall_clock_step(tmp_path / "a.clock.csv") - 2) < 1e-9

    stalled = [(t, f, m + (5 * 10**9 if i >= 30 else 0)) for i, (t, f, m) in enumerate(rows)]  # 5 s with no frames
    write_log(tmp_path / "b.clock.csv", stalled)
    assert np.abs(record.clock_drift(tmp_path / "b.clock.csv", RATE)).max() > record.MAX_DRIFT_S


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


def test_peak_dbfs_and_write_once(tmp_path):
    write_wav(tmp_path / "p.wav", np.array([0, -32768, 0]))
    assert record.peak_dbfs(tmp_path / "p.wav") == 0.0
    write_wav(tmp_path / "q.wav", np.zeros(10))
    assert record.peak_dbfs(tmp_path / "q.wav") < -90
    (tmp_path / "r.wav").touch()
    with pytest.raises(FileExistsError):  # refused before the audio library is even imported
        record.record(tmp_path / "r.wav")


def test_longest_pause(tmp_path):
    tone = 0.3 * 32767 * np.sin(2 * np.pi * 440 * np.arange(2 * RATE) / RATE)
    write_wav(tmp_path / "x.wav", np.concatenate([tone, np.zeros(30 * RATE), tone]))
    write_log(tmp_path / "x.clock.csv", [(i * 10**9, (i + 1) * RATE) for i in range(34)])
    assert abs(record.check(tmp_path / "x.wav")["longest_pause_s"] - 30) <= 0.2


def test_levels_are_the_same_at_any_block_size(tmp_path):
    rng = np.random.default_rng(0)
    write_wav(tmp_path / "x.wav", rng.integers(-20000, 20000, 3 * RATE + 1234))  # ends in a partial window
    db_one, peak_one = record.levels(tmp_path / "x.wav", block_windows=10**6)
    db_many, peak_many = record.levels(tmp_path / "x.wav", block_windows=7)
    assert len(db_one) == 30 and np.array_equal(db_one, db_many) and peak_one == peak_many


def test_check_reports_both(tmp_path):
    write_wav(tmp_path / "x.wav", np.full(5 * RATE, 3000))
    write_log(tmp_path / "x.clock.csv", [(i * 10**9, (i + 1) * RATE) for i in range(5)])
    r = record.check(tmp_path / "x.wav", video_seconds=5)
    assert r["drift_ok"] and r["duration_ok"], r
