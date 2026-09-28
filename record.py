"""Record what the computer is playing (WASAPI loopback) to a WAV plus a per-chunk clock log.

    uv run python record.py                              # -> data/raw/<DATE>/audio.wav (Ctrl+C to stop)
    uv run python record.py --out data/derived/recorder_tests/pause_test.wav --seconds 60   # Gate 1 pause test
    uv run python record.py --check data/raw/<DATE>/audio.wav --video-seconds 1723

Loopback delivers no frames while nothing is playing, which would hide gaps. So while recording we also play
silence to the same output device: frames keep flowing through pauses, and frames vs wall clock stays honest.
"""
import argparse
import hashlib
import time
import wave
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import config
import fetch

CHUNK_FRAMES = 1024
MAX_DRIFT_S = 0.25  # Gate 1: frames/rate vs elapsed wall clock, at every chunk
SILENCE_DBFS = -50


def record(out, seconds=None):
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} exists; recordings are write-once")
    import pyaudiowpatch as pyaudio  # Windows-only; imported here so checks and tests run anywhere

    log_path = out.with_suffix(".clock.csv")
    p = pyaudio.PyAudio()
    loop = p.get_default_wasapi_loopback()
    speaker = p.get_device_info_by_index(p.get_host_api_info_by_type(pyaudio.paWASAPI)["defaultOutputDevice"])
    rate, channels = int(loop["defaultSampleRate"]), loop["maxInputChannels"]
    silence = bytes(2 * speaker["maxOutputChannels"] * CHUNK_FRAMES)
    keepalive = p.open(format=pyaudio.paInt16, channels=speaker["maxOutputChannels"], rate=int(speaker["defaultSampleRate"]),
                       output=True, output_device_index=speaker["index"], frames_per_buffer=CHUNK_FRAMES,
                       stream_callback=lambda *_: (silence, pyaudio.paContinue))
    mic = p.open(format=pyaudio.paInt16, channels=channels, rate=rate, input=True,
                 input_device_index=loop["index"], frames_per_buffer=CHUNK_FRAMES)
    print(f"recording {loop['name']} at {rate} Hz x{channels} -> {out}  (Ctrl+C to stop)")
    frames, start = 0, time.monotonic()
    with wave.open(str(out), "wb") as wav, open(log_path, "w") as log:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        # time_ns: wall clock (for anchoring live recordings); mono_ns: can't jump on a clock resync (for drift)
        log.write("time_ns,cumulative_frames,mono_ns\n")
        try:
            while seconds is None or time.monotonic() - start < seconds:
                data = mic.read(CHUNK_FRAMES, exception_on_overflow=False)
                t, mono = time.time_ns(), time.perf_counter_ns()
                wav.writeframes(data)
                frames += len(data) // (2 * channels)
                log.write(f"{t},{frames},{mono}\n")
        except KeyboardInterrupt:
            pass
    for s in (mic, keepalive):
        s.stop_stream()
        s.close()
    p.terminate()
    return out, log_path, loop["name"]


def _clock_log(log_path):
    return np.loadtxt(log_path, delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)


def clock_drift(log_path, rate):
    """Per chunk: audio seconds recorded minus seconds elapsed, both since the first chunk. Elapsed time comes
    from the monotonic column when the log has one; older two-column logs (e.g. the Sep 16 capture) use wall time."""
    log = _clock_log(log_path)
    f, t = log[:, 1], log[:, 2] if log.shape[1] > 2 else log[:, 0]
    return (f - f[0]) / rate - (t - t[0]) / 1e9


def wall_clock_step(log_path):
    """Largest divergence between wall-clock and monotonic elapsed time (s): a resync or clock jump mid-recording."""
    log = _clock_log(log_path)
    if log.shape[1] < 3:
        return None
    wall, mono = log[:, 0] - log[0, 0], log[:, 2] - log[0, 2]
    return float(np.abs(wall - mono).max() / 1e9)


def _loud_windows(wav_path, threshold_dbfs=SILENCE_DBFS, window_s=0.1):
    """Indices of the 100 ms windows louder than the threshold."""
    with wave.open(str(wav_path)) as w:
        rate, ch = w.getframerate(), w.getnchannels()
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, ch).astype(np.float32) / 32768
    n = int(rate * window_s)
    windows = x[: len(x) // n * n].reshape(-1, n * ch)
    return np.flatnonzero(20 * np.log10(np.sqrt((windows**2).mean(1)) + 1e-12) > threshold_dbfs)


def trimmed_seconds(wav_path, threshold_dbfs=SILENCE_DBFS, window_s=0.1):
    """Duration between the first and last 100 ms window louder than the threshold."""
    loud = _loud_windows(wav_path, threshold_dbfs, window_s)
    return 0.0 if len(loud) == 0 else (loud[-1] - loud[0] + 1) * window_s


def peak_dbfs(wav_path):
    """Loudest sample in dBFS. Speech from a normal playback volume peaks above about -12 dBFS; a capture
    near -90 means the system or app volume is almost off (loopback on this laptop records after the volume)."""
    with wave.open(str(wav_path)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16)
    return float(20 * np.log10(max(-int(x.min()), int(x.max()), 1) / 32768))


def check(wav_path, video_seconds=None):
    wav_path = Path(wav_path)
    with wave.open(str(wav_path)) as w:
        rate = w.getframerate()
    drift = clock_drift(wav_path.with_suffix(".clock.csv"), rate)
    loud = _loud_windows(wav_path)
    result = {"max_abs_drift_s": float(np.abs(drift).max()), "drift_ok": bool(np.abs(drift).max() <= MAX_DRIFT_S),
              "drift_range_s": round(float(drift.max() - drift.min()), 4),  # a lost chunk stands out against ~0.01 s
              "wall_clock_step_s": wall_clock_step(wav_path.with_suffix(".clock.csv")),
              "peak_dbfs": round(peak_dbfs(wav_path), 1),
              "longest_pause_s": round(float(np.diff(loud).max() - 1) * 0.1, 1) if len(loud) > 1 else 0.0}
    if video_seconds is not None:
        trimmed = trimmed_seconds(wav_path)
        result.update(trimmed_s=round(float(trimmed), 1), duration_ok=bool(abs(trimmed - video_seconds) <= 2))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", help="default: data/raw/<DATE>/audio.wav (logged in MANIFEST.json)")
    ap.add_argument("--seconds", type=float)
    ap.add_argument("--check", metavar="WAV", help="run the Gate 1 audio checks on an existing recording")
    ap.add_argument("--video-seconds", type=float, help="the video's length, for the duration check")
    args = ap.parse_args()
    if args.check:
        print(check(args.check, args.video_seconds))
        return
    out = Path(args.out) if args.out else fetch.raw_dir(config.DATE) / "audio.wav"
    wav, log, device = record(out, args.seconds)
    if not args.out:  # log the raw capture before any check, so a failing check can't leave it unrecorded
        with wave.open(str(wav)) as w:
            seconds = round(w.getnframes() / w.getframerate(), 3)
        rows = sum(1 for _ in open(log)) - 1
        for path, extra in ((wav, {"seconds": seconds}), (log, {"rows": rows})):
            with open(path, "rb") as f:
                sha = hashlib.file_digest(f, "sha256").hexdigest()
            fetch.record(config.DATE, path.name, sha256=sha, bytes=path.stat().st_size,
                         source=f"WASAPI loopback of the federalreserve.gov player ({device})",
                         fetched_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), **extra)
    print(check(wav, None if args.out else config.VIDEO_SECONDS))


if __name__ == "__main__":
    main()
