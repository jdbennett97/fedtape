"""Record what the computer is playing (WASAPI loopback) to a WAV plus a per-chunk clock log.

    uv run python record.py                              # -> data/raw/<DATE>/audio.wav (Ctrl+C to stop)
    uv run python record.py --out pause_test.wav --seconds 60   # Gate 1 pause test (pause the player ~30 s)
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
    import pyaudiowpatch as pyaudio  # Windows-only; imported here so checks and tests run anywhere

    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} exists; recordings are write-once")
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
        log.write("time_ns,cumulative_frames\n")
        try:
            while seconds is None or time.monotonic() - start < seconds:
                data = mic.read(CHUNK_FRAMES, exception_on_overflow=False)
                t = time.time_ns()
                wav.writeframes(data)
                frames += len(data) // (2 * channels)
                log.write(f"{t},{frames}\n")
        except KeyboardInterrupt:
            pass
    for s in (mic, keepalive):
        s.stop_stream()
        s.close()
    p.terminate()
    return out, log_path, loop["name"]


def clock_drift(log_path, rate):
    """Per chunk: audio seconds recorded minus wall-clock seconds elapsed, both since the first chunk."""
    log = np.loadtxt(log_path, delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
    t, f = log[:, 0], log[:, 1]
    return (f - f[0]) / rate - (t - t[0]) / 1e9


def trimmed_seconds(wav_path, threshold_dbfs=SILENCE_DBFS, window_s=0.1):
    """Duration between the first and last 100 ms window louder than the threshold."""
    with wave.open(str(wav_path)) as w:
        rate, ch = w.getframerate(), w.getnchannels()
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, ch).astype(np.float32) / 32768
    n = int(rate * window_s)
    windows = x[: len(x) // n * n].reshape(-1, n * ch)
    loud = np.flatnonzero(20 * np.log10(np.sqrt((windows**2).mean(1)) + 1e-12) > threshold_dbfs)
    return 0.0 if len(loud) == 0 else (loud[-1] - loud[0] + 1) * window_s


def check(wav_path, video_seconds=None):
    wav_path = Path(wav_path)
    with wave.open(str(wav_path)) as w:
        rate = w.getframerate()
    drift = clock_drift(wav_path.with_suffix(".clock.csv"), rate)
    result = {"max_abs_drift_s": float(np.abs(drift).max()), "drift_ok": bool(np.abs(drift).max() <= MAX_DRIFT_S)}
    if video_seconds is not None:
        trimmed = trimmed_seconds(wav_path)
        result.update(trimmed_s=trimmed, duration_ok=abs(trimmed - video_seconds) <= 2)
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
    print(check(wav))
    if not args.out:
        for path in (wav, log):
            fetch.record(config.DATE, path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                         bytes=path.stat().st_size, source=f"WASAPI loopback of the federalreserve.gov player ({device})",
                         fetched_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))


if __name__ == "__main__":
    main()
