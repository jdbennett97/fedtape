"""Record what the computer is playing (WASAPI loopback) to a WAV plus a per-chunk clock log.

    uv run python record.py --date 2026-10-28              # -> data/raw/<date>/audio.wav (Ctrl+C to stop)
    uv run python record.py --date 2026-09-16 --video-seconds 1723   # replay capture: also checks the length
    uv run python record.py --out data/derived/recorder_tests/pause_test.wav --seconds 60   # Gate 1 pause test
    uv run python record.py --check data/raw/2026-09-16/audio.wav --video-seconds 1723

--video-seconds is the video's length_s from data/raw/<date>/youtube_start_test.json; live captures have none.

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
WINDOW_S = 0.1


def record(out, seconds=None):
    """Record until `seconds` or Ctrl+C. Streams are always closed, even if the device fails mid-recording."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} exists; recordings are write-once")
    out.parent.mkdir(parents=True, exist_ok=True)
    import pyaudiowpatch as pyaudio  # Windows-only; imported here so checks and tests run anywhere

    log_path = out.with_suffix(".clock.csv")
    p = pyaudio.PyAudio()
    streams = []
    try:
        loop = p.get_default_wasapi_loopback()
        speaker = p.get_device_info_by_index(p.get_host_api_info_by_type(pyaudio.paWASAPI)["defaultOutputDevice"])
        rate, channels, out_channels = int(loop["defaultSampleRate"]), loop["maxInputChannels"], speaker["maxOutputChannels"]
        # silence of exactly the requested length: a short buffer would make PyAudio end the keepalive stream
        streams.append(p.open(format=pyaudio.paInt16, channels=out_channels, rate=int(speaker["defaultSampleRate"]),
                              output=True, output_device_index=speaker["index"], frames_per_buffer=CHUNK_FRAMES,
                              stream_callback=lambda _in, n, *_: (bytes(2 * out_channels * n), pyaudio.paContinue)))
        mic = p.open(format=pyaudio.paInt16, channels=channels, rate=rate, input=True,
                     input_device_index=loop["index"], frames_per_buffer=CHUNK_FRAMES)
        streams.append(mic)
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
        return out, log_path, loop["name"]
    finally:
        for s in streams:
            s.stop_stream()
            s.close()
        p.terminate()


def play(wav_path, t0, t1, pad_s=0.0, lead_s=0.25):
    """Play seconds [t0 - pad, t1 + pad] of a 16-bit WAV on the default output device (spot checks in Gates 2-3).
    `lead_s` of silence is played first and last, so output-device start-up can't swallow a short word's onset."""
    import pyaudiowpatch as pyaudio

    if t1 <= t0:  # a zero-length word would play nothing
        t0, t1 = t0 - 0.1, t1 + 0.1
    with wave.open(str(wav_path)) as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"{wav_path}: play() handles 16-bit WAVs only")
        rate, ch = w.getframerate(), w.getnchannels()
        start = max(0, int((t0 - pad_s) * rate))
        w.setpos(min(start, w.getnframes()))
        data = w.readframes(max(0, int((t1 + pad_s) * rate) - start))
    silence = bytes(2 * ch * int(lead_s * rate))
    p = pyaudio.PyAudio()
    try:
        s = p.open(format=pyaudio.paInt16, channels=ch, rate=rate, output=True)
        try:
            s.write(silence + data + silence)
        finally:
            s.stop_stream()
            s.close()
    finally:
        p.terminate()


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


def levels(wav_path, window_s=WINDOW_S, block_windows=600):
    """(RMS dBFS of each 100 ms window, peak |sample|), read in blocks so a long capture never sits in memory.
    A trailing partial window is ignored."""
    with wave.open(str(wav_path)) as w:
        n, ch = int(w.getframerate() * window_s), w.getnchannels()
        dbs, peak = [], 0
        while len(x := np.frombuffer(w.readframes(n * block_windows), np.int16)):
            peak = max(peak, -int(x.min()), int(x.max()))
            k = len(x) // (n * ch)
            if k:
                win = x[: k * n * ch].reshape(k, n * ch).astype(np.float32) / 32768
                dbs.append(20 * np.log10(np.sqrt((win**2).mean(1)) + 1e-12))
    return (np.concatenate(dbs) if dbs else np.zeros(0)), peak


def _trimmed(loud, window_s=WINDOW_S):
    return 0.0 if len(loud) == 0 else (loud[-1] - loud[0] + 1) * window_s


def _dbfs(peak):
    return float(20 * np.log10(max(peak, 1) / 32768))


def trimmed_seconds(wav_path, threshold_dbfs=SILENCE_DBFS, window_s=WINDOW_S):
    """Duration between the first and last 100 ms window louder than the threshold."""
    return _trimmed(np.flatnonzero(levels(wav_path, window_s)[0] > threshold_dbfs), window_s)


def peak_dbfs(wav_path):
    """Loudest sample in dBFS. Speech from a normal playback volume peaks above about -12 dBFS; a capture
    near -90 means the system or app volume is almost off (loopback on this laptop records after the volume)."""
    return _dbfs(levels(wav_path)[1])


def check(wav_path, video_seconds=None):
    wav_path = Path(wav_path)
    with wave.open(str(wav_path)) as w:
        rate = w.getframerate()
    log_path = wav_path.with_suffix(".clock.csv")
    drift = clock_drift(log_path, rate)
    db, peak = levels(wav_path)  # one pass over the file for every level-based check
    loud = np.flatnonzero(db > SILENCE_DBFS)
    result = {"max_abs_drift_s": float(np.abs(drift).max()), "drift_ok": bool(np.abs(drift).max() <= MAX_DRIFT_S),
              "drift_range_s": round(float(drift.max() - drift.min()), 4),  # a lost chunk stands out against ~0.01 s
              "wall_clock_step_s": wall_clock_step(log_path),
              "peak_dbfs": round(_dbfs(peak), 1),
              "longest_pause_s": round(float(np.diff(loud).max() - 1) * WINDOW_S, 1) if len(loud) > 1 else 0.0}
    if video_seconds is not None:
        trimmed = _trimmed(loud)
        result.update(trimmed_s=round(float(trimmed), 1), duration_ok=bool(abs(trimmed - video_seconds) <= 2))
    return result


def log_capture(date, wav, log, device, partial=False):
    """MANIFEST entries for a raw capture (sha256, bytes, seconds / rows)."""
    with wave.open(str(wav)) as w:
        seconds = round(w.getnframes() / w.getframerate(), 3)
    with open(log) as f:
        rows = sum(1 for _ in f) - 1
    for path, extra in ((wav, {"seconds": seconds}), (log, {"rows": rows})):
        with open(path, "rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        fetch.record(date, path.name, sha256=sha, bytes=path.stat().st_size,
                     source=f"WASAPI loopback of the federalreserve.gov player ({device})",
                     fetched_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                     **extra, **({"partial": "recording stopped by an error"} if partial else {}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", default=config.DATE, help="event date YYYY-MM-DD: output goes to data/raw/<date>/audio.wav")
    ap.add_argument("--out", help="a test recording path instead (not logged in MANIFEST.json)")
    ap.add_argument("--seconds", type=float)
    ap.add_argument("--check", metavar="WAV", help="run the Gate 1 audio checks on an existing recording")
    ap.add_argument("--video-seconds", type=float, help="the video's length, for the duration check (replays only)")
    args = ap.parse_args()
    if args.check:
        print(check(args.check, args.video_seconds))
        return
    out = Path(args.out) if args.out else fetch.raw_dir(args.date) / "audio.wav"
    try:
        wav, log, device = record(out, args.seconds)
    except BaseException:  # log whatever was captured before re-raising, so the write-once file isn't orphaned
        log_path = out.with_suffix(".clock.csv")
        if not args.out and out.exists() and log_path.exists():
            log_capture(args.date, out, log_path, "unknown", partial=True)
        raise
    if not args.out:  # log the raw capture before any check, so a failing check can't leave it unrecorded
        log_capture(args.date, wav, log, device)
    print(check(wav, args.video_seconds))


if __name__ == "__main__":
    main()
