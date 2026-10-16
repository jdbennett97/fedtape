"""Record what the computer is playing (WASAPI loopback) to a WAV plus a per-chunk clock log.

    uv run python record.py --out data/derived/recorder_tests/rehearsal.wav --video-seconds 3825   # Gate R rehearsal
    uv run python record.py --date 2026-10-28              # live -> data/raw/<date>/audio.wav (Ctrl+C to stop)
    uv run python record.py --date 2026-09-16 --video-seconds 1723   # replay capture: also checks the length
    uv run python record.py --out data/derived/recorder_tests/pause_test.wav --seconds 60   # Gate 1 pause test
    uv run python record.py --check data/derived/recorder_tests/rehearsal.wav --video-seconds 3825

--video-seconds is the video's length; live captures have none. Before and after a live recording, run
`clock.py before` and `clock.py after` with the same --date or --out: --check then reports Gate R's clock checks too.

Loopback delivers no frames while nothing is playing, which would hide gaps. So while recording we also play
silence to the same output device: frames keep flowing through pauses, and frames vs QPC stays honest.

Live recordings (user decisions 2026-10-16, the plan's "Live recorder"): audio is timed by QPC (time.perf_counter_ns,
which Windows never adjusts), and clock.py ties QPC to UTC with NIST samples before, every 5 minutes during (a
background thread here) and after. Hardening (Decision 6):
- the loopback opens with a 4096-frame buffer (171 ms at 48 kHz; reads stay 1024 frames). At 1024 the buffer held
  43 ms and lost 21-635 ms in 3 of 7 test runs under load, with no error: PortAudio's WASAPI code never reports an
  overflow, so the buffer is the only protection and timing the only way to see a loss;
- above-normal priority and no power throttling for this process;
- a device error continues into a new segment file, <stem>.seg2.wav with its own clock log, on the same device
  (reopened by name), instead of ending the recording;
- stop/close errors never hide the real error, and PortAudio is always terminated;
- a read watchdog (the user's decision, 2026-10-16): PortAudio's read has no timeout, so after 2 s without a read
  another thread stops the stream, and the hung read becomes a device error and a new segment.
--check finds lost audio (a permanent step in frames vs QPC) and player stalls (runs of digital silence, which
only the keepalive writes, between the first and the last speech).

Files next to the WAV: <stem>.clock.csv (per chunk: time_ns = the precise wall clock, for reference only;
cumulative_frames; mono_ns = QPC), <stem>.events.csv (start, priority, segments, device errors, stop) and
<stem>.ntp_during.csv (clock.py's samples).
"""
import argparse
import csv
import ctypes
import json
import re
import sys
import threading
import time
import wave
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import clock
import config
import fetch

CHUNK_FRAMES = 1024  # each read
LOOPBACK_BUFFER_FRAMES = 4096  # Decision 6: the WASAPI buffer PortAudio opens (PyAudio sizes it from this)
MAX_DRIFT_S = 0.25  # Gate 1: frames/rate vs elapsed QPC time, at every chunk
SILENCE_DBFS = -50
WINDOW_S = 0.1
STALL_S = 0.2  # Decision 6: digital silence this long between the first and last speech is a stall
# Decision 6 says "exact zeros", but on this laptop the keepalive's zeros come out as 0 and +/-1 (PortAudio's dither;
# 480,000 samples of pure silence held nothing else, 2026-10-16), so digital silence is |sample| <= 1. Exact zeros
# found none of pause_test2's 30 s player pause; this finds it to 0.01 s, and nothing inside Sep 16's speech.
DITHER_LSB = 1
STEP_NS = 5 * 10**6  # Decision 6: a permanent step this big in frames vs QPC is lost audio (a lost packet: ~10 ms)
STEP_SIDE_S = 30  # the step test compares the median residual over 30 s before and after each second
STEP_EDGE_S = 3  # ... from 3 s into each segment to 3 s before its end
ENVELOPE_WINDOW_S = 10  # the lower-envelope fit takes each 10 s window's earliest read
REOPEN_WAIT_S = 1.0
# The user's decision (2026-10-16, beyond Decision 6's minimal set): PortAudio's blocking read has no timeout, so if
# the keepalive dies or the endpoint stops delivering, the loop would hang silently for the rest of the press
# conference (and Ctrl+C couldn't break it). A watchdog thread stops the stream after this long without a read, which
# makes the read fail: a device error, so the recording continues in a new segment.
WATCHDOG_S = 2.0
WATCHDOG_POLL_S = 0.25


class EventLog:
    """<stem>.events.csv: one row per event (qpc_ns, wall_ns, event, detail), flushed at once; write-once. The read
    watchdog writes from its own thread, hence the lock."""

    def __init__(self, path):
        self.path = Path(path)
        self._f = open(self.path, "x", newline="", encoding="utf-8")
        self._w = csv.writer(self._f)
        self._w.writerow(["qpc_ns", "wall_ns", "event", "detail"])
        self._lock = threading.Lock()

    def add(self, event, detail=""):
        with self._lock:
            self._w.writerow([time.perf_counter_ns(), clock.precise_time_ns(), event, detail])
            self._f.flush()

    def close(self):
        self._f.close()


def raise_priority():
    """Decision 6: above-normal priority and no power throttling (EcoQoS) for this process only, through ctypes (no
    admin, no system setting): execution speed and timer-resolution requests are never throttled. What took effect."""
    if sys.platform != "win32":
        return {}
    from ctypes import wintypes

    class State(ctypes.Structure):  # PROCESS_POWER_THROTTLING_STATE
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    k32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    me = k32.GetCurrentProcess()
    # Version 1; control EXECUTION_SPEED (0x1) and IGNORE_TIMER_RESOLUTION (0x4); state 0 = neither throttled
    state = State(1, 0x1 | 0x4, 0)
    return {"above_normal_priority": bool(k32.SetPriorityClass(me, 0x8000)),
            "power_throttling_off": bool(k32.SetProcessInformation(me, 4, ctypes.byref(state), ctypes.sizeof(state)))}


def _devices(p, pa, speaker_name=None):
    """The output device and its loopback twin: the default output, or after a device error the same one by name."""
    if speaker_name is None:
        speaker = p.get_default_wasapi_device(d_out=True)
    else:
        speaker = next((d for d in p.get_device_info_generator_by_host_api(host_api_type=pa.paWASAPI)
                        if d["name"] == speaker_name and not d["isLoopbackDevice"]), None)
        if speaker is None:
            raise LookupError(f"{speaker_name!r} is not available")
    return speaker, p.get_wasapi_loopback_analogue_by_dict(speaker)


def _close(streams, p, events=None):
    """Stop and close every stream, then terminate PortAudio, each in its own try. After a read error PyAudio has
    already closed the stream, so stop_stream() raises 'Stream not open': it used to hide the real error and skip
    terminate(), and a reopen needs every PyAudio instance terminated (Pa_Initialize is reference-counted)."""
    for s in reversed(streams):
        for step in (s.stop_stream, s.close):
            try:
                step()
            except Exception as e:  # noqa: BLE001 - never mask the error that got us here
                if events:
                    events.add("close_error", f"{step.__name__}: {e!r}")
    try:
        p.terminate()
    except Exception as e:  # noqa: BLE001
        if events:
            events.add("close_error", f"terminate: {e!r}")


class Watchdog:
    """Stops `stream` from its own thread once no read has returned for WATCHDOG_S (the user's decision, 2026-10-16).
    PortAudio's read then returns or raises (it frees a blocked read within ~15 ms, research 2026-10-06), and the
    loop treats it as a device error. It fires once; the next segment gets a new one."""

    def __init__(self, stream, events):
        self.stream, self.events, self.limit_ns = stream, events, round(WATCHDOG_S * 1e9)
        self.last, self.fired, self._done = time.perf_counter_ns(), threading.Event(), threading.Event()
        self._thread = threading.Thread(target=self._run, name="read-watchdog", daemon=True)

    def start(self):
        self.last = time.perf_counter_ns()
        self._thread.start()
        return self

    def fed(self, qpc_ns):
        self.last = qpc_ns

    def _run(self):
        while not self._done.wait(WATCHDOG_POLL_S):
            gap = time.perf_counter_ns() - self.last
            if gap > self.limit_ns:
                self.fired.set()
                self.events.add("watchdog", f"no read for {gap / 1e9:.2f} s: stopping the stream")
                print(f"no audio for {gap / 1e9:.1f} s: restarting the capture", file=sys.stderr, flush=True)
                try:
                    self.stream.stop_stream()
                except Exception as e:  # noqa: BLE001 - the read loop still sees `fired`
                    self.events.add("close_error", f"watchdog stop_stream: {e!r}")
                return

    def stop(self):
        self._done.set()
        if self._thread.is_alive():
            self._thread.join(WATCHDOG_POLL_S + 1)


def _segment(pa, wav_path, speaker_name, stop_at, events):
    """One unbroken stretch of audio: open the devices, record until `stop_at`, Ctrl+C or a device error. Returns
    ((wav, log, device), speaker name, how it ended: 'done', 'stopped' or 'device error')."""
    p = pa.PyAudio()
    streams = []
    try:
        speaker, loop = _devices(p, pa, speaker_name)
        rate, channels, out_channels = int(loop["defaultSampleRate"]), loop["maxInputChannels"], speaker["maxOutputChannels"]
        # silence of exactly the requested length: a short buffer would make PyAudio end the keepalive stream
        streams.append(p.open(format=pa.paInt16, channels=out_channels, rate=int(speaker["defaultSampleRate"]),
                              output=True, output_device_index=speaker["index"], frames_per_buffer=CHUNK_FRAMES,
                              stream_callback=lambda _in, n, *_: (bytes(2 * out_channels * n), pa.paContinue)))
        mic = p.open(format=pa.paInt16, channels=channels, rate=rate, input=True, input_device_index=loop["index"],
                     frames_per_buffer=LOOPBACK_BUFFER_FRAMES)
        streams.append(mic)
        log_path = wav_path.with_suffix(".clock.csv")
        events.add("segment", f"{wav_path.name}: {loop['name']} at {rate} Hz x{channels}")
        print(f"recording {loop['name']} at {rate} Hz x{channels} -> {wav_path}  (Ctrl+C to stop)", flush=True)
        frames, ended = 0, "done"
        with open(wav_path, "xb") as raw, wave.open(raw, "wb") as wav, open(log_path, "x") as log:
            wav.setnchannels(channels)
            wav.setsampwidth(2)
            wav.setframerate(rate)
            # time_ns: Windows' precise wall clock, for reference; mono_ns: QPC, which anchors the audio
            log.write("time_ns,cumulative_frames,mono_ns\n")
            dog = Watchdog(mic, events)
            try:
                dog.start()
                while stop_at is None or time.perf_counter() < stop_at:
                    try:
                        data = mic.read(CHUNK_FRAMES, exception_on_overflow=False)
                    except OSError as e:  # unplugged, reconfigured, exclusive-mode takeover, driver restart
                        ended = "device error"
                        events.add("device_error", repr(e) + (" (after the watchdog)" if dog.fired.is_set() else ""))
                        print(f"device error: {e!r}; continuing in a new segment", file=sys.stderr, flush=True)
                        break
                    mono, t = time.perf_counter_ns(), clock.precise_time_ns()
                    if dog.fired.is_set():  # back only because the watchdog stopped the stream: not trustworthy audio
                        ended = "device error"
                        events.add("device_error", "the watchdog stopped a hung read")
                        break
                    dog.fed(mono)
                    wav.writeframes(data)
                    frames += len(data) // (2 * channels)
                    log.write(f"{t},{frames},{mono}\n")
            except KeyboardInterrupt:
                ended = "stopped"
            finally:
                dog.stop()
        return (wav_path, log_path, loop["name"]), speaker["name"], ended
    finally:
        _close(streams, p, events)


def segment_path(out, k):
    """Segment k of a recording: the file itself for k = 1, then <stem>.seg2.wav, <stem>.seg3.wav, ..."""
    return out if k == 1 else out.with_name(f"{out.stem}.seg{k}{out.suffix}")


def record(out, seconds=None, pa=None, boost=True):
    """Record until `seconds` or Ctrl+C. Returns the segments [(wav, log, device)]: one, unless a device error made it
    continue into <stem>.seg2.wav, ... The first open must succeed (else its error is raised and nothing is left
    behind); after a device error the same device is retried every second until it's back or the recording stops."""
    out = Path(out)
    # every file this recording may write, segments included: a leftover seg2 would otherwise look like a device
    # that never comes back (FileExistsError is an OSError) and the recorder would retry forever
    for p in (out, out.with_suffix(".events.csv"), out.with_suffix(".ntp_during.csv"), *segments_of(out)[1:]):
        if p.exists():
            raise FileExistsError(f"{p} exists; recordings are write-once")
    out.parent.mkdir(parents=True, exist_ok=True)
    if pa is None:
        import pyaudiowpatch as pa  # Windows-only; imported here so checks and tests run anywhere
    events = EventLog(out.with_suffix(".events.csv"))
    logger = clock.NtpLogger(out.with_suffix(".ntp_during.csv"), out.parent).start()
    stop_at = None if seconds is None else time.perf_counter() + seconds
    segments, speaker, ended = [], None, "time up"
    try:
        events.add("start", f"python {sys.version.split()[0]}, chunk {CHUNK_FRAMES}, buffer {LOOPBACK_BUFFER_FRAMES}")
        if boost:
            events.add("priority", json.dumps(raise_priority()))
        while stop_at is None or time.perf_counter() < stop_at:
            try:
                seg, speaker, ended = _segment(pa, segment_path(out, len(segments) + 1), speaker, stop_at, events)
            except (OSError, LookupError) as e:
                if not segments or isinstance(e, (KeyError, IndexError)):  # those LookupErrors are bugs, not devices
                    raise
                events.add("reopen_failed", repr(e))
                print(f"reopen failed ({e!r}); retrying in {REOPEN_WAIT_S:g} s", file=sys.stderr, flush=True)
                time.sleep(REOPEN_WAIT_S)
                continue
            segments.append(seg)
            if ended != "device error":
                break
        events.add("stop", ended)
    except KeyboardInterrupt:
        events.add("stop", "stopped")
    finally:
        logger.stop()
        events.close()
        if not segments:  # nothing was recorded: leave nothing behind, so the same command can be run again
            for p in (events.path, logger.path):
                p.unlink(missing_ok=True)
    return segments


def play(wav_path, t0, t1, lead_s=0.25):
    """Play seconds [t0, t1] of a 16-bit WAV on the default output device (spot checks in Gates 2-3).
    `lead_s` of silence is played first and last, so output-device start-up can't swallow a short word's onset."""
    import pyaudiowpatch as pyaudio

    if t1 <= t0:  # a zero-length word would play nothing
        t0, t1 = t0 - 0.1, t1 + 0.1
    with wave.open(str(wav_path)) as w:
        if w.getsampwidth() != 2:
            raise ValueError(f"{wav_path}: play() handles 16-bit WAVs only")
        rate, ch = w.getframerate(), w.getnchannels()
        start = max(0, int(t0 * rate))
        w.setpos(min(start, w.getnframes()))
        data = w.readframes(max(0, int(t1 * rate) - start))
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


def _elapsed(log):
    """(cumulative frames, read-return times in ns): QPC when the log has the mono column, else wall time."""
    return log[:, 1], log[:, 2] if log.shape[1] > 2 else log[:, 0]


def clock_drift(log_path, rate):
    """Per chunk: audio seconds recorded minus seconds elapsed, both since the first chunk. Elapsed time comes
    from the monotonic column when the log has one; older two-column logs (e.g. the Sep 16 capture) use wall time."""
    f, t = _elapsed(_clock_log(log_path))
    return (f - f[0]) / rate - (t - t[0]) / 1e9


def wall_clock_step(log_path):
    """Largest divergence between wall-clock and monotonic elapsed time (s): a resync or clock jump mid-recording."""
    return _wall_step(_clock_log(log_path))


def _wall_step(log):
    if log.shape[1] < 3:
        return None
    wall, mono = log[:, 0] - log[0, 0], log[:, 2] - log[0, 2]
    return float(np.abs(wall - mono).max() / 1e9)


@dataclass(frozen=True)
class Envelope:
    """Read-return time (ns) of cumulative frame count n: t0 + a + b * (n - f0). Reads only ever return late (WASAPI
    hands over 10 ms packets, a busy loop reads later still), so this line runs along the earliest reads, not the
    average one: plain least squares sits ~5 ms late and tilts toward stalls."""
    t0: int
    f0: int
    a: float
    b: float  # ns per frame

    def at(self, n):
        return self.t0 + self.a + self.b * (np.asarray(n, dtype=np.int64) - self.f0)

    def ppm(self, rate):
        """How fast the audio clock runs against the time column, in ppm (positive: more frames per second)."""
        return (1e9 / (self.b * rate) - 1) * 1e6


def envelope(f, t, rate, window_s=ENVELOPE_WINDOW_S, breaks=()):
    """Least squares through each `window_s` window's earliest read (earliest against the nominal rate). `breaks`:
    frame counts where audio was lost (loss_steps): the line keeps one slope but each stretch between breaks gets its
    own offset, so a step can't tilt it; `a` is the first stretch's (the one frame 0 is in)."""
    x, y = (f - f[0]).astype(float), (t - t[0]).astype(float)  # exact: well under 2**53
    r = y - x * (1e9 / rate)
    win = (x // (window_s * rate)).astype(np.int64)
    starts = np.flatnonzero(np.r_[True, win[1:] != win[:-1]])
    idx = np.array([s + int(np.argmin(r[s:e])) for s, e in zip(starts, np.r_[starts[1:], len(r)])])
    part = np.searchsorted(np.asarray(breaks, float) - f[0], x[idx], side="right")
    if len(idx) > part.max() + 1:
        design = np.zeros((len(idx), part.max() + 2))
        design[:, 0], design[np.arange(len(idx)), part + 1] = x[idx], 1
        b, a = np.linalg.lstsq(design, y[idx], rcond=None)[0][:2]
    else:  # under two windows a stretch: the nominal rate, moved down to the earliest read
        b, a = 1e9 / rate, r.min()
    return Envelope(int(t[0]), int(f[0]), float(a), float(b))


def _flagged(s, r, side_s, edge_s, threshold_ns):
    """Each stretch of whole seconds (from `edge_s` in to `edge_s` before the end) where the median residual over the
    `side_s` seconds after differs from the `side_s` seconds before by `threshold_ns` or more: (middle, difference)."""
    marks = np.arange(s[0] + edge_s, s[-1] - edge_s, 1.0)
    i, lo, hi = (np.searchsorted(s, m) for m in (marks, marks - side_s, marks + side_s))
    d = np.array([np.median(r[b:c]) - np.median(r[a:b]) for a, b, c in zip(lo, i, hi)])
    big = np.r_[False, np.abs(d) >= threshold_ns, False]
    edges = np.flatnonzero(np.diff(big.astype(np.int8)))
    out = []
    for k, j in zip(edges[::2], edges[1::2]):  # marks k..j-1; a step sits mid-plateau (it spans +/- side_s / 2)
        m = (k + j - 1) // 2
        out.append((float(marks[m]), float(d[m])))
    return out


def loss_steps(f, t, rate, side_s=STEP_SIDE_S, edge_s=STEP_EDGE_S, threshold_ns=STEP_NS):
    """Lost audio: permanent steps of the read times against the frame count. A dropped 10 ms packet is a ~10 ms step
    that never comes back, while a burst of late reads (load) recovers, so this compares medians over 30 s either
    side (not 2 s windows: a false step under load in the research). The line is refitted with a break at each step
    found until the steps stop changing, so a step can't tilt it into false ones near the ends.
    Returns ([(seconds of audio since the first chunk, step ns)], the envelope line)."""
    s, steps = (f - f[0]) / rate, []
    for _ in range(4):
        line = envelope(f, t, rate, breaks=[f[0] + round(a * rate) for a, _ in steps])
        found = _flagged(s, (t - line.at(f)).astype(float), side_s, edge_s, threshold_ns)
        if [round(a) for a, _ in found] == [round(a) for a, _ in steps]:
            break
        steps = found
    return found, line


def silent_runs(wav_path, min_s=STALL_S, max_abs=DITHER_LSB, block_frames=1 << 20):
    """(start s, length s) of every run of digital silence at least `min_s` long: every sample of every channel within
    +/-`max_abs`. When the player stops sending (a stall, a pause) only the keepalive's zeros reach the mix; PortAudio
    dithers its float-to-16-bit conversion, so those exact zeros arrive as 0 and +/-1 (PyAudio has no flag to turn
    dither off). Real sound, even room tone between words, goes past 1 LSB within a fraction of a second."""
    with wave.open(str(wav_path)) as w:
        rate, ch = w.getframerate(), w.getnchannels()
        need, runs, pos, open_at = round(min_s * rate), [], 0, None
        while len(x := np.frombuffer(w.readframes(block_frames), np.int16)):
            z = (np.abs(x.reshape(-1, ch).astype(np.int32)) <= max_abs).all(1)
            n = len(z)
            if open_at is not None and not z[0]:  # a run that reached the end of the last block ended there
                runs.append((open_at, pos))
                open_at = None
            d = np.diff(np.r_[0, z.astype(np.int8), 0])
            for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
                start = open_at if a == 0 and open_at is not None else pos + int(a)
                if b == n:
                    open_at = start
                else:
                    runs.append((start, pos + int(b)))
                    open_at = None
            pos += n
        if open_at is not None:
            runs.append((open_at, pos))
    return [(a / rate, (b - a) / rate) for a, b in runs if b - a >= need]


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


def segments_of(wav_path):
    """The recording's segment files in order: the file itself, then <stem>.seg2.wav, ... (after device errors)."""
    wav = Path(wav_path)
    pat = re.compile(rf"{re.escape(wav.stem)}\.seg(\d+){re.escape(wav.suffix)}")
    more = {int(m.group(1)): p for p in wav.parent.glob(f"{wav.stem}.seg*{wav.suffix}") if (m := pat.fullmatch(p.name))}
    return [wav] + [more[k] for k in sorted(more)]


def check(wav_path, video_seconds=None):
    """Gate 1's audio checks and Gate R's recorder checks on a recording and all its segments, plus Gate R's clock
    checks (clock.report) when NIST sample files sit next to it."""
    wav_path = Path(wav_path)
    segs, per = segments_of(wav_path), []
    for seg in segs:
        with wave.open(str(seg)) as w:
            rate = w.getframerate()
        log = _clock_log(seg.with_suffix(".clock.csv"))
        f, t = _elapsed(log)
        steps, line = loss_steps(f, t, rate)
        db, peak = levels(seg)  # one pass over the file for every level-based check
        loud = np.flatnonzero(db > SILENCE_DBFS)
        span = (loud[0] * WINDOW_S, (loud[-1] + 1) * WINDOW_S) if len(loud) else None
        per.append(dict(seg=seg, rate=rate, f=f, t=t, line=line, loud=loud, peak=peak,
                        drift=(f - f[0]) / rate - (t - t[0]) / 1e9, steps=steps,
                        stalls=[z for z in silent_runs(seg) if span and span[0] <= z[0] and z[0] + z[1] <= span[1]],
                        wall_step=_wall_step(log)))
    drift = np.concatenate([p["drift"] for p in per])
    first = per[0]
    result = {"max_abs_drift_s": float(np.abs(drift).max()), "drift_ok": bool(np.abs(drift).max() <= MAX_DRIFT_S),
              "drift_range_s": round(max(float(p["drift"].max() - p["drift"].min()) for p in per), 4),
              "wall_clock_step_s": max((p["wall_step"] for p in per if p["wall_step"] is not None), default=None),
              "peak_dbfs": round(_dbfs(max(p["peak"] for p in per)), 1),
              "longest_pause_s": max((round(float(np.diff(p["loud"]).max() - 1) * WINDOW_S, 1)
                                      for p in per if len(p["loud"]) > 1), default=0.0),
              "lost_audio_ok": not any(p["steps"] for p in per),
              "loss_steps": [{"segment": p["seg"].name, "at_s": round(a, 1), "step_ms": round(d / 1e6, 1)}
                             for p in per for a, d in p["steps"]],
              "stalls_ok": not any(p["stalls"] for p in per),
              "stalls": [{"segment": p["seg"].name, "at_s": round(a, 2), "length_s": round(n, 2)}
                         for p in per for a, n in p["stalls"]],
              "segments": len(segs),  # the rate means little over under a minute (two 10 s windows)
              "audio_vs_clock_ppm": round(first["line"].ppm(first["rate"]), 2)
              if (first["f"][-1] - first["f"][0]) >= 60 * first["rate"] else None}
    if len(segs) > 1:  # audio missing between segments: the next one's first frame minus the last one's end
        result["segment_gaps_s"] = [round((float(b["line"].at(0)) - float(a["line"].at(a["f"][-1]))) / 1e9, 3)
                                    for a, b in zip(per, per[1:])]
    if video_seconds is not None:
        trimmed = _trimmed(first["loud"])
        result.update(trimmed_s=round(float(trimmed), 1),
                      duration_ok=bool(len(segs) == 1 and abs(trimmed - video_seconds) <= 2))
    if clock.sample_files(wav_path) and first["t"].size and per[-1]["t"].size:
        rep = clock.report(wav_path, (int(first["t"][0]), int(per[-1]["t"][-1])))
        result["clock"] = rep
        if "line" in rep:  # frame 0 of the WAV in UTC, through QPC (when Python got it; render offset not removed)
            frame0 = clock.Line(**rep["line"]).utc_ns(round(float(first["line"].at(0))))
            result.update(frame0_utc_ns=frame0, frame0_utc=clock.utc_iso(frame0))
    return result


def log_capture(date, out, segments, partial=False):
    """MANIFEST entries for a raw capture: every segment's WAV (seconds) and clock log (rows), plus the events and
    during-sample files and the NIST server file (sha256, bytes)."""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    flag = {"partial": "recording stopped by an error"} if partial else {}
    for wav, log, device in segments:
        with wave.open(str(wav)) as w:
            seconds = round(w.getnframes() / w.getframerate(), 3)
        with open(log) as f:
            rows = sum(1 for _ in f) - 1
        for path, extra in ((wav, {"seconds": seconds}), (log, {"rows": rows})):
            fetch.record(date, path.name, sha256=fetch.sha256(path), bytes=path.stat().st_size,
                         source=f"WASAPI loopback of the federalreserve.gov player ({device})",
                         fetched_utc=now, **extra, **flag)
    out = Path(out)
    clock.log_files(date, [out.with_suffix(".events.csv"), out.with_suffix(".ntp_during.csv"),
                           clock.server_file(out.parent)], "record.py: events and SNTP samples during the recording")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", default=config.DATE, help="event date YYYY-MM-DD: output goes to data/raw/<date>/audio.wav")
    ap.add_argument("--out", help="a test recording path instead (not logged in MANIFEST.json)")
    ap.add_argument("--seconds", type=float)
    ap.add_argument("--check", metavar="WAV", help="run the Gate 1 / Gate R checks on an existing recording")
    ap.add_argument("--video-seconds", type=float, help="the video's length, for the duration check (replays only)")
    args = ap.parse_args()
    if args.check:
        print(json.dumps(check(args.check, args.video_seconds), indent=2))
        return
    out = Path(args.out) if args.out else fetch.raw_dir(args.date) / "audio.wav"
    try:
        segments = record(out, args.seconds)
    except BaseException:  # log whatever was captured before re-raising, so the write-once files aren't orphaned
        segs = [(p, p.with_suffix(".clock.csv"), "unknown") for p in segments_of(out)
                if p.exists() and p.with_suffix(".clock.csv").exists()]
        if not args.out and segs:
            log_capture(args.date, out, segs, partial=True)
        raise
    if not args.out:  # log the raw capture before any check, so a failing check can't leave it unrecorded
        log_capture(args.date, out, segments)
    print(json.dumps(check(out, args.video_seconds), indent=2))


if __name__ == "__main__":
    main()
