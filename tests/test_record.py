"""Gate 1b checks on synthetic recordings (no audio hardware needed)."""
import threading
import time
import wave

import numpy as np
import pytest

import record

pytestmark = pytest.mark.usefixtures("no_network")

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
    db_one, peak_one = record.levels(tmp_path / "x.wav", block_frames=10**8)
    for block in (7 * 4800, 4801, 1000):  # whole windows per block, then windows straddling the blocks
        db_many, peak_many = record.levels(tmp_path / "x.wav", block_frames=block)
        assert len(db_one) == 30 and np.array_equal(db_one, db_many) and peak_one == peak_many, block


def test_check_reads_each_wav_once(tmp_path, monkeypatch):
    """Review 2026-10-18: levels() and silent_runs() each read the whole file (about 1 GB on Oct 28)."""
    write_wav(tmp_path / "x.wav", np.concatenate([noise(2), dither(0.4), noise(2)]))
    steady_log(tmp_path / "x.clock.csv", 4.4)
    scans, real = [], record.scan
    monkeypatch.setattr(record, "scan", lambda path, *a, **kw: scans.append(path) or real(path, *a, **kw))
    for name in ("levels", "silent_runs"):
        monkeypatch.setattr(record, name, lambda *a, **kw: pytest.fail("a second pass over the WAV"))
    assert record.check(tmp_path / "x.wav")["stalls"] == [{"segment": "x.wav", "at_s": 2.0, "length_s": 0.4}]
    assert scans == [tmp_path / "x.wav"]


def test_check_reports_both(tmp_path):
    write_wav(tmp_path / "x.wav", np.full(5 * RATE, 3000))
    write_log(tmp_path / "x.clock.csv", [(i * 10**9, (i + 1) * RATE) for i in range(5)])
    r = record.check(tmp_path / "x.wav", video_seconds=5)
    assert r["drift_ok"] and r["duration_ok"], r


# ---- Gate R (2026-10-16): the QPC fit, lost audio, stalls, segments and the recorder loop, all without hardware ----

T0 = 5 * 10**12  # QPC ns at the first packet (about 83 min of uptime)


def reads(seconds, ppm=0.0, late_ms=10.0, seed=0, losses=(), stalls=()):
    """Read-return times of record.py's 1024-frame reads: frame n is ready when its 10 ms WASAPI packet lands (an
    audio clock `ppm` fast against QPC), and a read returns up to `late_ms` after that (uniform). In a stall
    (start s, length s) the reads due then queue up and return together at its end; a loss (at s, ms) delays every
    later read for good: those frames never arrive."""
    rng = np.random.default_rng(seed)
    f = np.arange(1, int(seconds * RATE / 1024) + 1, dtype=np.int64) * 1024
    t = np.ceil(f / 480) * 1e7 / (1 + ppm * 1e-6) + rng.uniform(0, late_ms * 1e6, len(f))
    for s, n in stalls:
        due = (t >= s * 1e9) & (t < (s + n) * 1e9)
        t[due] = (s + n) * 1e9 + np.arange(due.sum()) * 1e4
    for s, ms in losses:
        t[t >= s * 1e9] += ms * 1e6
    return f, T0 + np.round(np.maximum.accumulate(t)).astype(np.int64)


def test_the_envelope_runs_along_the_earliest_reads():
    f, t = reads(600, ppm=5, stalls=[(100, 0.3), (400, 0.25)])
    env = record.envelope(f, t, RATE)
    assert abs(float(env.at(0)) - T0) < 1e6  # frame 0 within 1 ms of when the audio clock started
    assert abs(env.ppm(RATE) - 5) < 0.5
    b, a = np.polyfit(f - f[0], t - t[0], 1)  # plain least squares sits late by the packet + read delay
    assert t[0] + a - b * f[0] - T0 > 7e6
    f, t = reads(5)  # under two 10 s windows: the nominal rate through the earliest read
    assert abs(float(record.envelope(f, t, RATE).at(0)) - T0) < 1e6


def test_a_lost_packet_is_a_permanent_step():
    f, t = reads(4200, losses=[(1800, 10)])  # 70 minutes, one 10 ms packet lost at 30 min
    (at, step), = record.loss_steps(f, t, RATE)[0]
    assert abs(at - 1800) <= 3 and abs(step - 10e6) < 1e6  # located to a few seconds, sized to under 1 ms
    f, t = reads(4200, seed=1, losses=[(1000, 7.5), (2000, 10), (3000, -6)])  # partial-packet losses, a gain
    assert [round(a / 100) for a, _ in record.loss_steps(f, t, RATE)[0]] == [10, 20, 30]
    f, t = reads(600, losses=[(5, 10)])  # 5 s in: past the 3 s edge
    assert len(record.loss_steps(f, t, RATE)[0]) == 1


def test_the_step_floor_is_5_ms():
    f, t = reads(1200, losses=[(600, 4)])
    assert record.loss_steps(f, t, RATE)[0] == []  # under the floor (4.1 ms losses were seen in the research)
    f, t = reads(1200, losses=[(600, 5.5)])
    assert len(record.loss_steps(f, t, RATE)[0]) == 1


def test_late_reads_that_catch_up_are_not_lost_audio():
    rng = np.random.default_rng(7)
    # under the 171 ms buffer nothing is lost: stalls up to 0.16 s, 40 short ones, reads up to 14 ms late, 70 minutes
    stalls = [(s, 0.05) for s in rng.uniform(10, 4190, 40)] + [(600, 0.16), (1200, 0.15), (2400, 0.12)]
    f, t = reads(4200, late_ms=14, stalls=stalls)
    assert record.loss_steps(f, t, RATE)[0] == []
    drift = (f - f[0]) / RATE - (t - t[0]) / 1e9
    assert np.abs(drift).max() < record.MAX_DRIFT_S


def noise(seconds, seed=0, level=3000):
    return np.random.default_rng(seed).integers(-level, level, int(seconds * RATE))


def dither(seconds, seed=1):  # what the keepalive's zeros look like after PortAudio's dither
    return np.random.default_rng(seed).choice([-1, 0, 0, 1], int(seconds * RATE))


def test_silent_runs_are_digital_silence_of_at_least_0_2_s(tmp_path):
    parts = [noise(1), dither(0.25), noise(1), dither(0.15), noise(1), np.zeros(int(0.3 * RATE)), noise(1),
             np.random.default_rng(2).choice([-2, 2], int(0.3 * RATE)), noise(1)]
    write_wav(tmp_path / "s.wav", np.concatenate(parts))
    runs = record.silent_runs(tmp_path / "s.wav")
    assert [(round(a, 2), round(n, 2)) for a, n in runs] == [(1.0, 0.25), (3.4, 0.3)]  # not 0.15 s, not +/-2
    assert record.silent_runs(tmp_path / "s.wav", block_frames=4801) == runs  # runs across block boundaries
    assert record.silent_runs(tmp_path / "s.wav", block_frames=60000) == runs  # the 0.25 s run ends on a block end


def test_a_silent_run_counts_in_one_channel_only_if_both_are_silent(tmp_path):
    left, right = np.concatenate([noise(1), dither(0.5), noise(1)]), noise(2.5, seed=3)
    with wave.open(str(tmp_path / "c.wav"), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(np.stack([left, right], 1).astype(np.int16).tobytes())
    assert record.silent_runs(tmp_path / "c.wav") == []


def steady_log(path, seconds, t0=T0, f0=0):
    f, t = reads(seconds)
    write_log(path, [(10**18 + int(q), int(n) + f0, int(q) - T0 + t0) for n, q in zip(f, t)])
    return f, t - T0 + t0


def test_check_reports_stalls_inside_speech_only(tmp_path):
    # lead-in, a stall, and a tail that starts mid-window (so it touches the last loud 100 ms window, as on Sep 16)
    samples = np.concatenate([dither(3), noise(2), dither(0.4), noise(2.05), dither(3)])
    write_wav(tmp_path / "x.wav", samples)
    steady_log(tmp_path / "x.clock.csv", len(samples) / RATE)
    r = record.check(tmp_path / "x.wav")
    assert r["stalls_ok"] is False and r["stalls"] == [{"segment": "x.wav", "at_s": 5.0, "length_s": 0.4}]
    assert r["lost_audio_ok"] is True and r["segments"] == 1 and r["audio_vs_clock_ppm"] is None


def test_check_reports_lost_audio(tmp_path):
    write_wav(tmp_path / "x.wav", noise(130))
    f, t = reads(130, losses=[(60, 20)])
    write_log(tmp_path / "x.clock.csv", [(10**18 + int(q), int(n), int(q)) for n, q in zip(f, t)])
    r = record.check(tmp_path / "x.wav")
    assert r["lost_audio_ok"] is False and r["drift_ok"] is True  # 20 ms lost: far inside Gate 1's 0.25 s
    assert len(r["loss_steps"]) == 1 and abs(r["loss_steps"][0]["step_ms"] - 20) < 1.5
    assert abs(r["audio_vs_clock_ppm"]) < 200  # reported for a recording over a minute


def test_a_slewing_wall_clock_log_is_not_lost_audio(tmp_path):
    """Review 2026-10-18: an old two-column log is timed by Windows' wall clock, which W32Time slews (150-220 ppm on
    Oct 6); against the nominal rate, 200 ppm reads as a 6 ms step every 30 s."""
    write_wav(tmp_path / "x.wav", noise(1))  # the step test reads only the log
    for seed, losses in ((0, ()), (1, [(65, 20)]), (2, [(5, 10), (70, 20)])):
        f, t = reads(130, seed=seed, losses=losses)
        wall = 10**18 + np.round((t - T0) * (1 + 200e-6)).astype(np.int64)  # a wall clock running 200 ppm fast
        write_log(tmp_path / "x.clock.csv", [(int(w), int(n)) for n, w in zip(f, wall)])
        steps = record.check(tmp_path / "x.wav")["loss_steps"]
        assert len(steps) == len(losses), steps
        assert all(abs(s["at_s"] - a) <= 2 and abs(s["step_ms"] - ms) < 1.5 for s, (a, ms) in zip(steps, losses)), steps
    # the slew, despite two losses, to well under the 5 ms floor over 30 s (window minima jitter by ~0.2 ms)
    assert abs(record.median_rate(f, wall, RATE) / (1e9 / RATE) - 1 - 200e-6) < 50e-6
    f, t = reads(15)
    assert record.median_rate(f, t, RATE) == 1e9 / RATE  # two windows: the nominal rate


def test_check_covers_every_segment(tmp_path):
    write_wav(tmp_path / "a.wav", noise(20))
    steady_log(tmp_path / "a.clock.csv", 20)
    write_wav(tmp_path / "a.seg2.wav", np.concatenate([noise(5), dither(0.5), noise(5)]))
    steady_log(tmp_path / "a.seg2.clock.csv", 10.5, t0=T0 + 21_500_000_000)  # starts 1.5 s after a ends
    for name in ("a.seg10.wav", "b.seg2.wav", "a.seg2x.wav"):  # not this recording's next segment
        (tmp_path / name).touch()
    assert [p.name for p in record.segments_of(tmp_path / "a.wav")] == ["a.wav", "a.seg2.wav", "a.seg10.wav"]
    (tmp_path / "a.seg10.wav").unlink()
    r = record.check(tmp_path / "a.wav", video_seconds=20)  # the first segment alone matches: still not ok
    assert r["segments"] == 2 and r["stalls"] == [{"segment": "a.seg2.wav", "at_s": 5.0, "length_s": 0.5}]
    assert 1.4 < r["segment_gaps_s"][0] < 1.6 and r["duration_ok"] is False


def test_check_adds_gate_r_clock_checks_and_frame_0_in_utc(tmp_path):
    import clock

    write_wav(tmp_path / "x.wav", noise(20))
    f, t = steady_log(tmp_path / "x.clock.csv", 20)
    utc0 = 1_792_000_000 * 10**9  # UTC = QPC + (utc0 - T0): QPC and UTC tick together here

    def rows(phase, qs):
        return [dict.fromkeys(clock.COLUMNS, "") | {"phase": phase, "server_ip": "a", "qpc_mid_ns": q,
                "utc_mid_ns": q - T0 + utc0, "delay_ns": 60 * 10**6, "offset_nist_minus_laptop_ns": 10**7}
                for q in qs]

    for phase, qs in (("before", [T0 - 60 * 10**9, T0 - 44 * 10**9]), ("after", [T0 + 30 * 10**9])):
        fh, w = clock._open_rows(tmp_path / f"x.ntp_{phase}.csv")
        with fh:
            for row in rows(phase, qs):
                w.writerow(row)
    r = record.check(tmp_path / "x.wav")
    assert r["clock"]["fit_ok"] and r["clock"]["brackets_ok"] and r["clock"]["during_ok"]
    assert abs(r["frame0_utc_ns"]["x.wav"] - utc0) < 10**6
    assert r["frame0_utc"] in ({"x.wav": "2026-10-14T17:46:39.999Z"}, {"x.wav": "2026-10-14T17:46:40.000Z"})

    # review 2026-10-18: when the first segment read nothing, frame 0 is the next one's, under its own name
    for p in list(tmp_path.glob("x.*")):  # x.wav and its log become y.seg2.*, the NIST files y.*
        p.rename(p.with_name(p.name.replace("x.", "y.seg2.", 1) if "clock" in p.name or p.suffix == ".wav"
                             else p.name.replace("x.", "y.", 1)))
    write_wav(tmp_path / "y.wav", np.zeros(0))
    (tmp_path / "y.clock.csv").write_text("time_ns,cumulative_frames,mono_ns\n")
    r = record.check(tmp_path / "y.wav", video_seconds=20)
    assert r["empty_segments"] == ["y.wav"] and set(r["frame0_utc"]) == {"y.seg2.wav"}
    assert abs(r["frame0_utc_ns"]["y.seg2.wav"] - utc0) < 10**6 and r["clock"]["fit_ok"]
    assert r["trimmed_s"] == {"y.seg2.wav": 20.0} and r["duration_ok"] is False  # two segments: never ok


# A stand-in for the pyaudiowpatch module: the speakers and their loopback twin, scripted reads, plus headphones
# that become the default output after the first PyAudio (plugged in mid-recording: the reopen must ignore them).
SPEAKER = {"index": 8, "name": "Speakers (Realtek(R) Audio)", "maxOutputChannels": 2, "maxInputChannels": 0,
           "defaultSampleRate": 48000.0, "isLoopbackDevice": False}
LOOPBACK = {"index": 10, "name": "Speakers (Realtek(R) Audio) [Loopback]", "maxOutputChannels": 0,
            "maxInputChannels": 2, "defaultSampleRate": 48000.0, "isLoopbackDevice": True}
HEADPHONES = {"index": 7, "name": "Headphones (Realtek(R) Audio)", "maxOutputChannels": 2, "maxInputChannels": 0,
              "defaultSampleRate": 48000.0, "isLoopbackDevice": False}


class FakePA:
    paInt16, paWASAPI, paContinue = 8, 13, 0

    def __init__(self, segments, missing=0, open_error=None, read_s=0.0, keepalive_stop=None, watchdog_stop_s=0.0):
        """segments: per loopback opened, (reads, what ends them: an exception instance, a Hang, or None to read
        forever). missing: how many PyAudio instances, after the first, can't find the speaker (a device that's
        gone). read_s: how long each read takes. keepalive_stop: raised (once) by the first keepalive's
        stop_stream(), e.g. a second Ctrl+C landing during the teardown. watchdog_stop_s: how long the watchdog's
        stop_stream() takes to return (a wedged device), after it has freed the hung read."""
        self.segments, self.missing, self.open_error, self.read_s = list(segments), missing, open_error, read_s
        self.keepalive_stop, self.watchdog_stop_s = keepalive_stop, watchdog_stop_s
        self.alive = self.max_alive = self.instances = 0
        self.opens, self.streams, self.log = [], [], []
        self.overlap = False  # two threads were inside one stream's stop_stream() or close() at once

    def PyAudio(self):
        return FakePyAudio(self)


class FakePyAudio:
    def __init__(self, pa):
        self.pa = pa
        pa.instances += 1
        pa.alive += 1
        pa.max_alive = max(pa.max_alive, pa.alive)
        self.gone = pa.instances > 1 and pa.missing > 0
        if self.gone:
            pa.missing -= 1

    def get_default_wasapi_device(self, d_out=False):
        return dict(SPEAKER if self.pa.instances == 1 else HEADPHONES)

    def get_device_info_generator_by_host_api(self, *, host_api_type=None):
        assert host_api_type == FakePA.paWASAPI
        yield from ([dict(HEADPHONES)] if self.gone else [dict(HEADPHONES), dict(SPEAKER), dict(LOOPBACK)])

    def get_wasapi_loopback_analogue_by_dict(self, info):
        assert info["name"] == SPEAKER["name"]
        return dict(LOOPBACK)

    def open(self, **kw):
        self.pa.opens.append(kw)
        if kw.get("input") and self.pa.open_error:
            raise self.pa.open_error
        s = FakeStream(self.pa, kw)
        self.pa.streams.append(s)
        return s

    def terminate(self):
        self.pa.alive -= 1
        self.pa.log.append("terminate")


class Hang:
    """A read that blocks (no data: say the keepalive died) until another thread calls stop_stream(); then it raises,
    or returns once and raises after that (reading a stopped stream). It gives up after 5 s, so a watchdog that never
    fires fails the test instead of hanging it."""

    def __init__(self, raises=True):
        self.raises = raises


class FakeStream:
    def __init__(self, pa, kw):
        self.pa, self.kw, self.n, self.failed = pa, kw, 0, False
        if kw.get("input") and not pa.segments:  # an assertion, so the recorder can't take it for a missing device
            raise AssertionError("the recorder opened a segment the test didn't plan")
        self.plan = pa.segments.pop(0) if kw.get("input") else None
        self.unblocked, self.returned, self.busy = threading.Event(), False, 0

    def read(self, frames, exception_on_overflow=True):
        reads, end = self.plan
        if self.n >= reads and isinstance(end, Hang):
            if not self.unblocked.wait(5):
                raise AssertionError("the watchdog never stopped the hung read")
            if end.raises or self.returned:
                self.failed = True
                raise OSError("[Errno -9983] Stream is stopped")
            self.returned = True
        elif self.n >= reads and end is not None:
            self.failed = not isinstance(end, KeyboardInterrupt)  # PyAudio closes the stream after an error
            raise end
        time.sleep(self.pa.read_s)
        self.n += 1
        return np.full(frames * 2, 1000 + self.n, np.int16).tobytes()

    def _enter(self):
        self.pa.overlap |= self.busy > 0
        self.busy += 1

    def stop_stream(self):
        self._enter()
        try:
            self.pa.log.append("stop")
            self.unblocked.set()
            if threading.current_thread().name == "read-watchdog":
                time.sleep(self.pa.watchdog_stop_s)
            if self.kw.get("output") and self.pa.keepalive_stop is not None:
                e, self.pa.keepalive_stop = self.pa.keepalive_stop, None
                raise e
            if self.failed:
                raise OSError("Stream not open")
        finally:
            self.busy -= 1

    def close(self):
        self._enter()
        self.pa.log.append("close")
        self.busy -= 1


class FakeLogger:
    made = []

    def __init__(self, path, folder):
        self.path, self.folder, self.stopped = path, folder, False
        path.write_text("header\n")
        FakeLogger.made.append(self)

    def start(self):
        return self

    def stop(self):
        self.stopped = True


@pytest.fixture
def fake_logger(monkeypatch):
    import clock

    FakeLogger.made = []
    monkeypatch.setattr(clock, "NtpLogger", FakeLogger)
    monkeypatch.setattr(record, "REOPEN_WAIT_S", 0)
    return FakeLogger


def events(path):
    return [line.split(",", 3)[2:] for line in path.with_suffix(".events.csv").read_text().splitlines()[1:]]


def frames_of(path):
    with wave.open(str(path)) as w:
        return w.getnframes(), w.getnchannels(), w.getframerate()


def test_record_opens_a_4096_frame_loopback_and_stops_on_ctrl_c(tmp_path, fake_logger, monkeypatch):
    pa = FakePA([(7, KeyboardInterrupt())])
    precise = record.clock.precise_time_ns
    monkeypatch.setattr(record.clock, "precise_time_ns", lambda: precise() + 10**15)  # the wall column's source
    segs = record.record(tmp_path / "r.wav", pa=pa, boost=False)
    assert segs == [(tmp_path / "r.wav", tmp_path / "r.clock.csv", LOOPBACK["name"])]
    keep, loop = pa.opens
    assert keep["output"] and keep["output_device_index"] == 8 and keep["frames_per_buffer"] == 1024
    assert loop["input"] and loop["input_device_index"] == 10 and loop["frames_per_buffer"] == 4096
    assert frames_of(tmp_path / "r.wav") == (7 * 1024, 2, 48000)
    log = record._clock_log(tmp_path / "r.clock.csv")
    assert list(log[:, 1]) == [1024 * k for k in range(1, 8)] and np.all(np.diff(log[:, 2]) >= 0)
    assert abs(log[0, 0] - precise() - 10**15) < 60 * 10**9  # GetSystemTimePreciseAsFileTime, not time.time_ns
    assert pa.log == ["stop", "close", "stop", "close", "terminate"] and pa.alive == 0
    assert [e[0] for e in events(tmp_path / "r.wav")] == ["start", "segment", "stop"]
    assert events(tmp_path / "r.wav")[-1] == ["stop", "stopped"]
    assert fake_logger.made[0].path == tmp_path / "r.ntp_during.csv" and fake_logger.made[0].stopped


def test_a_device_error_continues_into_a_new_segment(tmp_path, fake_logger):
    pa = FakePA([(5, OSError("[Errno -9999] Unanticipated host error")), (3, KeyboardInterrupt())], missing=2)
    segs = record.record(tmp_path / "r.wav", pa=pa, boost=False)
    assert [s[0].name for s in segs] == ["r.wav", "r.seg2.wav"]
    assert frames_of(tmp_path / "r.wav")[0] == 5 * 1024 and frames_of(tmp_path / "r.seg2.wav")[0] == 3 * 1024
    assert (tmp_path / "r.seg2.clock.csv").exists()
    assert pa.max_alive == 1  # every PyAudio terminated before the next: a fresh one re-scans the devices
    assert pa.instances == 4 and pa.alive == 0  # the first, two that couldn't find the speaker, then the reopen
    kinds = [e[0] for e in events(tmp_path / "r.wav")]
    # the failed stream's 'Stream not open' is logged, not raised; headphones that became the default are ignored
    assert kinds == ["start", "segment", "device_error", "close_error", "reopen_failed", "reopen_failed", "segment",
                     "stop"]
    assert [kw.get("input_device_index", kw.get("output_device_index")) for kw in pa.opens] == [8, 10, 8, 10]
    assert "Unanticipated host error" in dict(events(tmp_path / "r.wav"))["device_error"]


def test_a_segment_file_that_cant_be_made_leaves_no_orphan_log(tmp_path, fake_logger, monkeypatch):
    """Review 2026-10-18: a WAV that couldn't be created left its clock log behind, and every retry then refused
    the log: a reopen loop for the rest of the press conference (and, for the first segment, a blocked rerun)."""
    import builtins
    from pathlib import Path

    fails = {"r.seg2.wav": 1, "f.wav": 1}

    def flaky_open(path, mode="r", *a, **kw):
        if mode == "xb" and fails.get(Path(path).name):
            fails[Path(path).name] -= 1
            raise PermissionError(13, "Access is denied", str(path))
        return builtins.open(path, mode, *a, **kw)

    monkeypatch.setattr(record, "open", flaky_open, raising=False)
    pa = FakePA([(5, OSError("unplugged")), (0, None), (3, KeyboardInterrupt())])  # (0, None): the failed attempt
    segs = record.record(tmp_path / "r.wav", seconds=5, pa=pa, boost=False)
    assert [s[0].name for s in segs] == ["r.wav", "r.seg2.wav"] and frames_of(tmp_path / "r.seg2.wav")[0] == 3 * 1024
    assert "Access is denied" in dict(events(tmp_path / "r.wav"))["reopen_failed"]
    with pytest.raises(PermissionError):  # the first segment's: raised, and nothing left behind to block a rerun
        record.record(tmp_path / "f.wav", pa=FakePA([(0, None)]), boost=False)
    assert list(tmp_path.glob("f.*")) == []


def test_a_failed_first_open_raises_its_own_error_and_leaves_nothing(tmp_path, fake_logger):
    pa = FakePA([], open_error=OSError("[Errno -9996] Invalid device"))
    with pytest.raises(OSError, match="Invalid device"):  # at once, not retried (seconds: a bound if it were)
        record.record(tmp_path / "r.wav", seconds=1, pa=pa, boost=False)
    assert list(tmp_path.iterdir()) == [] and pa.alive == 0  # so the same command can simply be run again


def test_stop_errors_never_hide_the_real_error(tmp_path, fake_logger):
    """Code review of the research (A19): 'Stream not open' from stop_stream() used to replace the real error and
    skip terminate()."""
    pa = FakePA([(4, RuntimeError("the real problem"))])
    with pytest.raises(RuntimeError, match="the real problem"):
        record.record(tmp_path / "r.wav", pa=pa, boost=False)
    assert pa.alive == 0 and "terminate" in pa.log
    assert frames_of(tmp_path / "r.wav")[0] == 4 * 1024  # the WAV was closed properly: its header is right
    assert fake_logger.made[0].stopped


def test_a_bug_while_reopening_is_raised_not_retried(tmp_path, fake_logger, monkeypatch):
    """KeyError and IndexError are LookupErrors too: retrying them as a missing device would loop forever."""
    pa = FakePA([(3, OSError("unplugged"))])
    real = record._devices
    calls = []

    def devices(p, pa_, name=None):
        calls.append(name)
        if name is not None:
            raise KeyError("maxInputChannels")
        return real(p, pa_, name)

    monkeypatch.setattr(record, "_devices", devices)
    with pytest.raises(KeyError):  # at once (seconds: a bound, so retrying it would end the test, not hang it)
        record.record(tmp_path / "r.wav", seconds=2, pa=pa, boost=False)
    assert calls == [None, SPEAKER["name"]]  # one reopen attempt, then the bug surfaces


def test_a_second_ctrl_c_in_the_teardown_keeps_the_recording(tmp_path, fake_logger):
    """Review 2026-10-16 (recorder-1): a KeyboardInterrupt inside the teardown skipped terminate() and lost the
    segment, and the 'nothing recorded' cleanup then deleted a full recording's events and NIST samples."""
    pa = FakePA([(500, KeyboardInterrupt())], keepalive_stop=KeyboardInterrupt())
    segs = record.record(tmp_path / "r.wav", pa=pa, boost=False)
    assert [s[0].name for s in segs] == ["r.wav"] and frames_of(tmp_path / "r.wav")[0] == 500 * 1024
    assert (tmp_path / "r.events.csv").exists() and (tmp_path / "r.ntp_during.csv").exists()
    assert pa.log[-1] == "terminate" and pa.alive == 0  # every step still ran


def test_an_error_mid_segment_keeps_its_files_and_is_not_retried(tmp_path, fake_logger, monkeypatch):
    pa = FakePA([(4, RuntimeError("the real problem"))])
    with pytest.raises(RuntimeError):
        record.record(tmp_path / "r.wav", pa=pa, boost=False)
    assert (tmp_path / "r.events.csv").exists() and (tmp_path / "r.ntp_during.csv").exists()
    calls = []
    real = wave.Wave_write.writeframes

    def full_disk(self, data):
        calls.append(1)
        if len(calls) > 3:
            raise OSError(28, "No space left on device")
        real(self, data)

    monkeypatch.setattr(wave.Wave_write, "writeframes", full_disk)
    pa = FakePA([(10, OSError("unplugged")), (10, KeyboardInterrupt())])
    with pytest.raises(OSError, match="No space"):  # not taken for a device that's gone, so not retried forever
        record.record(tmp_path / "d.wav", seconds=2, pa=pa, boost=False)
    assert (tmp_path / "d.events.csv").exists() and pa.instances == 1


def test_record_refuses_any_existing_file_before_starting(tmp_path, fake_logger):
    for name in ("r.events.csv", "r.ntp_during.csv", "r.seg2.wav", "r.clock.csv", "r.seg2.clock.csv"):
        (tmp_path / name).touch()
        with pytest.raises(FileExistsError, match=name):
            record.record(tmp_path / "r.wav", pa=FakePA([]), boost=False)
        (tmp_path / name).unlink()
    assert fake_logger.made == []


def test_record_stops_when_time_is_up(tmp_path, fake_logger):
    segs = record.record(tmp_path / "r.wav", seconds=0.2, pa=FakePA([(10**9, None)]), boost=False)
    assert len(segs) == 1 and frames_of(tmp_path / "r.wav")[0] > 0
    assert events(tmp_path / "r.wav")[-1] == ["stop", "done"]


@pytest.mark.parametrize("raises", [True, False])
def test_a_hung_read_is_stopped_by_the_watchdog_and_the_recording_goes_on(tmp_path, fake_logger, monkeypatch, raises):
    """The user's decision (2026-10-16): no read for 2 s -> stop the stream from another thread -> a device error ->
    a new segment. Whether PortAudio's freed read raises or returns, the hung read's data is never written."""
    assert record.WATCHDOG_S == 2.0
    monkeypatch.setattr(record, "WATCHDOG_S", 0.3)
    monkeypatch.setattr(record, "WATCHDOG_POLL_S", 0.05)
    pa = FakePA([(6, Hang(raises)), (4, KeyboardInterrupt())])
    t0 = time.monotonic()
    segs = record.record(tmp_path / "r.wav", pa=pa, boost=False)
    assert time.monotonic() - t0 < 3  # the 0.3 s watchdog, not the fake's 5 s give-up
    assert [s[0].name for s in segs] == ["r.wav", "r.seg2.wav"]
    assert frames_of(tmp_path / "r.wav")[0] == 6 * 1024 and frames_of(tmp_path / "r.seg2.wav")[0] == 4 * 1024
    ev = events(tmp_path / "r.wav")
    kinds = [e[0] for e in ev]
    assert kinds[:3] == ["start", "segment", "watchdog"] and kinds[-2:] == ["segment", "stop"]
    gap = float(ev[2][1].split()[3])  # "no read for 0.35 s: ..."; a busy CI runner may poll late (review 2026-10-18)
    assert ev[2][1].startswith("no read for ") and 0.3 <= gap < 2
    detail = dict(ev[3:5])["device_error"]
    assert detail == ("OSError('[Errno -9983] Stream is stopped') (after the watchdog)" if raises
                      else "the watchdog stopped a hung read")
    assert pa.max_alive == 1 and pa.alive == 0


def test_the_teardown_waits_for_the_watchdog_s_stop(tmp_path, fake_logger, monkeypatch):
    """Review 2026-10-18: the teardown gave the watchdog 1.25 s, then called into the stream it was still stopping."""
    monkeypatch.setattr(record, "WATCHDOG_S", 0.3)
    monkeypatch.setattr(record, "WATCHDOG_POLL_S", 0.05)
    pa = FakePA([(3, Hang()), (2, KeyboardInterrupt())], watchdog_stop_s=1.6)  # longer than the old 1.05 s join
    segs = record.record(tmp_path / "r.wav", pa=pa, boost=False)
    assert [s[0].name for s in segs] == ["r.wav", "r.seg2.wav"] and pa.overlap is False
    assert not any(t.name == "read-watchdog" for t in threading.enumerate())


def test_the_watchdog_leaves_steady_reads_alone(tmp_path, fake_logger, monkeypatch):
    monkeypatch.setattr(record, "WATCHDOG_S", 0.5)  # 25 reads' worth: room for a busy CI runner (review 2026-10-18)
    monkeypatch.setattr(record, "WATCHDOG_POLL_S", 0.02)
    pa = FakePA([(75, KeyboardInterrupt())], read_s=0.02)  # 1.5 s of reads: a watchdog never fed would fire
    record.record(tmp_path / "r.wav", pa=pa, boost=False)
    assert "watchdog" not in [e[0] for e in events(tmp_path / "r.wav")]
    assert not any(t.name == "read-watchdog" for t in threading.enumerate())  # stopped with its segment
    assert frames_of(tmp_path / "r.wav")[0] == 75 * 1024


def test_record_logs_the_priority_it_got(tmp_path, fake_logger, monkeypatch):
    monkeypatch.setattr(record, "raise_priority", lambda: {"above_normal_priority": True})
    record.record(tmp_path / "r.wav", pa=FakePA([(2, KeyboardInterrupt())]))
    assert dict(events(tmp_path / "r.wav"))["priority"] == '"{""above_normal_priority"": true}"'


@pytest.mark.skipif(record.sys.platform != "win32", reason="Windows process settings")
def test_raise_priority_takes_effect():
    import subprocess
    import sys

    code = ("import ctypes, record; r = record.raise_priority(); k = ctypes.windll.kernel32; "
            "k.GetCurrentProcess.restype = ctypes.c_void_p; k.GetPriorityClass.argtypes = [ctypes.c_void_p]; "
            "s = (ctypes.c_ulong * 3)(1, 0, 0); "  # PROCESS_POWER_THROTTLING_STATE, read back
            "k.GetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]; "
            "ok = k.GetProcessInformation(k.GetCurrentProcess(), 4, s, 12); "
            "print(r, hex(k.GetPriorityClass(k.GetCurrentProcess())), bool(ok), list(s))")
    import os
    from pathlib import Path

    here = str(Path(record.__file__).parent)  # the record.py under test (tools/mutate.py's copy, in a mutant run)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=here,  # -c: cwd first
                         env={**os.environ, "PYTHONPATH": os.pathsep.join([here, str(record.config.ROOT)])}).stdout
    # control execution speed and timer resolution, with neither throttled
    assert out.strip() == "{'above_normal_priority': True, 'power_throttling_off': True} 0x8000 True [1, 5, 0]"


def test_rerunning_the_live_command_leaves_the_manifest_alone(tmp_path, monkeypatch, fake_logger):
    """Review 2026-10-16 (recorder-2): a rerun's write-once refusal used to relabel the good capture 'partial'."""
    import json

    import clock
    import fetch

    monkeypatch.setattr(fetch, "RAW", tmp_path)
    monkeypatch.setattr(clock, "today", lambda: "2026-10-28")
    real = record.record
    monkeypatch.setattr(record, "record", lambda out, seconds: real(out, seconds, pa=FakePA([(30, KeyboardInterrupt())]),
                                                                     boost=False))
    monkeypatch.setattr(record.sys, "argv", ["record.py", "--date", "2026-10-28"])
    record.main()
    manifest = tmp_path / "2026-10-28" / "MANIFEST.json"
    first = json.loads(manifest.read_text())
    assert "partial" not in first["audio.wav"] and "Loopback" in first["audio.wav"]["source"]
    with pytest.raises(FileExistsError):
        record.main()
    assert json.loads(manifest.read_text()) == first
    monkeypatch.setattr(record.sys, "argv", ["record.py", "--date", "2026-10-29"])  # tomorrow: a slip in a rehearsal
    with pytest.raises(SystemExit, match="in the future"):
        record.main()


def test_check_skips_segments_that_hold_no_audio(tmp_path, fake_logger):
    """Review 2026-10-16 (recorder-3): a reopen that read nothing made every later check crash."""
    pa = FakePA([(30, OSError("unplugged")), (0, OSError("still resetting")), (30, KeyboardInterrupt())])
    segs = record.record(tmp_path / "r.wav", pa=pa, boost=False)
    assert [s[0].name for s in segs] == ["r.wav", "r.seg2.wav", "r.seg3.wav"]
    r = record.check(tmp_path / "r.wav")
    assert r["segments"] == 3 and r["empty_segments"] == ["r.seg2.wav"] and len(r["segment_gaps_s"]) == 1
    record.record(tmp_path / "n.wav", pa=FakePA([(0, KeyboardInterrupt())]), boost=False)  # Ctrl+C before any read
    assert record.check(tmp_path / "n.wav") == {"segments": 1, "empty_segments": ["n.wav"],
                                                "problem": "no segment holds any audio"}


def test_silence_on_either_side_of_a_device_error_is_a_stall(tmp_path):
    """Review 2026-10-16 (recorder-4): stalls were judged by each segment's own speech span."""
    write_wav(tmp_path / "a.wav", np.concatenate([noise(20), dither(0.6)]))
    steady_log(tmp_path / "a.clock.csv", 20.6)
    write_wav(tmp_path / "a.seg2.wav", np.concatenate([dither(0.8), noise(20), dither(2)]))  # the tail: not a stall
    steady_log(tmp_path / "a.seg2.clock.csv", 22.8, t0=T0 + 21_000_000_000)
    r = record.check(tmp_path / "a.wav")
    assert r["stalls"] == [{"segment": "a.wav", "at_s": 20.0, "length_s": 0.6},
                           {"segment": "a.seg2.wav", "at_s": 0.0, "length_s": 0.8}]


def test_losses_in_short_segments_and_close_together_are_found():
    """Review 2026-10-16 (differential-1, -2): a fitted slope hid losses in segments under ~90 s, and two losses
    under ~45 s apart came out as one step between them."""
    for seconds in (30, 60):
        for seed in range(5):
            f, t = reads(seconds, seed=seed, losses=[(seconds / 2, 10)])
            (at, step), = record.loss_steps(f, t, RATE)[0]
            assert abs(at - seconds / 2) <= 2 and abs(step - 10e6) < 1.5e6, (seconds, seed, at, step)
    for gap in (31, 40):
        f, t = reads(4200, seed=gap, losses=[(2000, 10), (2000 + gap, 10)])
        steps = record.loss_steps(f, t, RATE)[0]
        assert [round(a) for a, _ in steps] in ([2000, 2000 + gap], [2001, 2000 + gap], [2000, 2001 + gap]), steps
        assert all(abs(d - 10e6) < 2e6 for _, d in steps), steps
    f, t = reads(600, seed=3, losses=[(596.5, 10)])  # 3.5 s before the end: still sized right
    (at, step), = record.loss_steps(f, t, RATE)[0]
    assert abs(at - 596.5) <= 1 and abs(step - 10e6) < 2e6
    for seed in range(3):  # a big loss (a long stall): its median difference is flat for +/-15 s, so it must be
        f, t = reads(600, seed=seed, losses=[(300.4, 300)])  # located to the read, or phantom steps are left
        (at, step), = record.loss_steps(f, t, RATE)[0]
        assert abs(at - 300.4) < 0.1 and abs(step - 300e6) < 2e6, (seed, at, step)


def test_the_envelope_keeps_each_stretch_s_own_offset():
    """Review 2026-10-16 (recorder-6, differential-4): frame 0 lost its offset when the first stretch had no window
    minimum, and the end of a segment after a loss was placed early by the loss."""
    f, t = reads(130, losses=[(5, 10), (60, 100)])
    steps, line = record.loss_steps(f, t, RATE)
    assert [round(a) for a, _ in steps] == [5, 60]
    assert abs(float(line.at(0)) - T0) < 1e6  # frame 0: before both losses
    end = float(line.at(f[-1])) - (T0 + f[-1] / RATE * 1e9)
    assert abs(end - 110e6) < 2e6  # the last frame: after both, 110 ms later than the audio alone says


def test_segment_gaps_count_only_the_gap(tmp_path):
    write_wav(tmp_path / "a.wav", noise(130))
    f, t = reads(130, losses=[(60, 100)])
    write_log(tmp_path / "a.clock.csv", [(10**18 + int(q), int(n), int(q)) for n, q in zip(f, t)])
    end = T0 + f[-1] / RATE * 1e9 + 100e6  # when the first segment's last frame was really there
    write_wav(tmp_path / "a.seg2.wav", noise(20))
    steady_log(tmp_path / "a.seg2.clock.csv", 20, t0=int(end + 1e9))  # 1.000 s later
    gap = record.check(tmp_path / "a.wav")["segment_gaps_s"][0]
    assert 0.98 < gap < 1.02, gap  # not 1.1: the 100 ms lost inside the first segment is reported there


def test_log_capture_logs_every_segment_and_side_file_once(tmp_path, monkeypatch, fake_logger):
    import clock
    import fetch

    monkeypatch.setattr(fetch, "RAW", tmp_path)
    out = fetch.raw_dir("2026-10-28") / "audio.wav"
    pa = FakePA([(3, OSError("unplugged")), (2, KeyboardInterrupt())])
    segs = record.record(out, pa=pa, boost=False)
    clock.server_file(out.parent).write_text("{}")
    record.log_capture("2026-10-28", out, segs)
    import json

    manifest = json.loads((out.parent / "MANIFEST.json").read_text())
    assert set(manifest) == {"audio.wav", "audio.clock.csv", "audio.seg2.wav", "audio.seg2.clock.csv",
                             "audio.events.csv", "audio.ntp_during.csv", clock.server_file(out.parent).name}
    assert manifest["audio.seg2.wav"]["seconds"] == round(2 * 1024 / 48000, 3) and manifest["audio.clock.csv"]["rows"] == 3
