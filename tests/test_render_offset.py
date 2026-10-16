"""tools/render_offset.py, without hardware: a simulated speaker whose loopback hears the output D frames later,
with known hand-over and render delays, so the measured offset has a known right answer."""
import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent / "tools"))  # appended: tools/mutate.py's copy wins
import render_offset as ro  # noqa: E402

RATE = 48000
Q0 = 4 * 10**12


def test_the_chirp_is_3_ms_at_minus_26_dbfs():
    c = ro.chirp(RATE)
    assert len(c) == 144 and abs(np.abs(c).max() / 10 ** (-26 / 20) - 1) < 0.02


def test_chirps_are_scheduled_at_random_buffer_phases():
    s = ro.schedule(RATE)
    assert len(s) == 20 and len({x % 1024 for x in s}) > 10
    assert all(0 <= x - round((1.0 + k * 0.45) * RATE) < 1024 for k, x in enumerate(s))


def test_the_player_puts_each_chirp_at_its_frame_across_buffers():
    tmpl, starts = ro.chirp(RATE), [1000, 2040, 5000]  # the second straddles two 1024-frame buffers
    p = ro.Player(starts, tmpl, 2, done=0)
    pcm, cur = [], 0.0
    for k in range(7):
        n = 1024 if k % 2 else 1000  # PortAudio may hand over odd sizes
        data, flag = p(None, n, {"current_time": cur, "output_buffer_dac_time": cur + 0.04}, 0)
        pcm.append(np.frombuffer(data, np.int16).reshape(-1, 2))
        cur += n / RATE
    x = np.concatenate(pcm)
    assert flag == 0 and np.array_equal(x[:, 0], x[:, 1])
    want = np.zeros(len(x))
    for s in starts:
        want[s:s + len(tmpl)] = tmpl
    assert np.array_equal(x[:, 0], np.round(want * 32767).astype(np.int16))
    assert p.hits[0] == (1000 / RATE, 1000 / RATE + 0.04, 0)  # the first frame of buffer 1
    assert p.hits[1] == (2024 / RATE, 2024 / RATE + 0.04, 16)  # buffer 2 starts at 2024: 16 frames in


def shifted_chirp(delta):
    """ro.chirp's formula sampled `delta` frames late (a chirp that starts between two samples)."""
    n = round(ro.CHIRP_S * RATE)
    k = np.arange(n + 2) - delta
    t = k / RATE
    sweep = np.sin(2 * np.pi * (ro.F0_HZ * t + (ro.F1_HZ - ro.F0_HZ) * t**2 / (2 * ro.CHIRP_S)))
    win = np.where((k >= 0) & (k <= n - 1), 0.5 - 0.5 * np.cos(2 * np.pi * k / (n - 1)), 0)
    return 10 ** (ro.LEVEL_DBFS / 20) * win * sweep


def test_matched_filter_finds_quiet_chirps_to_a_fraction_of_a_frame():
    rng = np.random.default_rng(0)
    tmpl, starts = ro.chirp(RATE), ro.schedule(RATE)
    x = rng.normal(0, 3e-5, starts[-1] + RATE)  # about 1 LSB of noise
    deltas = rng.uniform(0.2, 0.8, len(starts))
    for s, d in zip(starts, deltas):
        c = shifted_chirp(d)
        x[s:s + len(c)] += 0.002 * c  # -80 dBFS chirps: loopback records after the volume control
    found = ro.find_chirps(x, tmpl, len(starts), RATE // 4)
    # a parabola on the chirp's oscillating correlation peak is good to ~0.25 frame (5 us; the offset is ~70 ms);
    # whole frames alone would be up to 0.5 off
    assert np.abs(np.array(found) - (np.array(starts) + deltas)).max() < 0.3


def test_output_and_loopback_rates_must_match():
    import pytest

    pa = SimPA()
    spk44 = {**SPK, "defaultSampleRate": 44100.0}
    pa_pyaudio = pa.PyAudio
    pa.PyAudio = lambda: type("P", (SimPyAudio,), {"get_default_wasapi_device": lambda self, d_out=False: spk44})(pa)
    with pytest.raises(ValueError, match="won't line up"):
        ro.measure(pa, qpc=lambda: int(pa.now))
    assert pa.terminated
    pa.PyAudio = pa_pyaudio


class SimPA:
    """The output stream is pulled by the loopback reads: loopback frame n is output frame n + delay; PortAudio
    hands each output buffer over `lead_ms` before it plays; a read returns `render_ms` after its last frame played."""
    paInt16, paWASAPI, paContinue = 8, 13, 0

    def __init__(self, delay=3000, lead_ms=50, render_ms=20, drop_at=None, scale=0.01, seed=0, jitter_ms=2):
        self.delay, self.lead, self.render, self.drop_at, self.scale = delay, lead_ms * 1e6, render_ms * 1e6, drop_at, scale
        self.rng, self.now, self.terminated = np.random.default_rng(seed), Q0, False
        self.jitter = jitter_ms * 1e6  # callbacks run a little early or late (the pilot's offsets: sd 4.3 ms)

    def PyAudio(self):
        return SimPyAudio(self)


SPK = {"index": 1, "name": "Speakers", "maxOutputChannels": 2, "defaultSampleRate": 48000.0, "isLoopbackDevice": False}
LOOP = {"index": 2, "name": "Speakers [Loopback]", "maxInputChannels": 2, "defaultSampleRate": 48000.0,
        "isLoopbackDevice": True}


class SimPyAudio:
    def __init__(self, pa):
        self.pa = pa

    def get_default_wasapi_device(self, d_out=False):
        return dict(SPK)

    def get_wasapi_loopback_analogue_by_dict(self, info):
        return dict(LOOP)

    def open(self, **kw):
        if kw.get("output"):
            self.out = SimOut(self.pa, kw["stream_callback"])
            return self.out
        assert kw["frames_per_buffer"] == 4096  # read exactly as record.py reads
        return SimMic(self.pa, self.out)

    def terminate(self):
        self.pa.terminated = True


class SimOut:
    def __init__(self, pa, cb):
        self.pa, self.cb, self.pcm, self.pos = pa, cb, [], 0

    def upto(self, n):
        while self.pos < n:
            cur = (Q0 + self.pos / RATE * 1e9 - self.pa.lead + self.pa.rng.uniform(-1, 1) * self.pa.jitter) / 1e9
            data, _ = self.cb(None, 1024, {"current_time": cur, "output_buffer_dac_time": cur + 0.04}, 0)
            self.pcm.append(np.frombuffer(data, np.int16).reshape(-1, 2)[:, 0])
            self.pos += 1024
        return np.concatenate(self.pcm)

    def stop_stream(self):
        pass

    def close(self):
        pass


class SimMic(SimOut):
    def __init__(self, pa, out):
        self.pa, self.out, self.n = pa, out, 0

    def read(self, n, exception_on_overflow=True):
        d = self.pa.delay + (480 if self.pa.drop_at is not None and self.n >= self.pa.drop_at else 0)
        src = self.out.upto(self.n + n + d + 1024)[self.n + d:self.n + d + n]
        x = np.round(src * self.pa.scale + self.pa.rng.normal(0, 1, n)).astype(np.int16)
        self.n += n
        self.pa.now = Q0 + (self.n + d) / RATE * 1e9 + self.pa.render + self.pa.rng.uniform(0, 4e6)
        return np.repeat(x[:, None], 2, 1).tobytes()


def test_the_offset_is_render_delay_plus_hand_over_lead():
    pa = SimPA()
    r = ro.measure(pa, qpc=lambda: int(pa.now))
    assert r["ok"] and r["chirps_found"] == 20 and r["same_clock"] and r["lost_audio"] == []
    assert abs(r["offset_ms"]["mean"] - 70) < 1 and 0.5 < r["offset_ms"]["sd"] < 2  # 50 ms lead + 20 ms render
    assert abs(r["vs_dac_ms"]["mean"] - 30) < 1
    assert r["bound_ms"] == round(r["offset_ms"]["max"], 1) > r["offset_ms"]["mean"] + 0.5  # the largest, not the mean
    assert pa.terminated


def test_a_lost_packet_breaks_the_same_clock_check():
    pa = SimPA(drop_at=5 * RATE)
    r = ro.measure(pa, qpc=lambda: int(pa.now))
    assert r["same_clock"] is False and r["frames_later_range"] > 400 and r["ok"] is False


def test_chirps_too_quiet_to_find_are_reported():
    pa = SimPA(scale=0.0)
    r = ro.measure(pa, qpc=lambda: int(pa.now))
    assert r["ok"] is False and "volume" in r["problem"]
