"""Measure the loopback render offset once, in the final setup (Gate R item 5; research pilot: 72.6 ms, sd 4.3).

    uv run python tools/render_offset.py --out data/derived/recorder_tests/render_offset_2026-10-21.json   # ~12 s

What it measures: how much later record.py's clock puts a sound than the moment it was handed to Windows. A
callback output stream plays zeros with 20 short chirps (3 ms, 1-6 kHz, -26 dBFS, 0.45 s apart at random buffer
phases), and PortAudio stamps each callback with QPC (time_info's current_time is PaUtil_GetTime, which is
QueryPerformanceCounter: the clock time.perf_counter_ns reads). The loopback is read exactly as record.py reads it
(a 4096-frame buffer, 1024-frame reads, QPC after each read); each chirp is found in it with a matched filter, and
record.py's envelope line gives its time. offset = that time - the chirp's hand-over time (callback time + its place
in the buffer / rate). Both streams run on one sample clock, so every chirp must sit the same number of frames later
in the loopback than in the output: a loss or a resample between the first and last chirp would break it. The line
uses only the reads from the first chirp on, so audio lost before it can't move the result (it is reported as
lead_in_shift_ms). The result must come from the final setup's device: wired headphones in the Realtek jack (user
decision 2026-10-18; checklist A4).

It is not corrected for: it goes into the live capture's uncertainty as a one-sided term of at most the largest
offset (Decision 6). A sound can't be heard before it is handed over, so the log is at most this much later than
the moment heard. Re-measure if the output device, audio enhancements or record.py's buffer change.

The chirps are audible at normal volume, and loopback here records after the volume control: run it at the volume
the rehearsal uses, with nothing else playing. Nothing is saved but the numbers.
"""
import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))  # appended: a copy earlier on the path wins (tools/mutate.py)
import record  # noqa: E402

CHIRP_S, F0_HZ, F1_HZ, LEVEL_DBFS = 0.003, 1000, 6000, -26
N_CHIRPS, SPACING_S, LEAD_S, TAIL_S = 20, 0.45, 1.0, 1.0
SAME_CLOCK_FRAMES = 0.5  # every chirp the same number of frames later in the loopback, to half a frame
MIN_Z = 8  # a chirp's filter peak must stand this many robust sd above the noise (pure noise peaks at ~5)
EXPECTED_DEVICE = "Headphones (Realtek(R) Audio) [Loopback]"  # the final setup: wired headphones (2026-10-18)


def chirp(rate):
    """The template: a Hann-windowed linear sweep, F0 to F1 over CHIRP_S, peaking at LEVEL_DBFS (float, full scale 1)."""
    t = np.arange(round(CHIRP_S * rate)) / rate
    sweep = np.sin(2 * np.pi * (F0_HZ * t + (F1_HZ - F0_HZ) * t**2 / (2 * CHIRP_S)))
    return 10 ** (LEVEL_DBFS / 20) * np.hanning(len(t)) * sweep


def schedule(rate, seed=0, n=N_CHIRPS):
    """Output frame of each chirp's first sample: SPACING_S apart after LEAD_S, each at a random buffer phase."""
    jitter = np.random.default_rng(seed).integers(0, record.CHUNK_FRAMES, n)
    return [round((LEAD_S + k * SPACING_S) * rate) + int(j) for k, j in enumerate(jitter)]


class Player:
    """PortAudio output callback: zeros with the chirps at their scheduled frames. For each chirp it notes the
    callback's QPC time (current_time), PortAudio's output-DAC estimate and the chirp's place in that buffer."""

    def __init__(self, starts, template, channels, done):
        self.starts, self.tmpl, self.channels, self.done = starts, template, channels, done
        self.pos, self.hits = 0, {}

    def __call__(self, in_data, frame_count, time_info, status):
        buf = np.zeros(frame_count)
        for k, s in enumerate(self.starts):
            a = s - self.pos
            if -len(self.tmpl) < a < frame_count:
                lo, hi = max(0, a), min(frame_count, a + len(self.tmpl))
                buf[lo:hi] += self.tmpl[lo - a:hi - a]
                if 0 <= a:
                    self.hits[k] = (time_info["current_time"], time_info["output_buffer_dac_time"], a)
        self.pos += frame_count
        pcm = np.repeat(np.round(buf * 32767).astype(np.int16)[:, None], self.channels, 1)
        return pcm.tobytes(), self.done


def find_chirps(x, template, n, min_gap, min_z=MIN_Z):
    """Up to n matched-filter peaks, strongest first, at least `min_gap` samples apart and each `min_z` robust
    standard deviations above the filter's noise, in time order, each to a fraction of a sample (a parabola
    through the peak and its neighbours)."""
    c = np.correlate(x, template, mode="valid")
    c2, found = np.abs(c), []
    noise = 1.4826 * np.median(np.abs(c - np.median(c)))
    for _ in range(n):
        i = int(np.argmax(c2))
        if c2[i] <= min_z * noise:
            break
        y0, y1, y2 = (c[i + d] if 0 <= i + d < len(c) else 0.0 for d in (-1, 0, 1))
        den = y0 - 2 * y1 + y2
        found.append(i + (0.5 * (y0 - y2) / den if den else 0.0))
        c2[max(0, i - min_gap):i + min_gap] = 0
    return sorted(found)


def offsets(starts, hits, found, f, t, rate):
    """Per chirp: loopback time on record.py's envelope line minus hand-over time, in ms (also against PortAudio's
    DAC estimate), and how many frames later it sits in the loopback than in the output. The line uses only the reads
    from the first chirp on, the stretch where the same-clock check rules out a loss: audio lost before the first
    chirp would otherwise date every chirp too early and shrink the bound (review 2026-10-16, ops-tools-1). Also
    returns how much later those reads sit than the lead-in's (about 0, or the audio lost before the first chirp)."""
    f, t = np.asarray(f), np.asarray(t)
    after = f > found[0]
    # ~12 s: audio clock and QPC agree to < 0.1 ms over it, so the nominal rate through the earliest read (one
    # window) is steadier than a slope fitted through one or two window minima
    line = record.envelope(f[after], t[after], rate, window_s=10**9)
    r = (t - t[0]) - (f - f[0]) * (1e9 / rate)
    lead_in_ms = (r[after].min() - r[~after].min()) / 1e6 if (~after).any() else 0.0
    out = []
    for k, (s, pos) in enumerate(zip(starts, found)):
        cur, dac, a = hits[k]
        heard = float(line.at(0)) + line.b * pos  # the envelope at a fractional loopback frame
        out.append({"chirp": k, "offset_ms": (heard - (cur * 1e9 + a / rate * 1e9)) / 1e6,
                    "vs_dac_ms": (heard - (dac * 1e9 + a / rate * 1e9)) / 1e6, "frames_later": pos - s})
    return out, lead_in_ms


def _stats(v):
    v = np.asarray(v, float)
    return {"mean": round(float(v.mean()), 2), "sd": round(float(v.std(ddof=1)) if len(v) > 1 else 0.0, 2),
            "min": round(float(v.min()), 2), "max": round(float(v.max()), 2)}


def summarize(per, lead_in_ms, n_played, device, rate, expect_device=EXPECTED_DEVICE):
    lag = np.array([p["frames_later"] for p in per])
    same = bool(len(lag) and np.ptp(lag) <= 2 * SAME_CLOCK_FRAMES)
    right_device = expect_device is None or device == expect_device
    ok = len(per) == n_played and same and right_device
    return {"device": device, "right_device": right_device, "rate": rate, "chirps_played": n_played,
            "chirps_found": len(per), "same_clock": same,
            "frames_later_range": round(float(np.ptp(lag)), 3) if len(lag) else None,
            "lead_in_shift_ms": round(lead_in_ms, 1),  # audio lost before the first chirp (not used, so harmless)
            "offset_ms": _stats([p["offset_ms"] for p in per]), "vs_dac_ms": _stats([p["vs_dac_ms"] for p in per]),
            "bound_ms": round(max(p["offset_ms"] for p in per), 1), "ok": ok,
            "measured_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "meaning": "record.py's clock is at most bound_ms later than the moment a sound is handed to Windows "
                       "(Gate R: a one-sided term in the live uncertainty, not corrected)"}


def measure(pa=None, qpc=time.perf_counter_ns, seed=0, expect_device=EXPECTED_DEVICE):
    """Play the chirps and read the loopback as record.py does; returns the summary. `expect_device`: the loopback
    the result must come from (the final setup's), or None for any."""
    if pa is None:
        import pyaudiowpatch as pa
    p = pa.PyAudio()
    streams = []
    try:
        speaker, loop = record._devices(p, pa)
        rate, ch = int(loop["defaultSampleRate"]), loop["maxInputChannels"]
        if int(speaker["defaultSampleRate"]) != rate:
            raise ValueError(f"output at {speaker['defaultSampleRate']} Hz, loopback at {rate} Hz: frames won't line up")
        tmpl, starts = chirp(rate), schedule(rate, seed)
        player = Player(starts, tmpl, speaker["maxOutputChannels"], pa.paContinue)
        streams.append(p.open(format=pa.paInt16, channels=speaker["maxOutputChannels"], rate=rate, output=True,
                              output_device_index=speaker["index"], frames_per_buffer=record.CHUNK_FRAMES,
                              stream_callback=player))
        mic = p.open(format=pa.paInt16, channels=ch, rate=rate, input=True, input_device_index=loop["index"],
                     frames_per_buffer=record.LOOPBACK_BUFFER_FRAMES)
        streams.append(mic)
        need = starts[-1] + len(tmpl) + round(TAIL_S * rate)
        chunks, f, t, frames = [], [], [], 0
        while frames < need:
            data = mic.read(record.CHUNK_FRAMES, exception_on_overflow=False)
            t.append(qpc())
            chunks.append(np.frombuffer(data, np.int16).reshape(-1, ch).astype(float).sum(1))
            frames += len(chunks[-1])
            f.append(frames)
    finally:
        record._close(streams, p)
    x = np.concatenate(chunks)
    found = find_chirps(x / 32768, tmpl, len(starts), round(SPACING_S * rate / 2))
    if len(found) != len(starts) or len(player.hits) != len(starts):
        return {"device": loop["name"], "rate": rate, "chirps_played": len(player.hits), "chirps_found": len(found),
                "ok": False, "problem": "not every chirp was found: is the volume up and nothing else playing?"}
    per, lead_in_ms = offsets(starts, player.hits, found, f, t, rate)
    return summarize(per, lead_in_ms, len(starts), loop["name"], rate, expect_device)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", help="save the summary here (write-once JSON)")
    ap.add_argument("--device", default=EXPECTED_DEVICE, help="the loopback it must measure (default %(default)s; \"\" for any)")
    args = ap.parse_args()
    out = Path(args.out) if args.out else None
    if out and out.exists():
        sys.exit(f"{out} exists")
    r = measure(expect_device=args.device or None)  # --device "": any device
    print(json.dumps(r, indent=2))
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "x") as fh:
            json.dump(r, fh, indent=2)


if __name__ == "__main__":
    main()
