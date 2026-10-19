"""Stream-delay dry run (Gate R, Decision 5): press t at each on-screen minute change of a live stream.

    uv run python tap.py --out data/derived/recorder_tests/tap_2026-10-20.csv   # t = the minute changed, q = done
    uv run python tap.py --report data/derived/recorder_tests/tap_2026-10-20.csv
    uv run python tap.py --report data/derived/recorder_tests/tap_timegov_2026-10-18.csv --reference   # time.gov

Watch a clock on screen: a stream's clock bug, or https://time.gov (Decision 5 since 2026-10-18: c-span.org's player
shows none). Each time it shows a new minute, press t: the tool logs that moment on QPC (time.perf_counter_ns) and,
through clock.py's NIST samples (a burst before, one every 5 minutes, a burst after), in UTC. Nothing is recorded:
no audio, no video, only key times. Keys reach the tool only while this terminal has focus: start the stream, then
click the terminal; each press prints its number. (Not Space: it pauses most web players, review 2026-10-16.)

A press at UTC u means the picture showed minute M:00 then, so the clock runs u - M:00 behind real time, plus your
reaction time (about 0.2 s, one-sided) and any error in the clock itself. The delays are taken modulo a minute. A
stream is assumed 0-60 s behind, as the Oct 28 gate assumes, so its delay is never reported negative, and a median
within 5 s of a whole minute is flagged as ambiguous (it could be a minute more). A reference clock that should be
right (time.gov, --reference) is taken as -30 to +30 s off instead (review 2026-10-18: the time.gov dry run came out
as 60.09 s, ambiguous). A press over 2 s from the median (a stray one) is listed and left out of the median and the
spread. On Oct 28 the same QPC->UTC line dates the Fed stream's capture instead.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

import clock

MIN_NS = 60 * 10**9
TAP_KEYS = {"t", "T"}
AMBIGUOUS_S = 5  # a median delay this close to the edge of its 60 s window could be a minute off
STREAM_LO_S, REFERENCE_LO_S = 0.0, -30.0  # each delay is placed in [lo, lo + 60 s)
STRAY_S = 2.0  # a press this far from the median is a stray one (reaction times spread about 0.3 s)
# q, Esc, Ctrl+C. The console usually turns Ctrl+C into a KeyboardInterrupt, which tap() also takes as q; with raw
# console input getwch hands it over as "\x03" instead.
QUIT_KEYS = {"q", "Q", "\x1b", "\x03"}


def keys():
    """Key presses as they happen, each with the QPC ns read right after it arrives."""
    if sys.platform == "win32":
        import msvcrt

        while True:
            k = msvcrt.getwch()
            t = time.perf_counter_ns()
            if k in ("\x00", "\xe0"):  # an arrow or function key: its second half follows; ignore both
                msvcrt.getwch()
                continue
            yield k, t
    else:  # elsewhere: one line per press ("t" + Enter), "q" to stop
        for line in sys.stdin:
            yield (line.strip()[:1] or " "), time.perf_counter_ns()


def tap(path, key_source=None, out=print, wall=None):
    """Log t presses to `path` (write-once CSV: n, qpc_ns, wall_ns) until q, Esc or Ctrl+C. Returns the QPC times.
    Ctrl+C ends the taps like q (review 2026-10-18), so the after burst and the report still run."""
    key_source, wall = key_source or keys(), wall or clock.precise_time_ns
    presses = []
    with open(path, "x", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["n", "qpc_ns", "wall_ns"])
        out("Press t at each minute change on the clock, with THIS window focused (click it); q when done.")
        try:
            for k, q in key_source:
                if k in QUIT_KEYS:
                    break
                if k not in TAP_KEYS:
                    continue
                presses.append(q)
                w.writerow([len(presses), q, wall()])
                f.flush()
                gap = f"  (+{(q - presses[-2]) / 1e9:.1f} s)" if len(presses) > 1 else ""
                out(f"  {len(presses):3d}{gap}")
        except KeyboardInterrupt:
            out("  stopped (Ctrl+C)")
    return presses


def delays(utc_ns, lo_s=STREAM_LO_S):
    """Each press's delay behind its minute, in s, placed in [lo_s, lo_s + 60): UTC modulo 60 s, unwrapped to within
    30 s of their circular mean so presses straddling the window's edge stay together, then moved up a minute if any
    came out below lo_s. A stream (lo_s 0) can't run ahead: 59.9 and 0.1 s give 59.9 and 60.1, and so do 59.95 and
    0.05. A reference clock (REFERENCE_LO_S, -30) should be right: -0.02 and 0.24 s stay so."""
    sub = np.array([u % MIN_NS for u in utc_ns], float) / 1e9
    ang = sub / 60 * 2 * np.pi
    center = lo_s + (np.angle(np.exp(1j * ang).mean()) / (2 * np.pi) * 60 - lo_s) % 60
    out = center + (sub - center + 30) % 60 - 30
    return out + 60 if (out < lo_s).any() else out


def report(path, reference=False):
    """The QPC->UTC line from the tap file's NIST samples, each press in UTC and its delay, and the summary.
    `reference`: the clock tapped should be right (time.gov), so delays fall in -30..30 s, not a stream's 0..60 s."""
    path = Path(path)
    with open(path, newline="", encoding="utf-8") as f:
        presses = [int(r["qpc_ns"]) for r in csv.DictReader(f)]
    rows = [r for p in clock.sample_files(path) for r in clock.read_rows(p)]
    chk = clock.check(rows, (presses[0], presses[-1]) if presses else None)
    out = {"presses": len(presses), "clock": chk}
    if "line" not in chk or not presses:
        return out
    line = clock.Line(**chk["line"])
    utc = [line.utc_ns(q) for q in presses]
    lo = REFERENCE_LO_S if reference else STREAM_LO_S
    d = delays(utc, lo)
    stray = np.abs(d - np.median(d)) > STRAY_S
    kept = d[~stray] if (~stray).any() else d
    med = float(np.median(kept))
    edge = (med - lo) % 60  # how far into its 60 s window: near either end, it could be a minute off
    out.update(delay_window_s=[lo, lo + 60], delays_s=[round(float(x), 2) + 0.0 for x in d], median_delay_s=round(med, 2),
               spread_s=round(float(kept.max() - kept.min()), 2),
               stray_presses=[{"n": int(k) + 1, "delay_s": round(float(d[k]), 2)} for k in np.flatnonzero(stray)],
               ambiguous=bool(min(edge, 60 - edge) < AMBIGUOUS_S),
               note=("delay = the clock on screen behind real time + reaction (~0.2 s) + the network clock's own "
                     f"error; taken modulo 60 s into delay_window_s; presses over {STRAY_S:g} s from the median are "
                     "stray_presses, left out of the median and the spread"),
               first_press_utc=clock.utc_iso(utc[0]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", help="the tap file to write (under data/derived/recorder_tests/)")
    ap.add_argument("--report", metavar="CSV", help="report on an existing tap file")
    ap.add_argument("--no-nist", action="store_true", help="skip the NIST samples (a practice run)")
    ap.add_argument("--reference", action="store_true",
                    help="the clock should be right (time.gov): delays are -30..30 s, not a stream's 0..60 s")
    args = ap.parse_args()
    if args.report:
        print(json.dumps(report(args.report, args.reference), indent=2))
        return
    if not args.out:
        ap.error("--out or --report is needed")
    path = Path(args.out)
    if path.exists():
        sys.exit(f"{path} exists; tap files are write-once")
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = None
    if not args.no_nist:
        clock.run_phase(path, "before")
        logger = clock.NtpLogger(path.with_suffix(".ntp_during.csv"), path.parent).start()
    try:
        tap(path)
    finally:
        if logger:
            logger.stop()
    if not args.no_nist:
        clock.run_phase(path, "after")
        print(json.dumps(report(path, args.reference), indent=2))


if __name__ == "__main__":
    main()
