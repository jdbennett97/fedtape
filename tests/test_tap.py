"""tap.py, offline: scripted key presses, fake NIST rows on a known QPC->UTC line."""
import csv

import numpy as np
import pytest

import clock
import tap

Q0 = 7 * 10**12  # QPC ns
UTC0 = 1_792_252_800 * 10**9  # 2026-10-17 16:00:00 UTC, on a whole minute
S = 10**9


def keys(*presses):
    yield from presses


def test_space_taps_and_q_stops(tmp_path):
    seen = []
    qs = tap.tap(tmp_path / "t.csv", keys((" ", Q0), ("x", Q0 + 1), (" ", Q0 + 60 * S), ("q", Q0 + 61 * S),
                                          (" ", Q0 + 99 * S)), out=seen.append, wall=lambda: 123)
    assert qs == [Q0, Q0 + 60 * S]  # x ignored; nothing after q
    rows = list(csv.DictReader(open(tmp_path / "t.csv", newline="")))
    assert [(r["n"], int(r["qpc_ns"]), r["wall_ns"]) for r in rows] == [("1", Q0, "123"), ("2", Q0 + 60 * S, "123")]
    assert seen[-1] == "    2  (+60.0 s)"
    with pytest.raises(FileExistsError):  # write-once
        tap.tap(tmp_path / "t.csv", keys(("q", 0)), out=seen.append)
    for stop in ("\x1b", "\x03", "Q"):
        assert tap.tap(tmp_path / f"s{ord(stop)}.csv", keys((stop, 0), (" ", 1)), out=seen.append) == []


def test_delays_are_seconds_past_the_minute_unwrapped():
    on = [UTC0 + k * 60 * S + round(d * S) for k, d in enumerate([21.3, 21.5, 21.1, 21.4])]
    assert np.allclose(tap.delays(on), [21.3, 21.5, 21.1, 21.4])
    edge = [UTC0 + k * 60 * S + round(d * S) for k, d in enumerate([59.9, 0.1, 59.8, 0.2])]  # 0.1 s = 60.1 s late
    assert np.allclose(tap.delays(edge), [59.9, 60.1, 59.8, 60.2])
    low = [UTC0 + k * 60 * S + round(d * S) for k, d in enumerate([0.3, 59.7, 0.1])]  # ... and 59.7 = -0.3
    assert np.allclose(tap.delays(low), [0.3, -0.3, 0.1])


def nist_rows(phase, qs, skew_ppm=0):
    return [dict.fromkeys(clock.COLUMNS, "") | {"phase": phase, "server_ip": "a", "qpc_mid_ns": q,
            "utc_mid_ns": UTC0 + (q - Q0) + (q - Q0) * skew_ppm // 10**6, "delay_ns": 60 * 10**6,
            "offset_nist_minus_laptop_ns": 10**7} for q in qs]


def write(path, rows):
    f, w = clock._open_rows(path)
    with f:
        for r in rows:
            w.writerow(r)


def test_report_maps_presses_through_nist_to_delays(tmp_path):
    path = tmp_path / "t.csv"
    delay = [21.3, 21.5, 21.1, 21.4, 21.2, 21.6, 21.3, 21.4]  # the picture's minute flips, 21 s behind
    presses = [Q0 + (60 + 60 * k + d) * S for k, d in enumerate(np.round(np.array(delay) * 1e9) / 1e9)]
    presses = [int(p) for p in presses]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "qpc_ns", "wall_ns"])
        w.writerows([k + 1, q, 0] for k, q in enumerate(presses))
    write(path.with_suffix(".ntp_before.csv"), nist_rows("before", [Q0, Q0 + 16 * S]))
    write(path.with_suffix(".ntp_during.csv"), nist_rows("during", [Q0 + 300 * S]))
    write(path.with_suffix(".ntp_after.csv"), nist_rows("after", [Q0 + 600 * S]))
    r = tap.report(path)
    assert r["presses"] == 8 and r["clock"]["fit_ok"] and r["clock"]["brackets_ok"] and r["clock"]["during_ok"]
    assert r["delays_s"] == delay and r["median_delay_s"] == 21.35 and r["spread_s"] == 0.5
    assert r["first_press_utc"] == "2026-10-17T16:01:21.300Z"


def test_report_without_nist_samples_says_so(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("n,qpc_ns,wall_ns\n1,5,0\n")
    r = tap.report(path)
    assert r["clock"]["fit_ok"] is False and "delays_s" not in r
