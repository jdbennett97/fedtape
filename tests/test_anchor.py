"""Step 4 / Gate 4."""
import ast
import copy
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

import anchor
import config
import fetch

RAW, OUT = config.RAW / config.DATE, config.DERIVED / config.DATE
T = datetime(2026, 9, 16, 18, 30, 26, tzinfo=timezone.utc).timestamp()  # a made-up air time of audio t = 0
AUDIO = {"good day": 13.46, "cherry pick": 519.68, "academically": 917.52, "dutifully": 1490.76, "benefits of it": 1724.75}
PHRASES = {"inflation is the problem": [1301.13], "on a timelier basis": [298.79, 1532.04]}  # the second is said twice


def words(extra=()):
    """A tiny transcript: each landmark once, a headline phrase once, and one phrase said twice."""
    rows = [("filler", 0.0)]
    for phrase, t in [*AUDIO.items(), *((p, t) for p, ts in PHRASES.items() for t in ts), *extra]:
        rows += [(w, t + 0.2 * k) for k, w in enumerate(phrase.split())]
    rows.sort(key=lambda r: r[1])
    return pd.DataFrame(rows, columns=["word", "t_audio_start"])


def network(clock_at_p0, delay, fps, minutes=("2:31 PM ET", "2:45 PM ET"), flip_frames=2, resolution=0.001):
    """Readings for a network whose clock reads clock_at_p0 at p = 0 and which airs audio t0 at T + delay."""
    flips = [{"p": math.ceil((anchor.minute_utc(m).timestamp() - clock_at_p0) * fps) / fps, "shows": m}  # 1st frame past M
             for m in minutes]
    marks = {k: t + (T + delay) - clock_at_p0 for k, t in AUDIO.items()}
    return {"recording": "archive:x", "fps": fps, "flip_frames": flip_frames, "resolution": resolution,
            "flips": flips, "landmarks": marks}


def readings():
    return {"audio": {"landmarks": dict(AUDIO)},
            "networks": {"A": network(T - 150.1, -0.2, 30.0), "B": network(T - 1900.3, 0.0, 59.94),
                         "C": network(T - 1899.9, 0.3, 59.94)}}


def x_bound(post_utc, phrase="inflation is the problem"):
    return {"kind": "x_post", "source": "s", "ref": str((round(post_utc * 1000) - anchor.X_EPOCH_MS) << 22),
            "phrase": phrase}


GOOD = [x_bound(T + 1400)]  # posted ~99 s after 'inflation is the problem' aired


def test_dst():
    assert config.ns(datetime(2026, 9, 16, 14, 30, tzinfo=config.ET)) // 10**9 == \
        datetime(2026, 9, 16, 18, 30, tzinfo=timezone.utc).timestamp()
    assert config.ns(datetime(2026, 12, 9, 14, 30, tzinfo=config.ET)) // 10**9 == \
        datetime(2026, 12, 9, 19, 30, tzinfo=timezone.utc).timestamp()


def test_minute_utc_reads_each_networks_clock_text():
    want = datetime(2026, 9, 16, 18, 31, tzinfo=timezone.utc)
    for shows in ("2:31 PM ET", "2:31P EASTERN", "1:31P CENTRAL", "11:31 AM PT", "2:31 p.m. et", "12:31P MOUNTAIN",
                  "12:31P MT", "12:31 PM MT", "2:31PM ET"):
        assert anchor.minute_utc(shows) == want, shows
    for bad in ("2:31", "2:31 PM", "2:31 PM EDT", "13:31 PM ET"):
        with pytest.raises(ValueError):
            anchor.minute_utc(bad)


def test_clock_offset_from_the_c_span_flips_and_a_cut_fails():
    # the research agents' C-SPAN readings: first frames showing 2:31, 2:33, 2:58 and 2:59 (the last one a frame late)
    flips = [{"p": 175.533, "shows": "2:31 PM ET"}, {"p": 295.533, "shows": "2:33 PM ET"},
             {"p": 1795.533, "shows": "2:58 PM ET"}, {"p": 1855.567, "shows": "2:59 PM ET"}]
    lo, hi = anchor.clock_offset(flips, 30.0)
    assert lo < datetime(2026, 9, 16, 18, 28, 4, 480000, tzinfo=timezone.utc).timestamp() < hi and hi - lo < 0.07
    flips[2]["p"] += 1.0  # a 1 s cut between the 2:33 and 2:58 flips
    with pytest.raises(ValueError, match="cut or a drifting clock"):
        anchor.clock_offset(flips, 30.0)


def test_clock_offset_widens_by_half_the_reading_resolution_each_side():
    edge = [{"p": 175.53, "shows": "2:31 PM ET"}, {"p": 295.60, "shows": "2:33 PM ET"}]  # 0.01 s-rounded positions
    lo, hi = anchor.clock_offset(edge, 30.0)  # the defaults: 2 frames, 0.01 s
    assert hi - lo == pytest.approx(0.00667, abs=1e-4)  # overlaps only because of the widening
    with pytest.raises(ValueError):
        anchor.clock_offset(edge, 30.0, 2, 0.0)
    with pytest.raises(ValueError):  # 10 ms further is beyond the widening
        anchor.clock_offset([edge[0], {"p": 295.61, "shows": "2:33 PM ET"}], 30.0, 2, 0.01)


def test_x_post_id_decodes_to_milliseconds():
    assert anchor.iso(anchor.x_post_utc("2100294521519059015")) == "2026-09-16T18:43:30.172Z"


def test_compute_recovers_a_known_anchor_with_every_component_pinned():
    rd = readings()
    r = anchor.compute(rd, words(), GOOD)
    assert abs(r["air_t0"] - T) < 0.04  # the median network (delay 0), to within a frame of flip quantization
    assert r["gate"] == {"networks": True, "audio_landmarks_read": True, "no_cuts": True, "networks_agree": True,
                         "x_headlines_hold": True, "coarse_bound": True, "youtube_cross_check_recorded": False,
                         "all_flips_confirmed": True}
    t0 = {}
    for name, net in rd["networks"].items():  # each network: the clock interval's midpoint, then p_net - p_audio
        lo, hi = anchor.clock_offset(net["flips"], net["fps"], net["flip_frames"], net["resolution"])
        got = r["networks"][name]
        assert got["clock_at_p0"] == (lo + hi) / 2 and got["clock_half_width_s"] == (hi - lo) / 2
        t0[name] = got["t0"]
        assert t0[name] == pytest.approx((lo + hi) / 2 + net["landmarks"]["good day"] - AUDIO["good day"], abs=1e-9)
        assert got["flips"] == net["flips"] and got["landmarks"] == net["landmarks"]  # anchor.json keeps every reading
    assert r["air_t0"] == sorted(t0.values())[1]
    parts = r["uncertainty_components"]
    widths = [r["networks"][n]["clock_half_width_s"] for n in t0]
    assert parts == {"clock_resolution_s": round(max(widths), 4), "landmark_reading_s": 0.15,
                     "within_network_spread_s": 0.0, "cross_network_spread_s": round((max(t0.values()) - min(t0.values())) / 2, 4),
                     "clock_allowance_s": 0.5}
    u = max(widths) + 0.15 + (max(t0.values()) - min(t0.values())) / 2 + 0.5
    assert r["uncertainty_s"] == round(u, 3)
    assert r["room_t0_window"] == pytest.approx([r["air_t0"] - 3.0 - u, r["air_t0"] - 0.2 + u], abs=1e-9)
    assert r["good_day_air_et"] == anchor.et(r["air_t0"] + AUDIO["good day"])


def test_one_misread_landmark_leaves_the_median_and_shows_in_the_spread():
    clean = anchor.compute(readings(), words(), GOOD)
    rd = readings()
    rd["networks"]["B"]["landmarks"]["dutifully"] += 0.4  # a late reading, under the 0.5 s no-cuts limit
    rd["networks"]["C"]["landmarks"]["good day"] -= 0.3  # an early one, on the first landmark
    r = anchor.compute(rd, words(), GOOD)
    assert r["networks"]["B"]["t0"] == clean["networks"]["B"]["t0"] and r["networks"]["C"]["t0"] == clean["networks"]["C"]["t0"]
    assert r["networks"]["B"]["landmark_spread_s"] == pytest.approx(0.4)
    assert r["uncertainty_components"]["within_network_spread_s"] == pytest.approx(0.2, abs=1e-4)
    assert r["gate"]["no_cuts"]


@pytest.mark.parametrize("shift, agree", [(1.1, False), (0.9, True)])  # C's delay 0.3 -> 1.4 / 1.2: spread 1.6 / 1.4 s
def test_networks_must_agree_within_1_5_s(shift, agree):
    rd = readings()
    rd["networks"]["C"]["landmarks"] = {k: p + shift for k, p in rd["networks"]["C"]["landmarks"].items()}
    assert anchor.compute(rd, words(), GOOD)["gate"]["networks_agree"] is agree


def flips_for(minutes, clock_at_p0, fps, shift=0.0):
    """First frames past each minute for a clock reading clock_at_p0 at p = 0, all moved by `shift` (a jump)."""
    return [{"p": math.ceil((anchor.minute_utc(m).timestamp() - clock_at_p0) * fps) / fps + shift, "shows": m}
            for m in minutes]


def test_a_recording_that_jumps_gets_one_clock_per_stretch_once_two_flips_confirm_it():
    """CNBC on Sep 16: the Archive recording jumped 0.54 s between the 2:55 and 2:59 flips (picture and sound)."""
    rd = readings()
    b = rd["networks"]["B"]
    fps, jump, c0 = b["fps"], 0.54, T - 1900.3
    b["flips"] = flips_for(("2:31 PM ET", "2:45 PM ET", "2:55 PM ET"), c0, fps) + flips_for(("2:59 PM ET",), c0, fps, jump)
    b["landmarks"]["benefits of it"] += jump  # the last landmark is after the jump, like the 2:59 flip
    with pytest.raises(ValueError):  # one clock for the whole recording can't fit these flips
        anchor.clock_offset(b["flips"], fps)
    got = anchor.compute(rd, words(), GOOD)["networks"]["B"]  # one flip after the jump: not enough to trust it
    assert got["unconfirmed_flips"] == b["flips"][3:] and got["jumps_s"] == [] and got["landmark_spread_s"] > 0.5
    b["flips"] += flips_for(("3:00 PM ET",), c0, fps, jump)  # a second flip confirms the jump
    clean = anchor.compute(readings(), words(), GOOD)["networks"]["B"]
    got = anchor.compute(rd, words(), GOOD)["networks"]["B"]
    assert "unusable" not in got and got["t0"] == pytest.approx(clean["t0"], abs=0.02)
    assert [(s["flips"], s["confirmed"]) for s in got["segments"]] == [(3, True), (2, True)]
    assert got["jumps_s"][0] == pytest.approx(-jump, abs=0.03) and got["unconfirmed_flips"] == []
    assert got["clock_at_p0"] == got["segments"][0]["clock_at_p0"]  # the network's clock is its longest agreeing run
    assert got["landmark_spread_s"] < 0.05
    b["landmarks"]["dutifully"] += jump  # a landmark on the wrong side of a jump over 0.5 s still shows as a cut
    assert anchor.compute(rd, words(), GOOD)["networks"]["B"]["landmark_spread_s"] > 0.5


def test_one_misread_flip_is_an_outlier_not_a_jump():
    """2:45 marked 0.25 s late between agreeing flips: before the two-flip rule, this passed for a pair of jumps
    and moved the landmark nearest it by 0.24 s without failing any gate."""
    rd = readings()
    b = rd["networks"]["B"]
    c0 = T - 1900.3
    b["flips"] = (flips_for(("2:31 PM ET", "2:40 PM ET"), c0, b["fps"]) + flips_for(("2:45 PM ET",), c0, b["fps"], 0.25)
                  + flips_for(("2:50 PM ET", "2:55 PM ET"), c0, b["fps"]))
    got = anchor.compute(rd, words(), GOOD)["networks"]["B"]
    assert [(s["flips"], s["confirmed"]) for s in got["segments"]] == [(4, True), (1, False)]
    assert got["jumps_s"] == [] and [f["shows"] for f in got["unconfirmed_flips"]] == ["2:45 PM ET"]
    assert got["t0"] == pytest.approx(anchor.compute(readings(), words(), GOOD)["networks"]["B"]["t0"], abs=0.02)


def test_landmarks_use_the_run_whose_flip_is_nearest_even_when_runs_interleave():
    """A recording that jumps and later jumps back: the middle stretch has its own clock."""
    rd = readings()
    b = rd["networks"]["B"]
    c0, jump = T - 1900.3, 0.8
    b["flips"] = (flips_for(("2:31 PM ET", "2:40 PM ET"), c0, b["fps"]) + flips_for(("2:44 PM ET", "2:47 PM ET"), c0, b["fps"], jump)
                  + flips_for(("2:52 PM ET", "2:55 PM ET"), c0, b["fps"]))
    at = {k: T - c0 + t for k, t in AUDIO.items()}  # where each landmark sits in this recording
    assert anchor.minute_utc("2:44 PM ET").timestamp() - c0 < at["academically"] < anchor.minute_utc("2:47 PM ET").timestamp() - c0
    b["landmarks"]["academically"] += jump  # said during the jumped stretch
    got = anchor.compute(rd, words(), GOOD)["networks"]["B"]
    assert [(s["flips"], s["confirmed"]) for s in got["segments"]] == [(4, True), (2, True)]
    assert got["landmark_spread_s"] < 0.05


def test_an_unconfirmed_flip_fails_gate_4_until_resolved():
    """C-SPAN-like: a real 0.45 s jump after 'good day' with one flip after it. Left out, that flip would let four
    landmarks use the pre-jump clock and move the anchor by ~0.3 s with every other check passing."""
    rd = readings()
    a = rd["networks"]["A"]
    c0, jump = T - 150.1, 0.45
    a["flips"] = flips_for(("2:31 PM ET", "2:33 PM ET"), c0, a["fps"]) + flips_for(("2:58 PM ET",), c0, a["fps"], jump)
    a["landmarks"] = {k: p + (jump if k != "good day" else 0) for k, p in a["landmarks"].items()}
    r = anchor.compute(rd, words(), GOOD)
    assert r["networks"]["A"]["unconfirmed_flips"] == a["flips"][2:] and not r["gate"]["all_flips_confirmed"]
    a["flips"] += flips_for(("2:59 PM ET",), c0, a["fps"], jump)  # confirmed by the next minute
    r = anchor.compute(rd, words(), GOOD)
    got = r["networks"]["A"]
    # the median is right, to within a frame of flip quantization (30 fps here)
    assert r["gate"]["all_flips_confirmed"] and got["t0"] == pytest.approx(T - 0.2, abs=0.05)
    # cherry pick and academically sit nearer the 2:33 flip than the jump's 2:58, so they keep the old clock: flips
    # can't place a jump more finely than their spacing, and it shows as landmark spread (in uncertainty_s)
    assert got["landmark_spread_s"] == pytest.approx(jump, abs=0.03)


def test_a_few_frame_misread_is_an_outlier_not_a_small_false_jump():
    """Greedy grouping let a 5-frame misread of 2:45 narrow the first run and split off a confirmed 0.04 s 'jump'."""
    rd = readings()
    b = rd["networks"]["B"]
    c0, frame = T - 1900.3, 1 / b["fps"]
    b["flips"] = (flips_for(("2:31 PM ET",), c0, b["fps"]) + flips_for(("2:45 PM ET",), c0, b["fps"], 5 * frame)
                  + flips_for(("2:55 PM ET", "2:59 PM ET", "3:00 PM ET"), c0, b["fps"]))
    got = anchor.compute(rd, words(), GOOD)["networks"]["B"]
    assert [(s["flips"], s["confirmed"]) for s in got["segments"]] == [(4, True), (1, False)]
    assert got["jumps_s"] == [] and [f["shows"] for f in got["unconfirmed_flips"]] == ["2:45 PM ET"]
    shuffled = dict(b, flips=b["flips"][::-1])  # the grouping doesn't depend on the order flips were read in
    again = anchor.compute(dict(rd, networks=dict(rd["networks"], B=shuffled)), words(), GOOD)["networks"]["B"]
    assert [(s["ps"], s["clock_at_p0"]) for s in again["segments"]] == [(s["ps"], s["clock_at_p0"]) for s in got["segments"]]


def test_re_reads_of_one_minute_dont_outrank_a_run_covering_more_minutes():
    """CNBC's clock rotates ET / CT / PT, so one flip can be read three times. Three reads of 2:31 (the last 1.9 frames
    late) agree with each other, and 2:31 + 2:31 CT + 2:45 agree, but 2:45 rules out the late read. The run to keep
    is the one covering two minutes, not the bigger-looking one covering one."""
    d, m31 = 1 / 30, anchor.minute_utc("2:31 PM ET").timestamp()
    flips = [{"p": 175.5, "shows": "2:31 PM ET"}, {"p": 175.5 + d, "shows": "1:31 PM CT"},
             {"p": 175.5 + 1.9 * d, "shows": "11:31 AM PT"},
             {"p": anchor.minute_utc("2:45 PM ET").timestamp() - (m31 - 175.5 + 0.5 * d), "shows": "2:45 PM ET"}]
    segs = anchor.clock_segments(flips, 30.0, 2, 0.0)
    assert [(s["flips"], s["minutes"], s["confirmed"]) for s in segs] == [(3, 2, True), (1, 1, False)]
    assert segs[1]["idx"] == [2]


def test_a_recording_that_jumps_and_back_lists_both_jumps():
    rd = readings()
    b = rd["networks"]["B"]
    c0, jump = T - 1900.3, 0.8
    b["flips"] = (flips_for(("2:31 PM ET", "2:40 PM ET"), c0, b["fps"]) + flips_for(("2:44 PM ET", "2:47 PM ET"), c0, b["fps"], jump)
                  + flips_for(("2:52 PM ET", "2:55 PM ET"), c0, b["fps"]))
    got = anchor.compute(rd, words(), GOOD)["networks"]["B"]
    assert got["jumps_s"] == pytest.approx([-jump, jump], abs=0.03)


def test_unconfirmed_flips_are_the_flips_themselves_not_every_flip_at_that_position():
    rd = readings()
    b = rd["networks"]["B"]
    b["flips"] = b["flips"] + [{"p": b["flips"][1]["p"], "shows": "2:59 PM ET"}]  # a stray label on the 2:45 frame
    got = anchor.compute(rd, words(), GOOD)["networks"]["B"]
    assert got["unconfirmed_flips"] == [{"p": b["flips"][1]["p"], "shows": "2:59 PM ET"}]


@pytest.mark.parametrize("order", [1, -1])
def test_a_nan_position_leaves_the_network_out_in_either_order(order):
    rd = readings()
    c = rd["networks"]["C"]
    c["flips"] = [c["flips"][0], {"p": "nan", "shows": "2:45 PM ET"}][::order]
    r = anchor.compute(rd, words(), GOOD)
    assert "not a finite number" in r["networks"]["C"]["unusable"] and r["usable_networks"] == ["A", "B"]


def test_landmarks_pasted_as_a_list_leave_the_network_out():
    rd = readings()
    rd["networks"]["C"]["landmarks"] = ["good day", 1875.0]
    assert "bad reading" in anchor.compute(rd, words(), GOOD)["networks"]["C"]["unusable"]


def test_flips_that_never_agree_leave_the_network_out():
    rd = readings()
    c = rd["networks"]["C"]
    c["flips"] = [dict(c["flips"][0]), dict(c["flips"][1], p=c["flips"][1]["p"] + 2.0)]  # two runs of one flip each
    r = anchor.compute(rd, words(), GOOD)
    assert "no 2 flips agree" in r["networks"]["C"]["unusable"] and r["usable_networks"] == ["A", "B"]


def test_a_cut_shows_as_landmark_spread():
    rd = readings()
    rd["networks"]["B"]["landmarks"]["dutifully"] += 0.6  # the network cut away and came back 0.6 s later
    assert not anchor.compute(rd, words(), GOOD)["gate"]["no_cuts"]


@pytest.mark.parametrize("damage", ["one flip", "same flip twice", "no flips", "a landmark missing", "bad clock text"])
def test_an_incomplete_network_is_left_out_with_a_reason(damage):
    rd = readings()
    c = rd["networks"]["C"]
    if damage == "one flip":
        c["flips"] = c["flips"][:1]
    elif damage == "same flip twice":  # e.g. F pressed twice in the reader
        c["flips"] = [c["flips"][0], dict(c["flips"][0])]
    elif damage == "no flips":  # the template's C-SPAN block, not read yet
        c["flips"] = []
    elif damage == "a landmark missing":
        del c["landmarks"]["academically"]
    else:
        c["flips"][1]["shows"] = "2:45 PM"
    r = anchor.compute(rd, words(), GOOD)
    assert r["usable_networks"] == ["A", "B"] and "unusable" in r["networks"]["C"] and not r["gate"]["networks"]
    if damage in ("one flip", "same flip twice"):  # counted as distinct minutes, and said so
        assert "1 distinct clock minutes read" in r["networks"]["C"]["unusable"]


@pytest.mark.parametrize("typo, why", [
    (lambda c: c["flips"][0].pop("shows"), "missing 'shows'"),
    (lambda c: c["flips"][0].update(p="abc"), "bad reading"),
    (lambda c: c["landmarks"].update({"dutifully": "1500.2x"}), "bad reading"),
    (lambda c: c.pop("fps"), "missing 'fps'"),  # a network SOURCES doesn't know, pasted without its fps
])
def test_typos_in_hand_readings_leave_the_network_out_instead_of_crashing(typo, why):
    rd = readings()
    typo(rd["networks"]["C"])
    r = anchor.compute(rd, words(), GOOD)
    assert why in r["networks"]["C"]["unusable"] and r["usable_networks"] == ["A", "B"]


def test_a_position_typed_as_text_is_still_a_number():
    rd = readings()
    rd["networks"]["C"]["flips"] = [dict(f, p=str(f["p"])) for f in rd["networks"]["C"]["flips"]]
    assert anchor.compute(rd, words(), GOOD)["usable_networks"] == ["A", "B", "C"]


def test_onsets_not_read_at_quarter_speed_are_reported():
    rd = readings()
    rd["networks"]["B"]["landmark_rates"] = {name: 0.25 for name in AUDIO} | {"good day": 1}
    rd["audio"]["landmark_rates"] = {name: 0.25 for name in AUDIO} | {"dutifully": 0.5}
    r = anchor.compute(rd, words(), GOOD)
    assert r["onsets_not_at_quarter_speed"] == {"B": ["good day"], "audio.wav": ["dutifully"]}
    assert r["gate"]["networks"] and all(r["gate"][k] for k in ("no_cuts", "networks_agree"))  # reported, not gated


def test_missing_audio_readings_fall_back_to_whisper_and_fail_the_gate():
    rd = readings()
    rd["audio"]["landmarks"].pop("cherry pick")
    r = anchor.compute(rd, words(), GOOD)
    assert r["audio_landmarks"]["cherry pick"]["from"] == "whisper" and not r["gate"]["audio_landmarks_read"]


def test_a_landmark_said_twice_is_an_error():
    with pytest.raises(ValueError, match="occurs 2 times"):
        anchor.compute(readings(), words(extra=[("dutifully", 1600.0)]), GOOD)


def test_coarse_bound_fails_when_good_day_airs_after_2_45_pm():
    rd = readings()
    for net in rd["networks"].values():
        net["landmarks"] = {k: p + 869.0 for k, p in net["landmarks"].items()}
    r = anchor.compute(rd, words(), GOOD)
    assert r["good_day_air_et"].startswith("2026-09-16T14:45:0") and not r["gate"]["coarse_bound"]


def test_headline_gate_uses_room_time_and_the_tightest_bound():
    air = anchor.compute(readings(), words(), GOOD)["air_t0"]
    phrase_air = air + PHRASES["inflation is the problem"][0]
    assert not anchor.compute(readings(), words(), [])["gate"]["x_headlines_hold"]  # nothing checked: not held
    # 1 s before the phrase aired: allowed, a desk on a faster feed can beat network air (room time is earlier)
    assert anchor.compute(readings(), words(), [x_bound(phrase_air - 1.0)])["gate"]["x_headlines_hold"]
    # before even the earliest room time: impossible
    r = anchor.compute(readings(), words(), GOOD + [early := x_bound(phrase_air - 3.0 - 1.5)])
    assert not r["gate"]["x_headlines_hold"] and r["headline_bounds"]["x_post"]["tightest"]["ref"] == early["ref"]
    assert r["headline_bounds"]["x_post"]["n"] == 2


def test_a_phrase_said_twice_bounds_from_its_first_occurrence():
    post = T + 1540.0
    r = anchor.compute(readings(), words(), [x_bound(post, "on a timelier basis")])
    assert r["headline_bounds"]["x_post"]["room_t0_before"] == pytest.approx(post - 298.79, abs=1e-3)  # not 1532.04


def test_newsquawk_bounds_add_their_1_s_resolution_and_are_not_gated():
    stamp = datetime(2026, 9, 16, 18, 52, 16, tzinfo=timezone.utc)
    nq = {"kind": "newsquawk_feed", "source": "Newsquawk", "ref": stamp.isoformat().replace("+00:00", "Z"),
          "phrase": "inflation is the problem"}
    r = anchor.compute(readings(), words(), [nq])
    assert r["headline_bounds"]["newsquawk_feed"]["room_t0_before"] == pytest.approx(stamp.timestamp() + 1.0 - 1301.13,
                                                                                    abs=1e-3)  # abs: epoch-sized values
    assert not r["gate"]["x_headlines_hold"]  # only X bounds count for the gate


def test_how_each_sep_16_recording_is_read():
    """Written out, not read back from SOURCES: C-SPAN is read from YouTube's t: (3 frames, 0.01 s); the Archive
    clips from the reader's frame times (2 frames), with 0.04 s for a clip's start snapping to a frame."""
    src = anchor.SOURCES["2026-09-16"]["networks"]
    assert {k: (v["fps"], v["flip_frames"], v["resolution"]) for k, v in src.items()} == {
        "C-SPAN": (30.0, 3, 0.01), "CNBC": (60000 / 1001, 2, 0.04), "FOX Business": (60000 / 1001, 2, 0.04)}


def test_named_networks_take_their_reading_settings_from_sources():
    """A pasted reader block has only flips and landmarks, and a stale readings file's settings don't win."""
    src = anchor.SOURCES[config.DATE]["networks"]
    rd = readings()
    rd["networks"] = {}
    for (name, cfg), delay in zip(src.items(), (-0.2, 0.0, 0.3)):
        net = network(T - 150.1 - 1000 * delay, delay, cfg["fps"])
        rd["networks"][name] = {"flips": net["flips"], "landmarks": net["landmarks"], "flip_frames": 1, "fps": 1.0}
    r = anchor.compute(rd, words(), GOOD)
    for name, cfg in src.items():
        assert {k: r["networks"][name][k] for k in cfg} == cfg, name
    assert r["gate"]["networks"]


def test_c_span_is_read_with_a_3_frame_window():
    """True clock(0) 18:28:04.480; 2:33 drawn a frame late and read 0.9 frame into it (t: 295.60). Two frames miss it."""
    truth = datetime(2026, 9, 16, 18, 28, 4, 480000, tzinfo=timezone.utc).timestamp()
    flips = [{"p": 175.53, "shows": "2:31 PM ET"}, {"p": 295.60, "shows": "2:33 PM ET"}]
    lo, hi = anchor.clock_offset(flips, 30.0, 2, 0.01)
    assert not lo <= truth < hi
    rd = readings()
    rd["networks"]["C-SPAN"] = {"flips": flips, "landmarks": {k: t + T - truth for k, t in AUDIO.items()}}
    got = anchor.compute(rd, words(), GOOD)["networks"]["C-SPAN"]
    assert got["flip_frames"] == 3
    assert got["clock_at_p0"] - got["clock_half_width_s"] <= truth < got["clock_at_p0"] + got["clock_half_width_s"]


def test_youtube_start_and_end_cross_check():
    clock0 = datetime(2026, 9, 16, 18, 28, 4, 480000, tzinfo=timezone.utc).timestamp()
    rd = readings()
    net = network(clock0, 0.0, 30.0, ("2:31 PM ET", "2:33 PM ET"))
    rd["networks"]["C-SPAN"] = {"flips": net["flips"], "landmarks": net["landmarks"]}
    meta = {"r6tix5NqUK4": {"length_s": 1956, "live": {"actualStartTime": "2026-09-16T18:28:21Z",
                                                        "actualEndTime": "2026-09-16T19:00:42Z"}}}
    r = anchor.compute(rd, words(), GOOD, meta)
    yc, c0 = r["youtube_cross_check"], r["networks"]["C-SPAN"]["clock_at_p0"]
    s = datetime(2026, 9, 16, 18, 28, 21, tzinfo=timezone.utc).timestamp()
    e = datetime(2026, 9, 16, 19, 0, 42, tzinfo=timezone.utc).timestamp() - 1956
    assert (yc["S_utc"], yc["E_utc_range"]) == ("2026-09-16T18:28:21.000Z", ["2026-09-16T18:28:06.000Z", "2026-09-16T18:28:07.000Z"])
    assert yc["clock_minus_S_s"] == round(c0 - s, 3) and yc["clock_minus_E_s_range"] == [round(c0 - e - 1, 3), round(c0 - e, 3)]
    assert r["gate"]["youtube_cross_check_recorded"]
    for meta in ({}, {"r6tix5NqUK4": {"length_s": 1956, "live": None}}):  # no entry, or not a live video
        r = anchor.compute(rd, words(), GOOD, meta)
        assert "youtube_cross_check" not in r and not r["gate"]["youtube_cross_check_recorded"]


def test_build_writes_anchor_json_and_logs_readings_only_when_they_change(tmp_path, monkeypatch):
    for mod, attr in ((config, "RAW"), (config, "DERIVED"), (fetch, "RAW")):
        monkeypatch.setattr(mod, attr, tmp_path / attr.lower())
    raw, out = fetch.raw_dir(config.DATE), config.derived_dir(config.DATE)
    words().to_parquet(out / "official_words.parquet", index=False)
    src = anchor.SOURCES[config.DATE]["networks"]
    nets = {name: network(T - 150.1 - 1000 * d, d, cfg["fps"]) for (name, cfg), d in zip(src.items(), (-0.2, 0.0, 0.3))}
    rd = {"audio": {"landmarks": dict(AUDIO)}, "networks": {k: {"flips": v["flips"], "landmarks": v["landmarks"]}
                                                            for k, v in nets.items()}}
    path = raw / "anchor_readings.json"
    path.write_text(json.dumps(rd))
    r = anchor.build()  # no headline_bounds.json and no saved API result here
    saved = json.loads((out / "anchor.json").read_text())
    assert saved["air_t0"] == r["air_t0"] and saved["inputs"]["headline_bounds"] is None
    assert saved["inputs"]["anchor_readings"] == fetch.sha256(path)
    assert not r["gate"]["x_headlines_hold"] and not r["gate"]["youtube_cross_check_recorded"] and r["gate"]["networks"]
    manifest = (raw / "MANIFEST.json").read_bytes()
    assert json.loads(manifest)["anchor_readings.json"]["sha256"] == fetch.sha256(path)
    anchor.build()
    assert (raw / "MANIFEST.json").read_bytes() == manifest  # unchanged readings: MANIFEST untouched
    path.write_text(json.dumps(rd | {"notes": "re-read cherry pick"}))
    anchor.build()
    assert json.loads((raw / "MANIFEST.json").read_text())["anchor_readings.json"]["sha256"] == fetch.sha256(path)


def test_unknown_dates_say_what_to_add():
    with pytest.raises(ValueError, match="anchor.SOURCES"):
        anchor.compute(readings(), words(), GOOD, date="2026-10-28")


def test_anchor_never_imports_market_data():
    tree = ast.parse(Path(anchor.__file__).read_text(encoding="utf-8"))
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
                for a in (n.names if isinstance(n, ast.Import) else [ast.alias(n.module or "")])}
    assert not imported & {"iex", "bars", "instruments"}, imported


def test_template_lists_the_three_clock_networks():
    t = anchor.template()
    assert list(t["networks"]) == ["C-SPAN", "CNBC", "FOX Business"]
    assert all(n["flips"] == [] and n["landmarks"] == {} for n in t["networks"].values())
    assert copy.deepcopy(t) == anchor.template()


def test_headline_bounds_file_resolves_against_the_transcript():
    path = RAW / "headline_bounds.json"
    if not path.exists():
        pytest.skip("no headline_bounds.json")
    words_ = pd.read_parquet(OUT / "official_words.parquet")
    bounds = json.loads(path.read_text())["bounds"]
    assert len(bounds) >= 20 and {b["kind"] for b in bounds} == {"x_post", "newsquawk_feed"}
    for b in bounds:
        anchor.phrase_start(words_, b["phrase"])  # raises if a phrase isn't in the official words
        if b["kind"] == "x_post":
            assert anchor.iso(anchor.x_post_utc(b["ref"])).startswith(config.DATE)
    for name in anchor.LANDMARKS:
        assert anchor.phrase_start(words_, name)[1] == 1, name  # each landmark is said once


def test_gate4():
    path = RAW / "anchor_readings.json"
    if not path.exists() or not any(n["flips"] for n in json.loads(path.read_text())["networks"].values()):
        pytest.skip("Step 4 readings not made yet (tools/READING.md)")
    r = anchor.compute(*anchor.load_inputs())  # read-only: a test run must not rewrite MANIFEST.json or anchor.json
    print("\n" + json.dumps({k: r.get(k) for k in ("air_t0_utc", "uncertainty_s", "network_spread_s",
                                                   "room_t0_window_utc", "youtube_cross_check")}, indent=1))
    assert all(r["gate"].values()), r["gate"]
