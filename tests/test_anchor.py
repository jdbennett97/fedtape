"""Step 4 / Gate 4."""
import ast
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

import anchor
import config

RAW, OUT = config.RAW / config.DATE, config.DERIVED / config.DATE
T = datetime(2026, 9, 16, 18, 30, 26, tzinfo=timezone.utc).timestamp()  # a made-up air time of audio t = 0
AUDIO = {"good day": 13.46, "cherry pick": 519.68, "academically": 917.52, "dutifully": 1490.76, "benefits of it": 1724.75}


def words():
    """A tiny transcript holding each landmark once, plus a headline phrase."""
    rows = [("filler", 0.0)]
    for phrase, t in {**AUDIO, "inflation is the problem": 1301.13}.items():
        rows += [(w, t + 0.2 * k) for k, w in enumerate(phrase.split())]
    rows.sort(key=lambda r: r[1])
    return pd.DataFrame(rows, columns=["word", "t_audio_start"])


def network(clock_at_p0, delay, fps, minutes=("2:31 PM ET", "2:45 PM ET")):
    """Readings for a network whose clock reads clock_at_p0 at p = 0 and which airs audio t0 at T + delay."""
    flips = []
    for shows in minutes:
        m = anchor.minute_utc(shows).timestamp()
        flips.append({"p": math.ceil((m - clock_at_p0) * fps) / fps, "shows": shows})  # the first frame past M:00
    marks = {k: t + (T + delay) - clock_at_p0 for k, t in AUDIO.items()}
    return {"recording": "archive:x", "fps": fps, "flips": flips, "landmarks": marks}


def readings():
    return {"audio": {"landmarks": dict(AUDIO)},
            "networks": {"A": network(T - 150.1, -0.2, 30.0), "B": network(T - 1900.3, 0.0, 59.94),
                         "C": network(T - 1899.9, 0.3, 59.94)}}


def test_dst():
    assert config.ns(datetime(2026, 9, 16, 14, 30, tzinfo=config.ET)) // 10**9 == \
        datetime(2026, 9, 16, 18, 30, tzinfo=timezone.utc).timestamp()
    assert config.ns(datetime(2026, 12, 9, 14, 30, tzinfo=config.ET)) // 10**9 == \
        datetime(2026, 12, 9, 19, 30, tzinfo=timezone.utc).timestamp()


def test_minute_utc_reads_each_networks_clock_text():
    want = datetime(2026, 9, 16, 18, 31, tzinfo=timezone.utc)
    for shows in ("2:31 PM ET", "2:31P EASTERN", "1:31P CENTRAL", "11:31 AM PT", "2:31 p.m. et"):
        assert anchor.minute_utc(shows) == want, shows
    with pytest.raises(ValueError):
        anchor.minute_utc("2:31")


def test_clock_offset_from_the_c_span_flips_and_a_cut_fails():
    # the research agents' C-SPAN readings: first frames showing 2:31, 2:33, 2:58 and 2:59 (the last one a frame late)
    flips = [{"p": 175.533, "shows": "2:31 PM ET"}, {"p": 295.533, "shows": "2:33 PM ET"},
             {"p": 1795.533, "shows": "2:58 PM ET"}, {"p": 1855.567, "shows": "2:59 PM ET"}]
    lo, hi = anchor.clock_offset(flips, 30.0)
    assert lo < datetime(2026, 9, 16, 18, 28, 4, 480000, tzinfo=timezone.utc).timestamp() < hi and hi - lo < 0.07
    flips[2]["p"] += 1.0  # a 1 s cut between the 2:33 and 2:58 flips
    with pytest.raises(ValueError, match="cut or a drifting clock"):
        anchor.clock_offset(flips, 30.0)


def test_x_post_id_decodes_to_milliseconds():
    assert anchor.iso(anchor.x_post_utc("2100294521519059015")) == "2026-09-16T18:43:30.172Z"


def test_compute_recovers_a_known_anchor_and_passes_every_check():
    bounds = [{"kind": "x_post", "source": "s", "ref": str(((int((T + 1400) * 1000) - anchor.X_EPOCH_MS) << 22)),
               "phrase": "inflation is the problem"}]  # posted ~99 s after the phrase aired
    r = anchor.compute(readings(), words(), bounds)
    assert abs(r["air_t0"] - T) < 0.04  # the median network (delay 0), to within a frame of flip quantization
    assert r["gate"] == {"networks": True, "audio_landmarks_read": True, "no_cuts": True, "networks_agree": True,
                         "x_headlines_hold": True, "coarse_bound": True}
    assert r["network_spread_s"] == pytest.approx(0.5, abs=0.05)
    assert r["uncertainty_s"] == pytest.approx(sum(r["uncertainty_components"].values()), abs=1e-3)
    lo, hi = (datetime.fromisoformat(t.replace("Z", "+00:00")).timestamp() for t in r["room_t0_window_utc"])
    assert lo < T - 3.0 and T - 0.2 < hi


def test_gates_catch_disagreeing_networks_cuts_and_missing_audio_readings():
    rd = readings()
    rd["networks"]["C"]["landmarks"] = {k: p + 2.0 for k, p in rd["networks"]["C"]["landmarks"].items()}
    assert not anchor.compute(rd, words())["gate"]["networks_agree"]
    rd = readings()
    rd["networks"]["B"]["landmarks"]["dutifully"] += 1.0  # the network cut away and came back 1 s later
    assert not anchor.compute(rd, words())["gate"]["no_cuts"]
    rd = readings()
    rd["audio"]["landmarks"].pop("cherry pick")  # falls back to Whisper's word start, and says so
    r = anchor.compute(rd, words())
    assert r["audio_landmarks"]["cherry pick"]["from"] == "whisper" and not r["gate"]["audio_landmarks_read"]
    rd = readings()
    del rd["networks"]["A"]
    assert not anchor.compute(rd, words())["gate"]["networks"]


def test_a_headline_posted_before_the_words_could_be_said_fails():
    post_ms = int((T + 1301.13 - 5.0) * 1000)  # 5 s before the phrase aired: beyond the 3 s room delay allowed
    bounds = [{"kind": "x_post", "source": "s", "ref": str((post_ms - anchor.X_EPOCH_MS) << 22),
               "phrase": "inflation is the problem"}]
    assert not anchor.compute(readings(), words(), bounds)["gate"]["x_headlines_hold"]


def test_anchor_never_imports_market_data():
    tree = ast.parse(Path(anchor.__file__).read_text(encoding="utf-8"))
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
                for a in (n.names if isinstance(n, ast.Import) else [ast.alias(n.module or "")])}
    assert not imported & {"iex", "bars", "instruments"}, imported


def test_template_lists_the_three_clock_networks():
    t = anchor.template()
    assert list(t["networks"]) == ["C-SPAN", "CNBC", "FOX Business"]
    assert all(n["flips"] == [] and n["landmarks"] == {} for n in t["networks"].values())


def test_a_pasted_reader_block_keeps_the_networks_frame_rate():
    rd = readings()
    real = anchor.template()["networks"]
    rd["networks"] = {name: {k: net[k] for k in ("flips", "landmarks")}  # what tools/reader.html writes
                      for name, net in zip(real, rd["networks"].values())}
    r = anchor.compute(rd, words())
    assert r["networks"]["CNBC"]["fps"] == 59.94 and r["gate"]["networks"]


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
    r = anchor.build()
    print("\n" + json.dumps({k: r.get(k) for k in ("air_t0_utc", "uncertainty_s", "network_spread_s",
                                                   "room_t0_window_utc", "youtube_cross_check")}, indent=1))
    assert all(r["gate"].values()), r["gate"]
