"""Step 4: anchor audio time to UTC with the clocks networks show on screen -> data/derived/<date>/anchor.json.

    uv run python anchor.py             # compute the anchor from the hand readings and check Gate 4
    uv run python anchor.py template    # write an empty anchor_readings.json to fill in (see tools/READING.md)

Readings are made by hand (tools/READING.md): for each network, minute flips (the first frame showing each new
minute) and the onsets of the 5 landmarks, plus the same onsets in audio.wav. Never reads market data.

Air time is when a network aired a word, by its on-screen clock; room time (when the chair said it) is air time
minus an unknown room-to-network delay, reported only as a window.
"""
import argparse
import json
import re
import statistics
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd

import config
import fetch

LANDMARKS = ("good day", "cherry pick", "academically", "dutifully", "benefits of it")
READ_S = 0.15  # one landmark onset read at 0.25x, the same way in the network recording and in audio.wav
CLOCK_ALLOWANCE_S = 0.5  # on-screen clocks and recordings' A/V sync can't be checked against UTC after the fact
ROOM_DELAY_S = (0.2, 3.0)  # room -> network air, one-sided and unknown
MAX_NETWORK_SPREAD_S, MAX_LANDMARK_SPREAD_S = 1.0, 0.5
MIN_NETWORKS, MIN_FLIPS = 3, 2
ZONES = {"ET": "America/New_York", "CT": "America/Chicago", "MT": "America/Denver", "PT": "America/Los_Angeles"}
ZONE_WORDS = {"EASTERN": "ET", "CENTRAL": "CT", "MOUNTAIN": "MT", "PACIFIC": "PT"}
SHOWS = re.compile(r"^\s*(\d{1,2}):(\d{2})\s*([AP])\.?\s*M?\.?\s*([A-Z]+)\s*$")
X_EPOCH_MS = 1288834974657
NEWSQUAWK_RESOLUTION_S = 1.0  # feed stamps are whole seconds


def minute_utc(shows, date=config.DATE):
    """'2:31 PM ET', '1:31P CENTRAL' or '11:31 AM PT' on `date` -> that minute as an aware UTC datetime."""
    m = SHOWS.match(shows.upper())
    if not m:
        raise ValueError(f"can't read clock text {shows!r} (expected like '2:31 PM ET')")
    h, mm, ap, zone = int(m[1]), int(m[2]), m[3], ZONE_WORDS.get(m[4], m[4])
    if zone not in ZONES or not (1 <= h <= 12 and mm < 60):
        raise ValueError(f"can't read clock text {shows!r}")
    h = h % 12 + (12 if ap == "P" else 0)
    local = datetime.fromisoformat(date).replace(hour=h, minute=mm, tzinfo=ZoneInfo(ZONES[zone]))
    return local.astimezone(timezone.utc)


def clock_offset(flips, fps, flip_frames=2, resolution=0.01, date=config.DATE):
    """The network clock's reading at position 0, from its minute flips.

    A flip read at p (the first frame showing minute M) means the clock passed M:00 within the `flip_frames` frames
    ending at p, so clock(0) lies in [M - p, M - p + flip_frames / fps), widened by half the reading `resolution` on
    each side. Two frames: one because a player position can sit anywhere inside the frame, one because a graphics
    clock can draw its minute a frame late (seen on C-SPAN, 2026-09-28).
    -> (lo, hi) in Unix seconds; raises if the flips don't overlap (a cut, a skipped frame or a drifting clock)."""
    if len(flips) < 1:
        raise ValueError("no clock flips")
    lows = [minute_utc(f["shows"], date).timestamp() - f["p"] - resolution / 2 for f in flips]
    lo, hi = max(lows), min(low + flip_frames / fps + resolution for low in lows)
    if lo >= hi:
        raise ValueError(f"clock flips disagree by {lo - hi:.3f} s beyond {flip_frames} frames: a cut or a drifting clock")
    return lo, hi


def phrase_start(words, phrase):
    """Audio start of the first occurrence of `phrase` (normalized official tokens) and how often it occurs."""
    toks, w = phrase.split(), words.word.tolist()
    hits = [i for i in range(len(w) - len(toks) + 1) if w[i:i + len(toks)] == toks]
    if not hits:
        raise ValueError(f"{phrase!r} is not in official_words.parquet")
    return float(words.t_audio_start.iloc[hits[0]]), len(hits)


def x_post_utc(post_id):
    """An X (Twitter) post's creation time from its Snowflake ID, to the millisecond."""
    return ((int(post_id) >> 22) + X_EPOCH_MS) / 1000


def iso(t):
    return datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def et(t):
    return datetime.fromtimestamp(t, config.ET).isoformat(timespec="milliseconds")


def audio_landmarks(readings, words):
    """Landmark onsets in audio.wav: the user's readings, else Whisper's word starts (flagged)."""
    read = readings.get("audio", {}).get("landmarks", {})
    out = {}
    for name in LANDMARKS:
        t, n = phrase_start(words, name)
        if n != 1:
            raise ValueError(f"landmark {name!r} occurs {n} times in the transcript")
        out[name] = {"p": float(read[name]), "from": "reading"} if name in read else {"p": t, "from": "whisper"}
    return out


def network_anchor(net, audio, date=config.DATE):
    """One network: its clock offset, and t0 (air time of audio t = 0) from each landmark."""
    lo, hi = clock_offset(net["flips"], net["fps"], net.get("flip_frames", 2), net.get("resolution", 0.01), date)
    offset = (lo + hi) / 2
    t0 = {k: offset + float(p) - audio[k]["p"] for k, p in net["landmarks"].items() if k in audio}
    vals = list(t0.values())
    return {"recording": net.get("recording"), "fps": net["fps"], "flips": len(net["flips"]),
            "clock_at_p0_utc": iso(offset), "clock_at_p0": offset, "clock_half_width_s": (hi - lo) / 2,
            "landmark_t0_utc": {k: iso(v) for k, v in t0.items()}, "landmark_t0": t0,
            "t0": statistics.median(vals) if vals else None,
            "landmark_spread_s": (max(vals) - min(vals)) if len(vals) > 1 else 0.0}


def headline_check(bounds, words, room_lo):
    """Every headline came after its words were said, so room t0 < post time - phrase start. -> per-kind summary."""
    out = {}
    for kind in ("x_post", "newsquawk_feed"):
        rows = []
        for b in (b for b in bounds if b["kind"] == kind):
            post = x_post_utc(b["ref"]) if kind == "x_post" else \
                datetime.fromisoformat(b["ref"].replace("Z", "+00:00")).timestamp() + NEWSQUAWK_RESOLUTION_S
            start, _ = phrase_start(words, b["phrase"])  # the first occurrence: the loosest (safe) bound
            rows.append((post - start, b))
        if rows:
            tightest, b = min(rows, key=lambda r: r[0])
            out[kind] = {"n": len(rows), "room_t0_before_utc": iso(tightest), "room_t0_before": tightest,
                         "tightest": {"source": b["source"], "ref": b["ref"], "phrase": b["phrase"]},
                         "consistent": bool(room_lo < tightest)}
    return out


def youtube_cross_check(offset, video, meta):
    """C-SPAN's clock offset against YouTube's start-based (S) and end-based (E) p = 0 estimates."""
    live = meta[video]["live"]
    s = datetime.fromisoformat(live["actualStartTime"].replace("Z", "+00:00")).timestamp()
    e = datetime.fromisoformat(live["actualEndTime"].replace("Z", "+00:00")).timestamp() - meta[video]["length_s"]
    return {"video": video, "S_utc": iso(s), "E_utc": iso(e), "clock_minus_S_s": round(offset - s, 3),
            "clock_minus_E_s": round(offset - e, 3)}


def compute(readings, words, bounds=(), youtube=None, date=config.DATE):
    """The anchor and every Gate 4 check from hand readings (pure: no files)."""
    audio = audio_landmarks(readings, words)
    known = template()["networks"]  # a pasted reader block has only flips and landmarks: keep each network's fps etc.
    nets = {name: network_anchor({**known.get(name, {}), **net}, audio, date)
            for name, net in readings.get("networks", {}).items()}
    usable = {k: v for k, v in nets.items() if v["flips"] >= MIN_FLIPS and v["t0"] is not None
              and set(v["landmark_t0"]) == set(LANDMARKS)}
    t0s = [v["t0"] for v in usable.values()]
    air_t0 = statistics.median(t0s) if t0s else None
    spread = (max(t0s) - min(t0s)) if t0s else None
    parts = {"clock_resolution_s": max((v["clock_half_width_s"] for v in usable.values()), default=0.0),
             "landmark_reading_s": READ_S,
             "within_network_spread_s": max((v["landmark_spread_s"] for v in usable.values()), default=0.0) / 2,
             "cross_network_spread_s": (spread or 0.0) / 2,
             "clock_allowance_s": CLOCK_ALLOWANCE_S}
    u = sum(parts.values())
    result = {"method": "network on-screen clocks (minute flips) + landmark onsets read by hand", "date": date,
              "networks": nets, "usable_networks": sorted(usable), "audio_landmarks": audio,
              "uncertainty_components": {k: round(v, 4) for k, v in parts.items()}, "uncertainty_s": round(u, 3)}
    if air_t0 is None:
        result["gate"] = {"networks": False}
        return result
    room = (air_t0 - ROOM_DELAY_S[1] - u, air_t0 - ROOM_DELAY_S[0] + u)
    good_day = air_t0 + audio["good day"]["p"]
    heads = headline_check(bounds, words, room[0])
    result.update({
        "air_t0_utc": iso(air_t0), "air_t0": air_t0, "air_t0_et": et(air_t0),
        "network_spread_s": round(spread, 3),
        "room_t0_window_utc": [iso(room[0]), iso(room[1])], "room_delay_assumed_s": list(ROOM_DELAY_S),
        "good_day_air_utc": iso(good_day), "good_day_air_et": et(good_day),
        "headline_bounds": heads})
    cspan = next((v for v in nets.values() if (v["recording"] or "").startswith("youtube:")), None)
    if cspan and youtube:
        result["youtube_cross_check"] = youtube_cross_check(cspan["clock_at_p0"], cspan["recording"][8:], youtube)
    lo_et = datetime.fromisoformat(date).replace(hour=14, minute=30, tzinfo=config.ET).timestamp()
    result["gate"] = {
        "networks": len(usable) >= MIN_NETWORKS,
        "audio_landmarks_read": all(a["from"] == "reading" for a in audio.values()),
        "no_cuts": all(v["landmark_spread_s"] <= MAX_LANDMARK_SPREAD_S for v in usable.values()),
        "networks_agree": spread <= MAX_NETWORK_SPREAD_S,
        "x_headlines_hold": heads.get("x_post", {}).get("consistent", True),
        "coarse_bound": lo_et <= good_day <= lo_et + 15 * 60,
    }
    return result


def template():
    """The readings file to fill in. `resolution`: how finely positions are read (YouTube's Stats for nerds shows
    0.01 s; tools/reader.html shows the frame's own time to 1 ms)."""
    def net(recording, fps, resolution):
        return {"recording": recording, "fps": fps, "flip_frames": 2, "resolution": resolution, "flips": [],
                "landmarks": {}}
    return {"read_by": "", "read_utc": "", "notes": "",
            "audio": {"landmarks": {}},
            "networks": {
                "C-SPAN": net("youtube:r6tix5NqUK4", 30.0, 0.01),
                "CNBC": net("archive:CNBC_20260916_180000_Power_Lunch", 59.94, 0.001),
                "FOX Business": net("archive:FBC_20260916_180000_Making_Money_With_Charles_Payne", 59.94, 0.001)}}


def build(date=config.DATE):
    raw, out = config.RAW / date, config.derived_dir(date)
    path = raw / "anchor_readings.json"
    readings = json.loads(path.read_text())
    words = pd.read_parquet(out / "official_words.parquet")
    bounds_path, yt_path = raw / "headline_bounds.json", raw / "youtube_start_test.json"
    bounds = json.loads(bounds_path.read_text())["bounds"] if bounds_path.exists() else []
    youtube = json.loads(yt_path.read_text()) if yt_path.exists() else None
    result = compute(readings, words, bounds, youtube, date)
    # hand readings change as they're made: log the version this anchor used
    fetch.record(date, path.name, sha256=fetch.sha256(path), bytes=path.stat().st_size,
                 source="hand readings (tools/READING.md); re-logged each time anchor.py runs",
                 fetched_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    result["inputs"] = {name: fetch.sha256(p) for name, p in
                        (("anchor_readings", path), ("official_words", out / "official_words.parquet"),
                         ("headline_bounds", bounds_path), ("youtube_start_test", yt_path)) if p.exists()}
    fetch.write_atomic(out / "anchor.json", json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", choices=["template"], help="write an empty readings file instead")
    ap.add_argument("--date", default=config.DATE)
    args = ap.parse_args(argv)
    if args.command == "template":
        path = fetch.raw_dir(args.date) / "anchor_readings.json"
        if path.exists():
            raise FileExistsError(f"{path} exists")
        fetch.write_atomic(path, json.dumps(template(), indent=2) + "\n")
        fetch.record(args.date, path.name, sha256=fetch.sha256(path), bytes=path.stat().st_size,
                     source="hand readings template", fetched_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        print(path)
        return
    r = build(args.date)
    print(json.dumps({k: r.get(k) for k in ("air_t0_utc", "uncertainty_s", "network_spread_s", "room_t0_window_utc",
                                            "good_day_air_et", "gate")}, indent=2))


if __name__ == "__main__":
    main()
