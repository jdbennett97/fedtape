"""Step 4: anchor audio time to UTC with the clocks networks show on screen -> data/derived/<date>/anchor.json.

    uv run python anchor.py             # compute the anchor from the hand readings and check Gate 4
    uv run python anchor.py template    # write an empty anchor_readings.json to fill in (see tools/READING.md)

Readings are made by hand (tools/READING.md): for each network, minute flips (the first frame showing each new
minute) and the onsets of the 5 landmarks, plus the same onsets in audio.wav. Never reads market data.

Air time is when a network aired a word, by its on-screen clock; room time (when the chair said it) is air time
minus an unknown room-to-network delay, reported only as a window.
"""
import argparse
import itertools
import json
import math
import re
import statistics
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd

import config
import fetch

# Per event: the recordings that show a clock, and 5 landmarks the chair says once. A network's flip window is
# flip_frames frames: 1 because the clock passed M:00 during the frame before the flip, +1 because a graphics clock can
# draw its minute a frame late (seen on C-SPAN), +1 when p is a player position that can sit anywhere in its frame
# (YouTube's Stats for nerds t:) rather than the frame's own time (tools/reader.html). `resolution` is how finely p is
# known: YouTube shows 0.01 s; an Internet Archive clip's t = 0 snaps to a source frame and an AAC frame (~0.04 s).
ARCHIVE_FPS = 60000 / 1001
SOURCES = {
    "2026-09-16": {
        "landmarks": ("good day", "cherry pick", "academically", "dutifully", "benefits of it"),
        "networks": {
            "C-SPAN": {"recording": "youtube:r6tix5NqUK4", "fps": 30.0, "flip_frames": 3, "resolution": 0.01},
            "CNBC": {"recording": "archive:CNBC_20260916_180000_Power_Lunch", "fps": ARCHIVE_FPS,
                     "flip_frames": 2, "resolution": 0.04},
            "FOX Business": {"recording": "archive:FBC_20260916_180000_Making_Money_With_Charles_Payne",
                             "fps": ARCHIVE_FPS, "flip_frames": 2, "resolution": 0.04}}},
}
LANDMARKS = SOURCES[config.DATE]["landmarks"]
READ_S = 0.15  # one landmark onset read at 0.25x, the same way in the network recording and in audio.wav
CLOCK_ALLOWANCE_S = 0.5  # on-screen clocks and recordings' A/V sync can't be checked against UTC after the fact
ROOM_DELAY_S = (0.2, 3.0)  # room -> network air, one-sided and unknown
# Networks may disagree by up to 1.5 s: raised from 1.0 s by the user on 2026-09-29, after the Sep 16 readings put
# FOX Business, C-SPAN and CNBC 1.13 s apart with no outlier (0.40 s and 0.73 s gaps; each network's own landmarks
# agree within 0.1-0.4 s), i.e. real differences in room-to-network delay and clock error. The spread still counts
# in uncertainty_s. Landmarks within one network may disagree by up to 0.5 s.
MAX_NETWORK_SPREAD_S, MAX_LANDMARK_SPREAD_S = 1.5, 0.5
MIN_NETWORKS, MIN_FLIPS = 3, 2
MAX_FLIPS = 16  # per network, for the exact grouping in clock_segments (2^16 subsets at most)
ZONES = {"ET": "America/New_York", "CT": "America/Chicago", "MT": "America/Denver", "PT": "America/Los_Angeles"}
ZONE_WORDS = {"EASTERN": "ET", "CENTRAL": "CT", "MOUNTAIN": "MT", "PACIFIC": "PT"}
# "2:31 PM ET", "2:31P EASTERN", "1:31P MOUNTAIN": the M of PM needs a word boundary, or it would eat MOUNTAIN's M
SHOWS = re.compile(r"^\s*(\d{1,2}):(\d{2})\s*([AP])(?:\.?\s*M\b\.?)?\s*([A-Z]+)\s*$")
X_EPOCH_MS = 1288834974657
NEWSQUAWK_RESOLUTION_S = 1.0  # feed stamps are whole seconds


def sources(date):
    if date not in SOURCES:
        raise ValueError(f"no Step 4 sources for {date}: add its clock recordings and landmarks to anchor.SOURCES")
    return SOURCES[date]


def minute_utc(shows, date=config.DATE):
    """'2:31 PM ET', '1:31P CENTRAL' or '11:31 AM PT' on `date` -> that minute as an aware UTC datetime."""
    m = SHOWS.match(shows.upper())
    if not m:
        raise ValueError(f"can't read clock text {shows!r} (expected like '2:31 PM ET')")
    h, mm, ap, zone = int(m[1]), int(m[2]), m[3], ZONE_WORDS.get(m[4], m[4])
    if zone not in ZONES or not (1 <= h <= 12 and mm < 60):
        raise ValueError(f"can't read clock text {shows!r} (expected like '2:31 PM ET')")
    h = h % 12 + (12 if ap == "P" else 0)
    local = datetime.fromisoformat(date).replace(hour=h, minute=mm, tzinfo=ZoneInfo(ZONES[zone]))
    return local.astimezone(timezone.utc)


def clock_offset(flips, fps, flip_frames=2, resolution=0.01, date=config.DATE):
    """The network clock's reading at position 0, from its minute flips (see SOURCES for flip_frames/resolution).

    A flip read at p (the first frame showing minute M) puts clock(0) in [M - p, M - p + flip_frames / fps), widened
    by half the reading `resolution` on each side. -> (lo, hi) in Unix seconds; raises if the flips don't overlap
    (a cut, a skipped frame or a drifting clock)."""
    if not flips:
        raise ValueError("no clock flips")
    lows = [minute_utc(f["shows"], date).timestamp() - float(f["p"]) - resolution / 2 for f in flips]
    lo, hi = max(lows), min(low + flip_frames / fps + resolution for low in lows)
    if lo >= hi:
        raise ValueError(f"clock flips disagree by {lo - hi:.3f} s beyond {flip_frames} frames: a cut or a drifting clock")
    return lo, hi


def clock_segments(flips, fps, flip_frames=2, resolution=0.01, date=config.DATE):
    """Split a recording's flips, in position order, into runs whose intervals all intersect.

    A recording that jumps (the capture drops or repeats a stretch, moving picture and sound together) gets one clock
    offset per run; seen on Sep 16, when CNBC's Archive recording jumped 0.54 s between its 2:55 and 2:59 flips. A run
    is *confirmed* when it has at least MIN_FLIPS distinct minutes: only confirmed runs anchor landmarks, so a jump
    needs two flips after it, and a single misread flip is reported as unconfirmed instead of being taken for a jump
    (Gate 4 then fails until it is re-read or confirmed).
    -> [{"flips", "minutes", "confirmed", "idx", "p_from", "p_to", "ps", "clock_at_p0", "clock_half_width_s"}] by
    position; idx are indices into `flips`"""
    def agree(fs):
        try:
            clock_offset(fs, fps, flip_frames, resolution, date)
            return True
        except ValueError:
            return False

    if len(flips) > MAX_FLIPS:
        raise ValueError(f"{len(flips)} flips: more than the {MAX_FLIPS} the exact grouping handles")

    def minutes_of(idx):
        return len({minute_utc(flips[i]["shows"], date) for i in idx})

    # Exact, not greedy: the largest set of flips that agree (most distinct minutes, then most flips; ties to the
    # earliest) becomes a run, then the same on what's left. Greedy joining let one flip misread by a few frames
    # narrow a run and split off a false 0.04 s "jump"; order never matters here.
    left, runs = sorted(range(len(flips)), key=lambda i: float(flips[i]["p"])), []
    while left:
        best = None
        for k in range(len(left), 0, -1):
            for idx in itertools.combinations(left, k):
                if agree([flips[i] for i in idx]):
                    key = (minutes_of(idx), k)
                    if best is None or key > best[0]:
                        best = (key, idx)
        runs.append(best[1])
        left = [i for i in left if i not in best[1]]
    out = []
    for idx in runs:
        lo, hi = clock_offset([flips[i] for i in idx], fps, flip_frames, resolution, date)
        ps = sorted(float(flips[i]["p"]) for i in idx)
        out.append({"flips": len(idx), "minutes": minutes_of(idx), "confirmed": minutes_of(idx) >= MIN_FLIPS,
                    "idx": list(idx), "p_from": ps[0], "p_to": ps[-1], "ps": ps, "clock_at_p0": (lo + hi) / 2,
                    "clock_half_width_s": (hi - lo) / 2})
    return sorted(out, key=lambda s: s["p_from"])


def jumps(segments, flips):
    """Each change of confirmed run between consecutive confirmed flips, in position order: the new run's
    clock(p = 0) minus the old one's. A recording that jumps and jumps back lists both."""
    seq = sorted((float(flips[i]["p"]), r) for r, s in enumerate(segments) if s["confirmed"] for i in s["idx"])
    return [round(segments[b]["clock_at_p0"] - segments[a]["clock_at_p0"], 3)
            for (_, a), (_, b) in zip(seq, seq[1:]) if a != b]


def nearest(segments, p):
    """The confirmed run holding the flip nearest position p (by that flip, not by the run's span, so interleaved
    runs are told apart); ties go to the earlier run."""
    return min((s for s in segments if s["confirmed"]), key=lambda s: min(abs(q - p) for q in s["ps"]))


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


def off_speed(rates):
    """Onsets read at a speed other than the method's 0.25x (tools/reader.html records each onset's speed)."""
    return sorted(name for name, rate in rates.items() if rate != 0.25)


def audio_landmarks(readings, words, landmarks):
    """Landmark onsets in audio.wav: the user's readings, else Whisper's word starts (flagged)."""
    audio = readings.get("audio", {})
    read, rates = audio.get("landmarks", {}), audio.get("landmark_rates", {})
    out = {}
    for name in landmarks:
        t, n = phrase_start(words, name)
        if n != 1:
            raise ValueError(f"landmark {name!r} occurs {n} times in the transcript")
        if name in read:
            try:
                out[name] = {"p": float(read[name]), "from": "reading", "rate": rates.get(name)}
            except (TypeError, ValueError):
                raise ValueError(f"audio.wav reading for {name!r} is not a number: {read[name]!r}") from None
        else:
            out[name] = {"p": t, "from": "whisper"}
    return out


def network_anchor(net, audio, date=config.DATE):
    """One network: its readings, its clock offset, and t0 (air time of audio t = 0) from each landmark.
    A network that can't be used says why under "unusable" instead of raising, including for typos in hand
    readings (a missing key, a position typed as text, no fps for a network SOURCES doesn't know)."""
    out = {k: net.get(k) for k in ("recording", "fps", "flip_frames", "resolution")}
    out |= {"flips": net.get("flips", []), "landmarks": net.get("landmarks", {}),
            "landmark_rates": net.get("landmark_rates", {})}
    try:  # the positions first, so a typo like "abc" reads as a bad reading, not as a clock disagreement
        values = [float(f["p"]) for f in out["flips"]] + [float(p) for p in out["landmarks"].values()]
        if not all(math.isfinite(v) for v in values):  # "nan" would "agree" with every interval
            raise ValueError("a position is not a finite number")
    except KeyError as e:
        return out | {"unusable": f"reading is missing {e}"}
    except (TypeError, ValueError, AttributeError) as e:  # AttributeError: e.g. landmarks pasted as a list
        return out | {"unusable": f"bad reading: {e}"}
    try:
        minutes = {minute_utc(f["shows"], date) for f in out["flips"]}
        if len(minutes) < MIN_FLIPS:
            raise ValueError(f"{len(minutes)} distinct clock minutes read; need {MIN_FLIPS}")
        segs = clock_segments(out["flips"], net["fps"], net.get("flip_frames", 2), net.get("resolution", 0.01), date)
        if not any(s["confirmed"] for s in segs):
            raise ValueError(f"no {MIN_FLIPS} flips agree: a cut or a drifting clock between every pair")
        t0 = {k: nearest(segs, float(p))["clock_at_p0"] + float(p) - audio[k]["p"]
              for k, p in out["landmarks"].items() if k in audio}
    except KeyError as e:
        return out | {"unusable": f"reading is missing {e}"}
    except ValueError as e:  # the flips themselves: too few, or no two agree
        return out | {"unusable": str(e)}
    except (TypeError, AttributeError) as e:
        return out | {"unusable": f"bad reading: {e}"}
    if off_speed(out["landmark_rates"]):
        out["onsets_not_at_quarter_speed"] = off_speed(out["landmark_rates"])
    vals = list(t0.values())
    confirmed = [s for s in segs if s["confirmed"]]
    main = max(confirmed, key=lambda s: s["minutes"])  # the network's clock: its longest agreeing run of flips
    out |= {"distinct_minutes": len(minutes), "clock_at_p0_utc": iso(main["clock_at_p0"]), "clock_at_p0": main["clock_at_p0"],
            "clock_half_width_s": max(s["clock_half_width_s"] for s in confirmed),
            "segments": [s | {"clock_at_p0_utc": iso(s["clock_at_p0"])} for s in segs],
            # each change of run along the confirmed flips (jumps()): the new run's clock(p = 0) minus the old one's.
            # Negative means the recording's content moved later in file time (the capture repeated or stalled).
            "jumps_s": jumps(segs, out["flips"]),
            # flips in no confirmed run: a misread, or a jump with only one flip after it (read another to confirm)
            "unconfirmed_flips": [out["flips"][i] for s in segs if not s["confirmed"] for i in s["idx"]],
            "landmark_t0_utc": {k: iso(v) for k, v in t0.items()},
            "landmark_t0": t0, "t0": statistics.median(vals) if vals else None,
            "landmark_spread_s": (max(vals) - min(vals)) if len(vals) > 1 else 0.0}
    missing = sorted(set(audio) - set(t0))
    if missing:
        out["unusable"] = f"landmarks not read: {', '.join(missing)}"
    return out


def headline_check(bounds, words, room_lo, air_t0):
    """A headline comes after its words were said: room t0 < post time - phrase start, for every bound. Checked
    against room time, not air time, because a desk on a faster feed can post before a network airs the words.
    -> per kind: the tightest bound, whether the room window's earliest time is before it, and its margin."""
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
                         "margin_after_air_s": round(tightest - air_t0, 3), "consistent": bool(room_lo < tightest)}
    return out


def youtube_cross_check(offset, video, meta):
    """C-SPAN's clock offset against YouTube's start-based (S) and end-based (E) p = 0 estimates. The API's length
    is whole seconds, rounded up (1956 s for a 1955.02 s video), so E is a 1 s range. None if the saved API
    result has no live timestamps for the video (the gate then reports the cross-check as missing)."""
    live = (meta.get(video) or {}).get("live") or {}
    if "actualStartTime" not in live or "actualEndTime" not in live:
        return None
    s = datetime.fromisoformat(live["actualStartTime"].replace("Z", "+00:00")).timestamp()
    e = datetime.fromisoformat(live["actualEndTime"].replace("Z", "+00:00")).timestamp() - meta[video]["length_s"]
    return {"video": video, "S_utc": iso(s), "E_utc_range": [iso(e), iso(e + 1)],
            "clock_minus_S_s": round(offset - s, 3), "clock_minus_E_s_range": [round(offset - e - 1, 3), round(offset - e, 3)]}


def compute(readings, words, bounds=(), youtube=None, date=config.DATE):
    """The anchor and every Gate 4 check from hand readings (pure: no files)."""
    src = sources(date)
    audio = audio_landmarks(readings, words, src["landmarks"])
    # how each known recording is read (fps, flip window, resolution) comes from SOURCES, never from a stale readings
    # file; the readings supply only what was read: flips and landmarks
    known = src["networks"]
    nets = {name: network_anchor({**net, **known.get(name, {})}, audio, date)
            for name, net in readings.get("networks", {}).items()}
    usable = {k: v for k, v in nets.items() if "unusable" not in v}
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
    good_day = air_t0 + audio[src["landmarks"][0]]["p"]
    heads = headline_check(bounds, words, room[0], air_t0)
    result |= {"air_t0_utc": iso(air_t0), "air_t0": air_t0, "air_t0_et": et(air_t0),
               "network_spread_s": round(spread, 3),
               "room_t0_window_utc": [iso(room[0]), iso(room[1])], "room_t0_window": list(room),
               "room_delay_assumed_s": list(ROOM_DELAY_S),
               "good_day_air_utc": iso(good_day), "good_day_air_et": et(good_day), "headline_bounds": heads}
    cspan = next((v for v in usable.values() if (v["recording"] or "").startswith("youtube:")), None)
    check = youtube_cross_check(cspan["clock_at_p0"], cspan["recording"][8:], youtube) if cspan and youtube else None
    if check:
        result["youtube_cross_check"] = check
    slow = {name: v["onsets_not_at_quarter_speed"] for name, v in nets.items() if "onsets_not_at_quarter_speed" in v}
    audio_slow = off_speed({k: a["rate"] for k, a in audio.items() if a.get("rate") is not None})
    if audio_slow:
        slow["audio.wav"] = audio_slow
    if slow:
        result["onsets_not_at_quarter_speed"] = slow  # reported, not gated: C-SPAN's hand readings carry no speed
    lo_et = datetime.fromisoformat(date).replace(hour=14, minute=30, tzinfo=config.ET).timestamp()
    result["gate"] = {
        "networks": len(usable) >= MIN_NETWORKS,
        "audio_landmarks_read": all(a["from"] == "reading" for a in audio.values()),
        "no_cuts": all(v["landmark_spread_s"] <= MAX_LANDMARK_SPREAD_S for v in usable.values()),
        "networks_agree": spread <= MAX_NETWORK_SPREAD_S,
        "x_headlines_hold": heads.get("x_post", {}).get("consistent", False),  # no X bounds checked: not held
        "coarse_bound": lo_et <= good_day <= lo_et + 15 * 60,
        "youtube_cross_check_recorded": "youtube_cross_check" in result,
        # a flip no other flip confirms is a misread to re-read, or a jump to confirm with the next minute: until
        # then it is left out, and a real jump under 0.5 s after it would move the anchor with every other check green
        "all_flips_confirmed": all(not v["unconfirmed_flips"] for v in usable.values()),
    }
    return result


def template(date=config.DATE):
    """The readings file to fill in (tools/READING.md)."""
    nets = {name: {"recording": net["recording"], "flips": [], "landmarks": {}}
            for name, net in sources(date)["networks"].items()}
    return {"read_by": "", "read_utc": "", "notes": "", "audio": {"landmarks": {}}, "networks": nets}


def input_paths(date=config.DATE):
    raw, out = config.RAW / date, config.DERIVED / date
    return {"anchor_readings": raw / "anchor_readings.json", "official_words": out / "official_words.parquet",
            "headline_bounds": raw / "headline_bounds.json", "youtube_start_test": raw / "youtube_start_test.json"}


def load_inputs(date=config.DATE):
    """(readings, official words, headline bounds, saved YouTube API result) for compute(); reads, never writes.
    A missing bounds file gives no bounds (the X gate then fails); a missing API result skips the S/E check."""
    p = input_paths(date)
    bounds = json.loads(p["headline_bounds"].read_text())["bounds"] if p["headline_bounds"].exists() else []
    youtube = json.loads(p["youtube_start_test"].read_text()) if p["youtube_start_test"].exists() else None
    return json.loads(p["anchor_readings"].read_text()), pd.read_parquet(p["official_words"]), bounds, youtube


def log_readings(date=config.DATE):
    """Log the hand readings in MANIFEST.json, but only when they changed, so unchanged reruns leave it alone."""
    path = input_paths(date)["anchor_readings"]
    sha = fetch.sha256(path)
    manifest = path.with_name("MANIFEST.json")
    logged = json.loads(manifest.read_text()).get(path.name, {}) if manifest.exists() else {}
    if logged.get("sha256") != sha:
        fetch.record(date, path.name, sha256=sha, bytes=path.stat().st_size,
                     source="hand readings (tools/READING.md); re-logged when they change",
                     fetched_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))


def build(date=config.DATE):
    result = compute(*load_inputs(date), date=date)
    log_readings(date)  # hand readings change as they're made: log the version this anchor used
    result["inputs"] = {name: fetch.sha256(p) if p.exists() else None for name, p in input_paths(date).items()}
    fetch.write_atomic(config.derived_dir(date) / "anchor.json", json.dumps(result, indent=2, allow_nan=False) + "\n")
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
        fetch.write_atomic(path, json.dumps(template(args.date), indent=2) + "\n")
        fetch.record(args.date, path.name, sha256=fetch.sha256(path), bytes=path.stat().st_size,
                     source="hand readings template", fetched_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        print(path)
        return
    r = build(args.date)
    for name, v in r["networks"].items():
        if "unusable" in v:
            print(f"{name}: not used ({v['unusable']})")
    for name, words_ in r.get("onsets_not_at_quarter_speed", {}).items():
        print(f"{name}: onsets not read at 0.25x: {', '.join(words_)}")
    for name, v in r["networks"].items():
        for f in v.get("unconfirmed_flips", []):
            print(f"{name}: flip {f['shows']} at {f['p']} agrees with no other flip: a misread, or a jump in the "
                  "recording; read the next minute's flip to confirm a jump")
    print(json.dumps({k: r.get(k) for k in ("air_t0_utc", "uncertainty_s", "network_spread_s", "room_t0_window_utc",
                                            "good_day_air_et", "gate")}, indent=2))


if __name__ == "__main__":
    main()
