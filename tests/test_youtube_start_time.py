"""Gate 0: the Step 4 anchor VODs are live recordings, and the YouTube Data API agrees with the watch pages.

Run: uv run --env-file .env pytest tests/test_youtube_start_time.py
"""
import hashlib
import json
import os
import re
import urllib.parse
import urllib.request
from datetime import datetime, timezone

import pytest

import config
import fetch

DATE = config.DATE
PRESSER_SCHEDULED = config.PRESSER_ET  # built from New York time, never typed in as UTC
# id: (network, actualStartTime, actualEndTime, length_s), read from the watch pages on 2026-09-24 by hand
# (Step 4 now anchors on on-screen clocks; these VODs remain Gate 0's check and C-SPAN's S/E cross-check)
ANCHORS = {
    "r6tix5NqUK4": ("C-SPAN", "2026-09-16T18:28:21Z", "2026-09-16T19:00:42Z", 1955),
    "Nkmrr7P5gW4": ("CNBC", "2026-09-16T18:26:27Z", "2026-09-16T19:00:35Z", 2065),
    "2zbuiegKwUg": ("FOX", "2026-09-16T18:27:06Z", "2026-09-16T19:01:57Z", 2090),  # FOX 4 Dallas-Fort Worth
    "LfcsX7VrDu0": ("FOX", "2026-09-16T18:27:20Z", "2026-09-16T19:01:55Z", 2075),  # FOX 7 Austin: same network
    "hz1_cR1A4kM": ("RSBN", "2026-09-16T18:28:39Z", "2026-09-16T19:01:32Z", 2000),
}
FED_UPLOAD = "ELU3u2Ny7r0"  # the Fed's own Sep 16 video: an upload, audio source only
FED_LIVE_2025 = "u0V3gnOjOi0"  # known live case: mismatch +24 s
AP_TRIMMED = "3Jxbm_nT878"  # known trimmed case: 1729 s long against an 8372 s span
TRIM_LIMIT_S = 30


def seconds(iso_duration):
    h, m, s = re.fullmatch(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", iso_duration).groups()
    return 3600 * int(h or 0) + 60 * int(m or 0) + int(s or 0)


def utc(ts):
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def live(v):
    d = v["live"] or {}
    return "actualStartTime" in d and "actualEndTime" in d


def mismatch(v):
    d = v["live"]
    return v["length_s"] - (utc(d["actualEndTime"]) - utc(d["actualStartTime"])).total_seconds()


def save(result, params):
    """Write the API result once to data/raw/<date>/ and log it in MANIFEST.json (never the key)."""
    path = fetch.raw_dir(DATE) / "youtube_start_test.json"
    if path.exists():
        return
    data = (json.dumps(result, indent=2, sort_keys=True) + "\n").encode()
    path.write_bytes(data)  # bytes, so Windows can't turn \n into \r\n after we've hashed it
    fetch.record(DATE, path.name, sha256=hashlib.sha256(data).hexdigest(), source=params,
                 fetched_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))


def query(key):
    ids = [*ANCHORS, FED_UPLOAD, FED_LIVE_2025, AP_TRIMMED]
    params = {"endpoint": "youtube/v3/videos", "part": "liveStreamingDetails,contentDetails", "id": ",".join(ids)}
    q = urllib.parse.urlencode({"part": params["part"], "id": params["id"], "key": key})
    with urllib.request.urlopen(f"https://www.googleapis.com/youtube/v3/videos?{q}", timeout=30) as r:
        items = json.load(r)["items"]
    result = {v["id"]: {"length_s": seconds(v["contentDetails"]["duration"]),
                        "live": v.get("liveStreamingDetails")} for v in items}
    for v in result.values():
        v["mismatch_s"] = mismatch(v) if live(v) else None
    return result, params


@pytest.fixture(scope="module")
def videos():
    key = os.environ.get("YOUTUBE_API_KEY")
    if not key:  # no key: check the saved API result (Step 4's source of truth) instead of skipping
        saved = fetch.raw_dir(DATE) / "youtube_start_test.json"
        return json.loads(saved.read_text()) if saved.exists() else pytest.skip("no YOUTUBE_API_KEY and no saved result")
    result, params = query(key)
    save(result, params)
    return result


def test_every_video_returned(videos):
    assert set(videos) == {*ANCHORS, FED_UPLOAD, FED_LIVE_2025, AP_TRIMMED}


@pytest.mark.parametrize("vid", ANCHORS)
def test_api_matches_watch_page(videos, vid):
    _, start, end, length = ANCHORS[vid]
    v = videos[vid]
    assert live(v), f"{vid} has no live start/end times"
    assert abs((utc(v["live"]["actualStartTime"]) - utc(start)).total_seconds()) <= 1
    assert abs((utc(v["live"]["actualEndTime"]) - utc(end)).total_seconds()) <= 1
    assert abs(v["length_s"] - length) <= 1


def test_fed_upload_has_no_live_times(videos):
    assert not live(videos[FED_UPLOAD])


def test_known_cases(videos):
    assert abs(videos[FED_LIVE_2025]["mismatch_s"] - 24) <= 1  # live, but length != span: start time alone isn't a ±1 s anchor
    assert abs(videos[AP_TRIMMED]["mismatch_s"]) > TRIM_LIMIT_S  # trimmed after the stream: must be rejected


def test_gate0_three_networks_including_fox(videos):
    accepted = {net for vid, (net, *_) in ANCHORS.items()
                if live(videos[vid])
                and abs(videos[vid]["mismatch_s"]) <= TRIM_LIMIT_S
                and utc(videos[vid]["live"]["actualStartTime"]) < PRESSER_SCHEDULED}
    assert len(accepted) >= 3 and "FOX" in accepted, accepted
    assert min(abs(videos[v]["mismatch_s"]) for v in ("2zbuiegKwUg", "LfcsX7VrDu0") if live(videos[v])) <= 1, \
        "no FOX referee (length matches span)"
