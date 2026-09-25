"""The event v0 studies. Times are built from America/New_York wall clock, never typed in as UTC."""
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent  # data paths never depend on the working directory
RAW, DERIVED = ROOT / "data/raw", ROOT / "data/derived"
ET = ZoneInfo("America/New_York")
DATE = "2026-09-16"
WINDOW_ET = (datetime(2026, 9, 16, 13, 45, tzinfo=ET), datetime(2026, 9, 16, 16, 0, tzinfo=ET))  # 1:45–4:00 PM ET
STATEMENT_ET = datetime(2026, 9, 16, 14, 0, tzinfo=ET)
CHAIR, MODERATOR = "CHAIRMAN WARSH", "MICHELLE SMITH"  # speaker labels as printed in the transcript
VIDEO_SECONDS = 1723  # the Fed's video (ELU3u2Ny7r0) length_s in youtube_start_test.json


def ns(dt):
    """Whole-second aware datetime -> int ns since the epoch (UTC)."""
    return int(dt.timestamp()) * 10**9


WINDOW_NS = tuple(ns(t) for t in WINDOW_ET)
