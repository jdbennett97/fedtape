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
PRESSER_ET = datetime(2026, 9, 16, 14, 30, tzinfo=ET)  # scheduled start of the press conference
CHAIR, MODERATOR = "CHAIRMAN WARSH", "MICHELLE SMITH"  # speaker labels as printed in the transcript


def derived_dir(date):
    """data/derived/<date>/, created if needed (the derived-side twin of fetch.raw_dir)."""
    d = DERIVED / date
    d.mkdir(parents=True, exist_ok=True)
    return d


def ns(dt):
    """Whole-second aware datetime -> int ns since the epoch (UTC)."""
    return int(dt.timestamp()) * 10**9


def window_ns(date=DATE):
    """The decode and bar window on any event date: 1:45-4:00 PM New York time (the 2:00 PM statement through the
    close), as int ns UTC. FOMC days keep this schedule, so only the date changes."""
    day = datetime.fromisoformat(date)
    return tuple(ns(day.replace(hour=t.hour, minute=t.minute, tzinfo=ET)) for t in WINDOW_ET)


WINDOW_NS = window_ns(DATE)
