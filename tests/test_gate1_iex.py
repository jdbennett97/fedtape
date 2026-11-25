"""Gate 1 checks on the real decoded IEX data (skipped until `uv run python iex.py` has run).

uv run pytest tests/test_gate1_iex.py -s   # -s prints the coverage report
"""
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

import config
from instruments import INSTRUMENTS

DERIVED = config.DERIVED / config.DATE
SYMBOLS = [s for s, src in INSTRUMENTS.items() if src == "iex_hist"]
# Funds the trade-gap coverage limit doesn't apply to, each with its written reason (Gate rule: pass, or explain)
COVERAGE_EXCEPTIONS = {
    "TIP": "user decision 2026-11-25: median IEX trade gap 5.32 s, but the main line is the quote (Open decision 6), "
           "valid 100% of the time, with 0 of 72 moves stale",
}
S = 10**9


def utc_ns(h, m):
    """A hand-typed UTC time on the event date: only for checking config's New York -> UTC conversion."""
    return int(datetime.fromisoformat(config.DATE).replace(hour=h, minute=m, tzinfo=timezone.utc).timestamp()) * S


def load(kind, sym):
    try:
        return pd.read_parquet(DERIVED / f"{kind}_{sym}_iex.parquet")
    except FileNotFoundError:
        pytest.skip(f"{kind}_{sym}_iex.parquet not built yet (uv run python iex.py)")


def test_window_is_built_from_new_york_time():
    assert config.WINDOW_NS == (utc_ns(17, 45), utc_ns(20, 0))  # 1:45 and 4:00 PM EDT
    assert config.window_ns(config.DATE) == config.WINDOW_NS
    dec = int(datetime(2026, 12, 9, tzinfo=timezone.utc).timestamp()) * S
    assert config.window_ns("2026-12-09") == (dec + (18 * 60 + 45) * 60 * S, dec + 21 * 3600 * S)  # EST: UTC-5
    assert config.ns(config.STATEMENT_ET) == utc_ns(18, 0)
    assert config.ns(config.PRESSER_ET) == utc_ns(18, 30)


@pytest.mark.parametrize("sym", SYMBOLS)
def test_timestamps(sym):
    for kind in ("trades", "quotes"):
        df = load(kind, sym)
        ts = df.ts_utc_ns
        assert ts.dtype == "int64" and ts.is_monotonic_increasing and len(df) > 0, kind
        first, last = pd.to_datetime([ts.iloc[0], ts.iloc[-1]], utc=True)
        lo, hi = pd.to_datetime(list(config.WINDOW_NS), utc=True)
        assert lo <= first and last < hi, (kind, first, last)


@pytest.mark.parametrize("sym", SYMBOLS)
def test_clock_sanity_statement_burst(sym):
    ts = pd.concat([load("trades", sym).ts_utc_ns, load("quotes", sym).ts_utc_ns])
    per_min = (ts // (60 * S)).value_counts()
    statement_min = config.ns(config.STATEMENT_ET) // (60 * S)
    before = per_min.reindex(range(config.WINDOW_NS[0] // (60 * S), statement_min), fill_value=0)
    at = per_min.get(statement_min, 0)
    print(f"\n{sym}: {at} events in the 2:00 PM minute vs median {before.median():.0f}/min for 1:45-1:59")
    assert at >= 3 * before.median(), (at, before.median())


@pytest.mark.parametrize("sym", SYMBOLS)
def test_iex_coverage(sym):
    lo = config.ns(config.PRESSER_ET)  # 2:30-3:05 PM ET
    hi = lo + 35 * 60 * S
    t = load("trades", sym).ts_utc_ns
    q = load("quotes", sym).ts_utc_ns
    t, q = t[(t >= lo) & (t < hi)], q[(q >= lo) & (q < hi)]
    secs = (hi - lo) // S
    gaps_s = t.diff().dropna() / S
    report = {
        "trades": len(t), "quote_updates": len(q),
        "seconds_with_trade": round((t // S).nunique() / secs, 3),
        "seconds_with_quote": round((q // S).nunique() / secs, 3),
        "median_trade_gap_s": round(gaps_s.median(), 3) if len(gaps_s) else None,
        "p90_trade_gap_s": round(gaps_s.quantile(0.9), 3) if len(gaps_s) else None,
    }
    # Report only (the gate decision is the user's): share of seconds whose last trade is >5 s old, i.e. Step 5 `stale`.
    all_t = load("trades", sym).ts_utc_ns.values
    ends = np.arange(lo // S + 1, hi // S + 1) * S
    i = np.searchsorted(all_t, ends, side="right") - 1
    age = np.where(i >= 0, ends - all_t[np.maximum(i, 0)], 10 * S)  # no earlier trade counts as stale
    report["share_seconds_stale_gt5s"] = round(float((age > 5 * S).mean()), 3)
    print(f"\n{sym} 2:30-3:05 PM coverage: {json.dumps(report)}")
    if sym in COVERAGE_EXCEPTIONS:
        # the exception holds only while what it rests on holds: the quote, the main line, valid at every bar close
        # on air, and no move stale
        print(f"{sym}: trade-gap limit not applied ({COVERAGE_EXCEPTIONS[sym]})")
        try:
            s = json.loads((DERIVED / "bars_stats.json").read_text())["instruments"][sym]
        except (FileNotFoundError, KeyError):
            pytest.skip(f"bars_stats.json has no {sym} yet (uv run python bars.py)")
        assert s["on_air"]["share_bars_valid_quote"] == 1.0 and s["all_answers"]["stale"] == 0, (sym, s["on_air"])
        return
    assert report["median_trade_gap_s"] is not None and report["median_trade_gap_s"] <= 5


def test_coverage_exceptions_are_listed_funds():
    assert set(COVERAGE_EXCEPTIONS) <= set(SYMBOLS)


def test_no_lost_messages_in_window():
    try:
        stats = json.loads((DERIVED / "iex_decode_stats.json").read_text())
    except FileNotFoundError:
        pytest.skip("iex_decode_stats.json not built yet")
    print(f"\ndecode stats: {stats}")
    assert stats["window_segments"] > 0  # the stats file describes the same build as the parquet files
    assert stats["trades"] == sum(len(load("trades", s)) for s in SYMBOLS)
    assert stats["quotes"] == sum(len(load("quotes", s)) for s in SYMBOLS)
    assert stats["seq_gaps"] == 0, "IEX-TP sequence gaps: messages missing from the capture"  # KeyError = old build
    assert stats["duplicate_segments"] == stats["overlapping_segments"] == stats["malformed_segments"] == 0
    assert stats["read_until_utc_ns"] == config.WINDOW_NS[1] + 10 * S  # trade breaks after this are not applied
    # IEX's feed was really read past the window end, for every symbol at once (the decoder once stopped by the
    # capture clock, 37 s ahead of IEX's, and silently lost the window's last 37 s)
    assert stats["last_send_utc_ns"] >= config.WINDOW_NS[1], pd.Timestamp(stats["last_send_utc_ns"], tz="UTC")
