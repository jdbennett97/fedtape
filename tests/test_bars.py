"""Step 5 / Gate 5: the quote midpoint, the trade filter, 1-second bars and the moves.

uv run pytest tests/test_bars.py -s   # -s prints the Gate 5 report on the real data
"""
import json

import numpy as np
import pandas as pd
import pytest

import bars
import config
from instruments import INSTRUMENTS

S = 10**9
T = 1_789_583_400 * S  # 18:30:00 UTC on the event day, a whole second
OUT = config.DERIVED / config.DATE


def ns(t):
    return T + round(t * S)


def quotes(*rows):
    """(t_s, bid, ask[, bid_size[, ask_size[, flags]]]), t_s relative to T; sizes default to 100 and flags to 0."""
    full = [(*r, *(100, 100, 0)[len(r) - 3:]) for r in rows]
    return pd.DataFrame({"ts_utc_ns": [ns(r[0]) for r in full], "symbol": "TLT",
                         "bid_size": [r[3] for r in full], "bid": [r[1] for r in full], "ask": [r[2] for r in full],
                         "ask_size": [r[4] for r in full], "quote_flags": [r[5] for r in full], "source": "IEX"})


def trades(*rows):
    """(t_s, price[, size[, sale_flags]]), t_s relative to T; size defaults to 100 and sale_flags to 0."""
    full = [(*r, *(100, 0)[len(r) - 2:]) for r in rows]
    return pd.DataFrame({"ts_utc_ns": [ns(r[0]) for r in full], "price": [r[1] for r in full],
                         "size": [r[2] for r in full], "symbol": "TLT", "source": "IEX",
                         "sale_flags": [r[3] for r in full], "trade_id": range(len(full))})


def answer(t0_s=0.0, end_s=1000.0, *more):
    """Chair answers as (t0_s, end_s) pairs, turns numbered 0, 1, ..."""
    pairs = [(t0_s, end_s), *more]
    return pd.DataFrame({"turn": range(len(pairs)), "t0_ns": [ns(a) for a, _ in pairs],
                         "end_ns": [ns(b) for _, b in pairs], "first_word_method": "matched"})


NO_TRADES = trades((-1000, 1.0)).iloc[:0]
NO_QUOTES = quotes((-1000, 1.0, 1.01)).iloc[:0]


def test_quote_bars():
    q = quotes((1.5, 100.00, 100.02), (1.7, 100.01, 100.02),
               (3.2, 100.05, 100.03), (3.4, 0.0, 100.03),  # crossed, then one-sided: invalid
               (4.0, 100.10, 100.11, 100, 100, 0x80))  # halted: invalid, and at a bar close
    b = bars.bars(bars.Prices(NO_TRADES, q), T, T + 5 * S)
    assert list(b.ts_close) == list(pd.to_datetime([T + k * S for k in range(1, 6)], utc=True))
    assert np.isnan(b.mid[0]) and not b.quote_valid[0] and b.n_quotes[0] == 0  # no quote before the first
    assert list(b.mid[1:]) == [100.015] * 4  # invalid quotes never change the mid; it carries over
    assert list(b.quote_valid) == [False, True, True, False, False]  # the standing message decides validity
    assert list(b.n_quotes) == [0, 2, 0, 2, 1]  # the 4.0 s quote is in [4, 5), not [3, 4)
    assert list(b.spread_c[1:]) == [1.0] * 4
    assert np.allclose(b.quote_age_s[1:], [0.3, 1.3, 0.6, 1.0])


@pytest.mark.parametrize("bad", [(101.00, 100.99, 100, 100, 0), (101.00, 101.00, 100, 100, 0),  # crossed, locked
                                 (0.0, 101.01, 100, 100, 0), (101.00, 0.0, 100, 100, 0),  # one-sided
                                 (101.00, 101.01, 0, 100, 0), (101.00, 101.01, 100, 0, 0),  # zero size
                                 (101.00, 101.01, 100, 100, 0x80), (101.00, 101.01, 100, 100, 0x40)])  # halt, session
def test_invalid_quote_does_not_change_mid(bad):
    p = bars.Prices(NO_TRADES, quotes((0.5, 100.00, 100.01), (1.0, *bad)))
    assert p.mid2([ns(2.0)])[0] == 2 * 1_000_050  # still (100.00 + 100.01) / 2, in 1/10,000 dollars
    assert not p.quote([ns(2.0)])[4][0]


def test_trade_bars():
    t = trades((1.2, 100.00, 200), (1.6, 100.05), (2.0, 100.07), (3.5, 99.90, 300))
    b = bars.bars(bars.Prices(t, NO_QUOTES), T, T + 5 * S)
    assert np.isnan(b["last"][0]) and not b.filled[0]  # before the first trade: NaN, not filled
    assert list(b["last"][1:]) == [100.05, 100.07, 99.90, 99.90]  # a trade at 2.0 s is in the bar closing at 3 s
    assert list(b.volume) == [0, 300, 100, 300, 0]
    assert list(b["count"]) == [0, 2, 1, 1, 0]
    assert list(b.filled) == [False, False, False, False, True]


def test_condition_flags():
    t = trades((1.0, 100.00), (1.5, 150.00, 5, 0xB0), (1.6, 50.00, 100, 0x40),  # odd lot (+ISO, TTE), extended hours
               (3.0, 100.01, 100, 0x80), (3.1, 100.02, 100, 0x10), (3.2, 100.03, 100, 0x08))  # ISO, TTE, cross
    assert list(bars.price_eligible(t)) == [True, False, False, True, True, True]
    assert bars.volume_eligible(t).all()
    b = bars.bars(bars.Prices(t, NO_QUOTES), T, T + 4 * S)
    assert b["last"][1] == 100.00  # the outlier prints don't set the last price...
    assert b.volume[1] == 205 and b["count"][1] == 3  # ...but count in volume
    assert b["last"][3] == 100.03
    print(f"\nexcluded fraction in this list: {(~bars.price_eligible(t)).mean():.3f}")


def test_bar_with_only_excluded_trades_is_filled():
    b = bars.bars(bars.Prices(trades((0.5, 100.00), (1.5, 150.00, 5, 0x20)), NO_QUOTES), T, T + 2 * S)
    assert (b["last"][1], b.volume[1], b["count"][1], b.filled[1]) == (100.00, 5, 1, True)


def test_condition_columns_are_required():
    # a reader that drops or renames them must fail, not let odd lots set the price or halted quotes set the mid
    with pytest.raises(ValueError, match="sale_flags"):
        bars.price_eligible(trades((0.5, 100.00), (1.5, 100.01, 5, 0x20)).drop(columns="sale_flags"))
    with pytest.raises(ValueError, match="quote_flags"):
        bars.valid_quotes(quotes((0.5, 100.00, 100.01, 100, 100, 0x80)).drop(columns="quote_flags"))
    assert list(quotes((0, 100.00, 100.01, 200)).iloc[0][["bid_size", "ask_size", "quote_flags"]]) == [200, 100, 0]


def test_no_lookahead():
    q = quotes((-0.5, 99.99, 100.01), (0.1, 104.99, 105.01))
    t = trades((-0.5, 100.00), (0.1, 105.00))
    m = bars.moves(bars.Prices(t, q), answer(), 0.001, horizons=(10,))
    assert m.base_mid[0] == 100.00 and m.trade_base[0] == 100.00


def test_tie_rules():
    q = quotes((-1.0, 99.99, 100.01), (0.0, 100.99, 101.01), (0.0, 101.04, 101.06))  # two rows at one ns
    t = trades((0.0, 101.00))
    p = bars.Prices(t, q)
    m = bars.moves(p, answer(), 0.001, horizons=(10,))
    assert m.base_mid[0] == 101.05  # a quote stamped at t is public at t; at one ns the last row (feed order) wins
    assert list(bars.trade_sides(p)) == ["above_ask"]  # the trade is compared with the quote strictly before it


def test_moves_record_whether_each_ends_standing_quote_is_valid():
    """The page tells a quote that only went quiet (valid, just old) from an unusable one by these columns."""
    q = quotes((-20, 99.99, 100.01), (5, 100.00, 100.02, 100, 100, 0x80), (40, 100.00, 100.02))  # halted from 5 s
    m = bars.moves(bars.Prices(NO_TRADES, q), answer(), 0.001, horizons=(10, 50))
    assert list(m.base_quote_valid) == [True, True] and list(m.end_quote_valid) == [False, True]
    assert list(m.stale) == [True, True]  # 20 s old at the start: stale either way; the end at +10 s is unusable


def test_trade_line_takes_a_trade_stamped_at_t():
    t = trades((-1, 99.00), (0, 100.00), (9, 100.50), (10, 101.00))
    m = bars.moves(bars.Prices(t, quotes((0, 100.00, 100.01))), answer(), 0.001, horizons=(10,))
    assert (m.trade_base[0], m.trade_end[0], m.trade_move_c[0]) == (100.00, 101.00, 100.0)


def test_trade_sides():
    q = quotes((0.0, 100.00, 100.02))
    t = trades((-1.0, 100.00), (1, 99.99), (1, 100.00), (1, 100.005), (1, 100.01), (1, 100.02), (1, 100.03))
    assert list(bars.trade_sides(bars.Prices(t, q))) == ["no_quote", "below_bid", "bid", "inside", "mid", "ask",
                                                         "above_ask"]
    one_sided = quotes((0.0, 100.00, 100.02), (0.5, 0.0, 100.02))  # the standing quote at 1 s is invalid
    assert list(bars.trade_sides(bars.Prices(trades((1, 99.95)), one_sided))) == ["no_quote"]


def test_moves():
    q = quotes((0, 100.00, 100.01), (10, 100.03, 100.04), (30, 99.97, 99.99),  # a 2-cent spread at +30
               (60, 100.10, 100.11), (114, 100.20, 100.21))  # then nothing for 6 s before +120
    t = trades((-1, 100.00), (9, 100.03), (29.5, 99.98), (59, 100.10), (113, 100.20))  # 7 s old at +120
    m = bars.moves(bars.Prices(t, q), answer(end_s=45), uncertainty_s=6.0)
    assert list(m.h_s) == [10, 30, 60, 120]
    assert list(m.move_c) == [3.0, -2.5, 10.0, 20.0]
    assert np.allclose(m.move_bp, [0.03, -0.025, 0.10, 0.20] / np.float64(100.005) * 10_000)
    assert list(m.stale) == [False, False, False, True]
    assert list(m.wide) == [False, True, False, False]
    assert list(m.trade_move_c) == [3.0, -2.0, 10.0, 20.0]
    assert list(m.trade_stale) == [False, False, False, True]
    assert list(m.crosses_next_turn) == [False, False, True, True]
    assert list(m.below_anchor_resolution) == [True, False, False, False]  # 2 x 6 s = 12 s
    assert ((m.move_lo_c <= m.move_c) & (m.move_c <= m.move_hi_c)).all()
    assert (m.reason == "").all()


def test_moves_two_answers():
    q = quotes((0, 100.00, 100.01), (10, 100.03, 100.04), (500, 100.10, 100.11), (530, 100.20, 100.21))
    m = bars.moves(bars.Prices(NO_TRADES, q), answer(0, 100, (500, 600)), 0.001, horizons=(10, 30))
    assert list(zip(m.turn, m.h_s)) == [(0, 10), (0, 30), (1, 10), (1, 30)]
    assert list(m.move_c) == [3.0, 3.0, 0.0, 10.0]


def test_old_baseline_trade_sets_trade_stale():
    t = trades((-7, 100.00), (9, 100.03), (29, 100.03), (59, 100.03), (119, 100.03))  # every endpoint trade is fresh
    m = bars.moves(bars.Prices(t, quotes((0, 100.00, 100.01))), answer(), 0.001)
    assert m.trade_stale.all() and (m.trade_base_age_s == 7).all() and (m.trade_end_age_s == 1).all()


def test_stale_rules():
    halted = quotes((0, 100.00, 100.01), (9, 100.00, 100.01, 100, 100, 0x80))  # standing message invalid at +10
    m = bars.moves(bars.Prices(NO_TRADES, halted), answer(), 0.001, horizons=(10,))
    assert m.stale[0] and m.end_mid[0] == 100.005 and m.end_quote_age_s[0] == 1
    edge = bars.Prices(trades((0, 100.00), (5, 100.02)), quotes((0, 100.00, 100.01), (5, 100.02, 100.03)))
    m = bars.moves(edge, answer(), 0.001, horizons=(10,))  # exactly 5 s old at the endpoint: not stale
    assert (m.end_quote_age_s[0], m.trade_end_age_s[0]) == (5, 5) and not m.stale[0] and not m.trade_stale[0]


def test_whole_second_horizons_only():
    with pytest.raises(ValueError, match="whole seconds"):
        bars.moves(bars.Prices(NO_TRADES, quotes((0, 100.00, 100.01))), answer(), 0.001, horizons=(0.5, 10))


def test_stale_without_quote():
    m = bars.moves(bars.Prices(NO_TRADES, quotes((5, 100.00, 100.01))), answer(), 0.001, horizons=(10,))
    assert np.isnan(m.move_c[0]) and m.stale[0] and m.wide[0] and m.trade_stale[0]
    assert m.reason[0] == "no valid quote at or before t0"


def test_anchor_range():
    # with u = 1 s and h = 10 s the move is +2 c for s in [-1, -0.8), +4 c in [-0.8, 0.3), -2 c in [0.3, 0.5)
    # and -4 c in [0.5, 1]
    base = [(-2, 100.00, 100.01), (0.5, 100.02, 100.03), (9.2, 100.04, 100.05), (10.3, 99.98, 99.99)]
    m = bars.moves(bars.Prices(NO_TRADES, quotes(*base)), answer(), uncertainty_s=1.0, horizons=(10,))
    assert m.move_c[0] == 4.0
    assert (m.move_lo_c[0], m.move_hi_c[0]) == (-4.0, 4.0)
    # an extra quote (mid 100.105) at exactly t0 + u is a baseline at s = +u (-12 c); 1 ms later it is not (-4 c).
    # Either way it is the standing quote at t0 + 9 s, so s in [-1, -0.8) now gives +10 c.
    for extra, want in [((), (-4.0, 4.0)), ((1.0, 100.10, 100.11), (-12.0, 10.0)),
                        ((1.001, 100.10, 100.11), (-4.0, 10.0))]:
        p = bars.Prices(NO_TRADES, quotes(*sorted([*base, *([extra] if extra else [])])))
        lo, hi = bars.anchor_ranges(p, [T], [10 * S], S)
        s = np.arange(-1000, 1001) * 10**6  # brute force on a 1 ms grid agrees
        brute = p.mid2(T + 10 * S + s) - p.mid2(T + s)
        assert (lo[0], hi[0]) == (brute.min(), brute.max()), extra
        assert (lo[0] / 200, hi[0] / 200) == want, extra  # doubled-mid units -> cents
    # through moves(), the 1.001 s quote pins the half-width: 2u or 1.4u would give (-12, 10), u/2 (-4, 4)
    m = bars.moves(p, answer(), uncertainty_s=1.0, horizons=(10,))
    assert (m.move_lo_c[0], m.move_hi_c[0]) == (-4.0, 10.0)


def test_answers_and_anchor_ns():
    base = 1_789_583_421_913_000_000
    assert bars.anchor_ns(1789583421.913) == bars.anchor_ns(np.float64(1789583421.913)) == base
    w = pd.DataFrame({"turn": [0, 0, 1, 2, 2], "role": ["chair", "chair", "reporter", "chair", "chair"],
                      "t_audio_start": [1.0, 2.0, 3.0, 4.25, 5.0], "t_audio_end": [2.75, 2.5, 3.5, 4.5, 5.75],
                      "method": ["matched", "matched", "matched", "interpolated", "matched"]})
    a = bars.answers(w, 1789583421.913)
    assert list(a.turn) == [0, 2]
    assert list(a.t0_ns) == [base + 1 * S, base + 4_250_000_000]
    assert list(a.end_ns) == [base + 2_750_000_000, base + 5_750_000_000]  # turn 0's first word overlaps past its last
    assert list(a.first_word_method) == ["matched", "interpolated"]


@pytest.mark.parametrize("anchor", [{}, {"gate": {}}, {"gate": {"networks": True, "no_cuts": False}}])
def test_anchor_must_pass_gate4(anchor):
    with pytest.raises(ValueError, match="Gate 4"):
        bars.check_anchor(anchor)
    assert bars.check_anchor({"gate": {"networks": True}}) == {"gate": {"networks": True}}


@pytest.mark.parametrize("case", ["no_trades", "all_quotes_halted", "no_quotes"])
def test_compute_with_missing_data_still_reports(case):
    w = pd.DataFrame({"turn": [0, 1, 2], "role": ["chair", "reporter", "chair"], "t_audio_start": [1.0, 20.0, 40.0],
                      "t_audio_end": [19.0, 39.0, 60.0], "method": "matched"})
    q = quotes((0, 100.00, 100.01), (30, 100.02, 100.03))
    t = trades((0.5, 100.00), (31, 100.02))
    if case == "no_trades":
        t = NO_TRADES
    elif case == "all_quotes_halted":
        q = q.assign(quote_flags=0x80)
    else:
        q = NO_QUOTES
    b, m, s = bars.compute(t, q, w, {"air_t0": T / S, "uncertainty_s": 1.0}, window_ns=(T, T + 200 * S))
    json.dumps(s, allow_nan=False)  # the build writes this; one bad instrument must not stop it
    assert len(b) == 200 and len(m) == 8
    if case != "no_trades":
        assert (m.reason == "no valid quote at or before t0").all() and len(s["missing_moves"]) == 8


def test_window_must_be_whole_seconds():
    with pytest.raises(ValueError):
        bars.bars(bars.Prices(NO_TRADES, NO_QUOTES), T + 1, T + 5 * S)


def test_gate5():
    paths = bars.input_paths()
    if not all(p.exists() for p in paths.values()):
        pytest.skip("Step 5 inputs not built yet (iex.py, align.py, anchor.py)")
    anchor = json.loads(paths["anchor"].read_text())
    words = pd.read_parquet(paths["official_words"])
    for sym, src in INSTRUMENTS.items():
        source = bars.READERS[src]
        b, m, s = bars.compute(source.trades(sym), source.quotes(sym), words, anchor,
                               config.window_ns(config.DATE))  # read-only: writes nothing
        print(f"\n{sym} Gate 5 report: " + json.dumps({k: v for k, v in s.items() if k != "missing_moves"}, indent=1))
        lo, hi = config.WINDOW_NS
        assert len(b) == (hi - lo) // S == s["window_seconds"]
        assert b.ts_close.iloc[0] == pd.Timestamp(lo + S, tz="UTC") and b.ts_close.iloc[-1] == pd.Timestamp(hi, tz="UTC")
        chair = sorted(words.loc[words.role == "chair", "turn"].unique())
        assert sorted(m.turn.unique()) == chair and len(m) == 4 * len(chair)
        assert all(tuple(g) == bars.HORIZONS_S for _, g in m.groupby("turn").h_s)  # each answer has all four
        assert (m.move_c.notna() | (m.reason != "")).all()  # every move exists, or says why not
        assert m.move_c.notna().all(), s["missing_moves"]  # Sep 16: all 72 exist
        assert (m.below_anchor_resolution == (m.h_s < 2 * anchor["uncertainty_s"])).all()
        assert ((m.move_lo_c <= m.move_c) & (m.move_c <= m.move_hi_c)).all()
        assert (m.crosses_next_turn == (m.t0 + pd.to_timedelta(m.h_s, unit="s") > m.answer_end)).all()
