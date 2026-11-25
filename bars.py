"""Step 5: each instrument's IEX quote midpoint and trades as 1-second bars, and every chair answer's moves
-> bars_<SYM>.parquet, moves_<SYM>.parquet and bars_stats.json in data/derived/<date>/.

    uv run python bars.py    # build (a few seconds) and print the Gate 5 numbers

The main price is the midpoint of IEX's own best bid and offer (Open decision 6, user decision 2026-10-02). IEX-only
trades are often more than 5 s old (the last trade is, at 34 of the 72 Sep 16 answer endpoints), while a quote stays
the live price until it changes. With a 1-cent tick, a 1-cent IEX spread is also the national best bid and offer (the
national bid can't be below IEX's, nor the national offer above it), so the IEX midpoint is the national midpoint then:
95.6% of the time the Sep 16 press conference was on air, unless the national quote is locked or crossed, which IEX
data can't show. Price-eligible IEX trades are kept alongside as the trade line.

Every price lookup is backward as-of with exact matches: the price at t is the last observation stamped at or before
t. Prices stay in integer 1/10,000 dollars (the TOPS unit) until output, so mids and moves are exact half-cents.
"""
import argparse
import json
from decimal import Decimal

import numpy as np
import pandas as pd

import config
import fetch
import iex
from instruments import INSTRUMENTS

READERS = {"iex_hist": iex}  # source -> module with trades(sym, date), quotes(sym, date) and paths(sym, date)

# TOPS v1.66 sale-condition flags and the consolidated tape's rules for them (TOPS Appendix A "Trade Eligibility
# Guidelines"; the UTP Data Feed Services Specification v4.1 sale-condition matrix, which governs Nasdaq-listed TLT;
# the CTS Pillar Output Specification v2.11b; all three agree):
#   0x80 intermarket sweep     UTP/CTA "F": sets the last price, counts in volume
#   0x40 extended hours        "T" (Form T): never sets the last price, counts in volume
#   0x20 odd lot (< 100 sh)    "I": never sets the last price, counts in volume
#   0x10 trade-through exempt  a separate indicator, not a sale condition: no effect
#   0x08 single-price cross    "X" and auction prints: set the last price, count in volume
# A trade with several flags follows the strictest rule (both SIP specs: a "no" takes precedence), so any excluded bit
# excludes it. On Sep 16 the only excluded bit present is 0x20: 741 of 5,527 trades, 1.2% of shares.
PRICE_EXCLUDED = 0x40 | 0x20
VOLUME_EXCLUDED = 0
QUOTE_UNUSABLE = 0x80 | 0x40  # TOPS Quote Update flags: symbol halted, paused or not available; pre/post-market
TICK = 100  # $0.01 in TOPS price units (Rule 612's half-penny tick is postponed to Nov 2027)
HORIZONS_S = (10, 30, 60, 120)
STALE_S = 5
NS = 10**9
TRADE_SIDES = ("below_bid", "bid", "inside", "mid", "ask", "above_ask", "no_quote")


def units(price):
    """Dollars -> integer 1/10,000 dollars, the TOPS price unit."""
    return np.rint(np.asarray(price, dtype=float) * 10_000).astype(np.int64)


def flags(df, column):
    """A source's condition bits in TOPS meaning. Every source supplies the column (zeros if it has no conditions), so
    a reader that drops or renames it fails here instead of letting odd lots set the price."""
    if column not in df:
        raise ValueError(f"no {column} column: a source without conditions must supply zeros")
    return df[column].to_numpy(dtype=np.int64)


def price_eligible(trades):
    return (flags(trades, "sale_flags") & PRICE_EXCLUDED) == 0


def volume_eligible(trades):
    return (flags(trades, "sale_flags") & VOLUME_EXCLUDED) == 0


def valid_quotes(quotes):
    """Two-sided (both prices and sizes above 0), not locked or crossed, and the symbol trading in the regular session."""
    bid, ask = units(quotes.bid), units(quotes.ask)
    return ((bid > 0) & (ask > 0) & (quotes.bid_size.to_numpy() > 0) & (quotes.ask_size.to_numpy() > 0)
            & (bid < ask) & ((flags(quotes, "quote_flags") & QUOTE_UNUSABLE) == 0))


def utc(t_ns):
    """int ns since the epoch -> datetime64[ns, UTC]; via numpy, so even an empty array keeps ns resolution."""
    return pd.to_datetime(np.asarray(t_ns, dtype=np.int64).astype("datetime64[ns]"), utc=True)


class Stamps:
    """Sorted observation times, set up once for as-of lookups. Rows sharing a timestamp resolve to the last one, so
    feed order decides."""

    def __init__(self, ts):
        ts = np.asarray(ts, dtype=np.int64)
        if (np.diff(ts) < 0).any():
            raise ValueError("observations are not sorted by time")
        last = np.flatnonzero(np.r_[ts[1:] != ts[:-1], True]) if len(ts) else np.array([], dtype=np.int64)
        self.right = pd.DataFrame({"t": utc(ts[last]), "row": last.astype(float)})

    def asof(self, query_ns, exact=True):
        """For each query time, the row of the last observation stamped at or before it (strictly before when
        exact=False), or -1 if there is none."""
        query_ns = np.asarray(query_ns, dtype=np.int64)
        left = pd.DataFrame({"t": utc(query_ns), "k": np.arange(len(query_ns))})
        m = pd.merge_asof(left.sort_values("t", kind="stable"), self.right, on="t", direction="backward",
                          allow_exact_matches=exact)
        out = np.empty(len(query_ns), dtype=np.int64)
        out[m.k.to_numpy()] = m.row.fillna(-1).to_numpy().astype(np.int64)
        return out


def in_bar(ts, close_ns):
    """Index range [lo, hi) of the sorted times inside each bar [t - 1 s, t)."""
    return np.searchsorted(ts, close_ns - NS, side="left"), np.searchsorted(ts, close_ns, side="left")


class Prices:
    """One instrument's trades and quotes as sorted integer arrays, built once for every lookup."""

    def __init__(self, trades, quotes):
        for name, df in (("trades", trades), ("quotes", quotes)):
            if not df.ts_utc_ns.is_monotonic_increasing:
                raise ValueError(f"{name} are not sorted by ts_utc_ns")
        self.q_ts = quotes.ts_utc_ns.to_numpy(dtype=np.int64)
        self.q_valid = valid_quotes(quotes)
        v = np.flatnonzero(self.q_valid)
        bid, ask = units(quotes.bid)[v], units(quotes.ask)[v]
        self.v_ts, self.v_bid, self.v_ask = self.q_ts[v], bid, ask
        self.t_ts_all = trades.ts_utc_ns.to_numpy(dtype=np.int64)
        self.t_price_all = units(trades.price)
        e = price_eligible(trades)
        self.t_ts, self.t_price = self.t_ts_all[e], self.t_price_all[e]
        ve = volume_eligible(trades)
        self.vol_ts = self.t_ts_all[ve]
        self.vol_cum = np.r_[0, np.cumsum(trades["size"].to_numpy(dtype=np.int64)[ve])]
        self.q_at, self.v_at, self.t_at = Stamps(self.q_ts), Stamps(self.v_ts), Stamps(self.t_ts)

    def last_valid(self, t_ns, exact=True):
        """The last valid quote's bid and ask at or before each time (strictly before if not exact), NaN if none."""
        i = self.v_at.asof(t_ns, exact)
        return take(self.v_bid, i, np.nan), take(self.v_ask, i, np.nan)

    def quote(self, t_ns, exact=True):
        """At each time: the last valid quote's bid, ask and doubled mid (NaN if none), the age in ns of the standing
        quote message of any kind (-1 if none), and whether that message is valid."""
        bid, ask = self.last_valid(t_ns, exact)
        im = self.q_at.asof(t_ns, exact)
        return bid, ask, bid + ask, age(t_ns, self.q_ts, im), take(self.q_valid, im, False)

    def trade(self, t_ns, exact=True):
        """At each time: the last price-eligible trade's price (NaN if none) and its age in ns (-1 if none)."""
        i = self.t_at.asof(t_ns, exact)
        return take(self.t_price, i, np.nan), age(t_ns, self.t_ts, i)

    def mid2(self, t_ns):
        """The last valid quote's bid + ask (twice the mid) at or before each time, NaN if none."""
        bid, ask = self.last_valid(t_ns)
        return bid + ask


def take(values, i, fill):
    """values[i], with fill where i is -1 (no observation); safe when values is empty."""
    fill = np.asarray(fill)
    out = np.full(len(i), fill, dtype=np.result_type(values.dtype, fill.dtype))
    ok = i >= 0
    out[ok] = values[i[ok]]
    return out


def age(t_ns, ts, i):
    """ns from observation i to each time t, or -1 where there is no observation."""
    return np.where(i >= 0, np.asarray(t_ns, dtype=np.int64) - take(ts, i, 0), -1)


def bars(prices, t0_ns, t1_ns):
    """1 s bars labeled by close time t, each covering [t - 1 s, t), for every whole second in (t0_ns, t1_ns]."""
    if t0_ns % NS or t1_ns % NS:
        raise ValueError("the bar window must start and end on whole seconds")
    close = np.arange(t0_ns + NS, t1_ns + 1, NS, dtype=np.int64)
    bid, ask, mid2, q_age, valid = prices.quote(close, exact=False)  # the state just before each close
    q_lo, q_hi = in_bar(prices.q_ts, close)
    last, _ = prices.trade(close, exact=False)
    e_lo, e_hi = in_bar(prices.t_ts, close)
    v_lo, v_hi = in_bar(prices.vol_ts, close)
    has_mid, has_last = ~np.isnan(mid2), ~np.isnan(last)
    return pd.DataFrame({
        "ts_close": utc(close),
        "mid": mid2 / 20_000, "bid": bid / 10_000, "ask": ask / 10_000,
        "spread_c": (ask - bid) / 100,
        "quote_valid": valid & has_mid,
        "quote_age_s": np.where(q_age >= 0, q_age / NS, np.nan),
        "n_quotes": q_hi - q_lo,
        "last": last / 10_000,
        "volume": prices.vol_cum[v_hi] - prices.vol_cum[v_lo],
        "count": v_hi - v_lo,
        "filled": (e_hi == e_lo) & has_last,  # no price-eligible trade in the bar: last is carried forward
    })


def trade_sides(prices):
    """Where each trade printed against the IEX quote standing strictly before it: a quote stamped at the trade's own
    nanosecond is usually the book after the trade (3,966 of 5,527 Sep 16 trades share one with a quote). A standing
    quote that is invalid (halted, one-sided, crossed) gives no_quote rather than a comparison with an older one."""
    bid, ask, mid2, _, valid = prices.quote(prices.t_ts_all, exact=False)
    p = prices.t_price_all
    side = np.select([np.isnan(mid2) | ~valid, p < bid, p == bid, 2 * p == mid2, p < ask, p == ask],
                     ["no_quote", "below_bid", "bid", "mid", "inside", "ask"], "above_ask")
    return pd.Series(side, name="side")


def anchor_ns(air_t0):
    """anchor.json's air_t0 (Unix seconds, a float) -> int ns, exactly as written (repr is the shortest round trip;
    float() first, since a numpy float's repr is 'np.float64(...)')."""
    return int(Decimal(repr(float(air_t0))) * NS)


def answers(words, air_t0):
    """One row per chair turn: turn, t0_ns (air time of its first official word), end_ns (the latest word end in the
    turn: Whisper words can overlap, so the last word need not end last), and the first word's alignment method."""
    chair = words[words.role == "chair"]
    if chair.empty:
        raise ValueError("no chair words in official_words")
    g = chair.groupby("turn", sort=True)
    first, end = g.head(1).set_index("turn").sort_index(), g.t_audio_end.max()
    base = anchor_ns(air_t0)
    return pd.DataFrame({
        "turn": first.index.to_numpy(),
        "t0_ns": base + np.rint(first.t_audio_start.to_numpy() * NS).astype(np.int64),
        "end_ns": base + np.rint(end.loc[first.index].to_numpy() * NS).astype(np.int64),
        "first_word_method": first["method"].to_numpy(),
    })


def anchor_ranges(prices, t0_ns, h_ns, u_ns):
    """For each (t0, h): the smallest and largest doubled-mid move as t0 shifts across [-u, +u], the endpoint t0 + h
    moving with it. The mid is a step function that changes exactly at valid quote times, so its extremes are taken
    at s = -u or at a shift that puts the baseline or the endpoint exactly on a quote time in (-u, +u]."""
    def onto(t):
        lo, hi = np.searchsorted(prices.v_ts, [t - u_ns, t + u_ns], side="right")
        return prices.v_ts[lo:hi] - t
    t0_ns, h_ns = np.asarray(t0_ns, dtype=np.int64), np.asarray(h_ns, dtype=np.int64)
    shifts = [np.unique(np.r_[-u_ns, onto(a), onto(a + h)]) for a, h in zip(t0_ns, h_ns)]
    k = np.repeat(np.arange(len(shifts)), [len(s) for s in shifts])
    s = np.concatenate(shifts) if shifts else np.array([], dtype=np.int64)
    m = pd.Series(prices.mid2(t0_ns[k] + h_ns[k] + s) - prices.mid2(t0_ns[k] + s)).groupby(k)
    rows = range(len(t0_ns))
    return m.min().reindex(rows).to_numpy(), m.max().reindex(rows).to_numpy()  # min/max skip NaN


def moves(prices, ans, uncertainty_s, horizons=HORIZONS_S):
    """Every chair answer's mid moves at each horizon, with the Step 5 flags and the trade line alongside."""
    hz = np.asarray(horizons, dtype=float)
    if (hz != np.round(hz)).any():
        raise ValueError(f"horizons must be whole seconds, got {list(horizons)}")
    a = ans.loc[ans.index.repeat(len(hz))].reset_index(drop=True)
    h = np.tile(hz.astype(np.int64), len(ans))
    t0, t1 = a.t0_ns.to_numpy(), a.t0_ns.to_numpy() + h * NS
    b_bid, b_ask, b_mid2, b_age, b_valid = prices.quote(t0)
    e_bid, e_ask, e_mid2, e_age, e_valid = prices.quote(t1)
    tb, tb_age = prices.trade(t0)
    te, te_age = prices.trade(t1)
    lo, hi = anchor_ranges(prices, t0, h * NS, round(uncertainty_s * NS))
    fresh = lambda old, valid: valid & (old >= 0) & (old <= STALE_S * NS)  # noqa: E731
    reason = np.select([np.isnan(b_mid2), np.isnan(e_mid2)],
                       ["no valid quote at or before t0", "no valid quote at or before t0 + h"], "")
    return pd.DataFrame({
        "turn": a.turn, "h_s": h,
        "t0": utc(t0), "answer_end": utc(a.end_ns),
        "first_word_method": a.first_word_method,
        "base_mid": b_mid2 / 20_000, "end_mid": e_mid2 / 20_000,
        "move_c": (e_mid2 - b_mid2) / 200,
        "move_bp": (e_mid2 - b_mid2) / b_mid2 * 10_000,
        "move_lo_c": lo / 200, "move_hi_c": hi / 200,
        "base_spread_c": (b_ask - b_bid) / 100, "end_spread_c": (e_ask - e_bid) / 100,
        "base_quote_age_s": np.where(b_age >= 0, b_age / NS, np.nan),
        "end_quote_age_s": np.where(e_age >= 0, e_age / NS, np.nan),
        "base_quote_valid": b_valid, "end_quote_valid": e_valid,  # the standing message itself (the page tells a
        # quote that only went quiet from an unusable one by these)
        "stale": ~(fresh(b_age, b_valid) & fresh(e_age, e_valid)),
        "wide": ~((b_ask - b_bid <= TICK) & (e_ask - e_bid <= TICK)),  # NaN spreads compare False: flagged
        "below_anchor_resolution": h < 2 * uncertainty_s,
        "crosses_next_turn": t1 > a.end_ns.to_numpy(),
        "trade_base": tb / 10_000, "trade_end": te / 10_000,
        "trade_move_c": (te - tb) / 100,
        "trade_base_age_s": np.where(tb_age >= 0, tb_age / NS, np.nan),
        "trade_end_age_s": np.where(te_age >= 0, te_age / NS, np.nan),
        "trade_stale": ~(fresh(tb_age, True) & fresh(te_age, True)),
        "reason": reason,
    })


def share(x):
    return round(float(np.mean(x)), 4) if len(x) else None


def move_stats(m):
    both = m.trade_move_c.notna() & m.move_c.notna()
    diff = (m.trade_move_c - m.move_c).abs()
    width = m.move_hi_c - m.move_lo_c
    return {"moves": len(m), "stale": int(m.stale.sum()), "wide": int(m.wide.sum()),
            "trade_stale": int(m.trade_stale.sum()), "crosses_next_turn": int(m.crosses_next_turn.sum()),
            "below_anchor_resolution": int(m.below_anchor_resolution.sum()),
            "median_abs_trade_minus_mid_c": float(diff[both].median()) if both.any() else None,
            "median_abs_trade_minus_mid_c_fresh_trades": (float(diff[both & ~m.trade_stale].median())
                                                          if (both & ~m.trade_stale).any() else None),
            "anchor_range_nonzero": int((width > 0).sum()),
            "anchor_range_max_width_c": float(width.max()) if width.notna().any() else None}


def compute(trades, quotes, words, anchor, window_ns):
    """(bars, moves, stats) for one instrument; pure (reads no files). window_ns is the event date's bar window,
    config.window_ns(date), passed in so a build for one date can't use another's."""
    p = Prices(trades, quotes)
    b = bars(p, *window_ns)
    ans = answers(words, anchor["air_t0"])
    m = moves(p, ans, anchor["uncertainty_s"])
    on_air = (anchor_ns(anchor["air_t0"]) + round(words.t_audio_start.min() * NS),
              anchor_ns(anchor["air_t0"]) + round(words.t_audio_end.max() * NS))
    air_lo, air_hi = (pd.Timestamp(t, tz="UTC") for t in on_air)
    air_bars = b[(b.ts_close > air_lo) & (b.ts_close - pd.Timedelta(seconds=1) <= air_hi)]  # bars overlapping the air
    sides = trade_sides(p)
    air_trades = (p.t_ts_all >= on_air[0]) & (p.t_ts_all <= on_air[1])
    excluded = ~price_eligible(trades)
    shares = int(trades["size"].sum())
    qa = m.turn.isin(ans.turn.iloc[1:-1])  # Q&A: without the opening statement (first chair turn) and closing thanks
    limit = 2 * anchor["uncertainty_s"]

    def bar_shares(x):
        # "any trade" counts odd lots too; "eligible" only trades that can set the trade line (the rest are `filled`)
        return {"bars": len(x), "share_bars_valid_quote": share(x.quote_valid),
                "share_bars_1c_spread": share(x.spread_c[x.quote_valid] == 1),
                "share_bars_with_any_trade": share(x["count"] > 0),
                "share_bars_with_eligible_trade": share(~x.filled & x["last"].notna()),
                "trade_filled_fraction": share(x.filled)}

    s = {
        "window_utc": [str(pd.Timestamp(t, tz="UTC")) for t in window_ns],
        "on_air_utc": [str(pd.Timestamp(t, tz="UTC")) for t in on_air],
        "window_seconds": (window_ns[1] - window_ns[0]) // NS, **bar_shares(b),
        "on_air": {**bar_shares(air_bars), "trade_sides": {k: int((sides[air_trades] == k).sum()) for k in TRADE_SIDES}},
        "trades": len(trades), "quotes": len(quotes),
        "excluded_trades": int(excluded.sum()), "excluded_trade_share": share(excluded),
        "excluded_share_of_shares": round(float(trades["size"][excluded].sum()) / shares, 4) if shares else None,
        "chair_answers": len(ans),
        "below_anchor_resolution": {"limit_s": round(limit, 3),
                                    "horizons_s": [h for h in HORIZONS_S if h < limit],
                                    "reason": "h < 2 x uncertainty_s: the anchor can't place t0 finer than that"},
        "all_answers": move_stats(m), "qa_answers": move_stats(m[qa]),
        "missing_moves": m.loc[m.reason != "", ["turn", "h_s", "reason"]].to_dict("records"),
    }
    return b, m, s


def input_paths(date=config.DATE, instruments=None):
    """The files a build reads, by the names bars_stats.json records their sha256 under."""
    out = config.DERIVED / date
    paths = {"official_words": out / "official_words.parquet", "anchor": out / "anchor.json"}
    for sym, src in (INSTRUMENTS if instruments is None else instruments).items():
        paths |= {f"{kind}_{sym}": p for kind, p in READERS[src].paths(sym, date).items()}
    return paths


def check_anchor(anchor):
    """The anchor, if it passed Gate 4; a missing or empty gate is not a pass."""
    gate = anchor.get("gate")
    if not gate or not all(gate.values()):
        raise ValueError("anchor.json does not pass Gate 4: re-run `uv run python anchor.py`")
    return anchor


def build(date=config.DATE):
    out = config.derived_dir(date)
    inputs = {name: fetch.sha256(p) for name, p in input_paths(date).items()}  # a missing input fails before any write
    anchor = check_anchor(json.loads((out / "anchor.json").read_text()))
    words = pd.read_parquet(out / "official_words.parquet")
    built = {}
    for sym, src in INSTRUMENTS.items():
        built[sym] = compute(READERS[src].trades(sym, date), READERS[src].quotes(sym, date), words, anchor,
                             config.window_ns(date))
        json.dumps(built[sym][2], allow_nan=False)  # bad stats fail here, before anything is written
    for sym, (b, m, _) in built.items():
        b.assign(symbol=sym).to_parquet(out / f"bars_{sym}.parquet", index=False)
        m.assign(symbol=sym).to_parquet(out / f"moves_{sym}.parquet", index=False)
    result = {"air_t0_utc": anchor["air_t0_utc"], "uncertainty_s": anchor["uncertainty_s"],
              "instruments": {sym: s for sym, (_, _, s) in built.items()}, "inputs": inputs}
    fetch.write_atomic(out / "bars_stats.json", json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", default=config.DATE, help="event date YYYY-MM-DD (default %(default)s)")
    args = ap.parse_args(argv)
    r = build(args.date)
    out = config.DERIVED / args.date
    for sym in r["instruments"]:
        m = pd.read_parquet(out / f"moves_{sym}.parquet")
        marks = m.stale.map({True: "S", False: ""}) + m.wide.map({True: "W", False: ""}) \
            + m.crosses_next_turn.map({True: "x", False: ""})
        wide = m.assign(cell=m.move_c.map("{:+.1f}".format) + " [" + m.move_lo_c.map("{:+.1f}".format) + ","
                        + m.move_hi_c.map("{:+.1f}".format) + "]" + marks.map(lambda f: f" {f}" if f else ""))
        print(f"{sym} mid moves in cents [anchor range]; S stale, W wide, x crosses into the next turn")
        print(wide.pivot(index="turn", columns="h_s", values="cell").to_string())
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
