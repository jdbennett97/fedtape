"""The replay page: the press conference's words beside one chart of every security.

    uv run python app.py                 # then open http://127.0.0.1:8080
    uv run python app.py --port 8081 --date 2026-09-16

On the left is the official transcript, every word tagged with its audio time; on the right, under the Fed's audio, a
timeline strip of the whole press conference, one chart, and a checklist that is also the chart's colour key and the
table of moves 10, 30, 60 and 120 s after each answer's first word. (Steps 6a and 6b built a page with a chart per
security; Step 8 built this one beside it, and Step 9 made it the only one. The decisions are in the plan.)

User decisions, 2026-12-15: every security goes on one chart, drawn as its change since a base time in basis points
(funds at $79 and $106 can't share a dollar axis); the checklist under the chart picks which are drawn, so another
security is one more row; a colour is handed out when a box is ticked and kept until it is unticked; everything is
ticked up to the cap (the palette's 8 colours). The whole press conference is a thin timeline strip above the chart,
without numbers; the chart shows ONE answer and follows the audio to the answer on air; "so far" in the table is the
change from the start of the press conference to the answer's first word.

User decision, 2026-12-16: the reader picks where the chart's zero is with a switch above it ("Zero at"), and the
default is the start of the press conference, so the lines don't restart at every answer; the other choice is the
shown answer's first word, where a line's height reads as the table's number.

The page is built once, from data/derived/<date>/ plus the raw audio.wav, which is served read-only through NiceGUI's
media route (HTTP range requests, so seeking is exact). After that everything happens in the browser, and nothing is
sent to the server: sync.js highlights the word being spoken, keeps the transcript following it and announces each
change of word; onechart.js does the rest (picking an answer, ticking a box, the chart, the strip and both cursors).
The page makes no network calls: NiceGUI serves every asset, plotly.js included, from /_nicegui/. The audio is passed
to ui.audio as a URL string, never a Path: a Path makes a shared auto route that NiceGUI deletes when any tab closes
(found in the Step 6a research, 2026-10-02).
"""
import argparse
import bisect
import html
import json
from datetime import datetime, timezone
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

import align
import bars
import config
import fetch
import instruments

AUDIO_URL = "/media/audio.wav"
IEX_TERMS = "https://www.iex.io/legal/hist-data-terms"
IEX_LINE = ("Data provided for free by IEX. By accessing or using IEX Historical Data, you agree to the IEX Historical "
            "Data Terms of Use.")
CHART_LABEL = "IEX-only prices: IEX quote midpoint (lines)"  # no trade dots here: Gate 7's wording for such a chart
INK = "#2C2C2A"
NARROW = "(max-width:1000px)"  # the stacked (phone) layout, in the CSS, sync.js and onechart.js
# The eight categorical colours, in the order whose neighbours stay apart for colour-blind readers (checked with the
# dataviz validator on a white surface, 2026-12-15). A ninth line would need a ninth hue, and none stays distinct, so
# the palette's length is the cap on lines drawn at once.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
CAP = len(PALETTE)
LEAD_S, TAIL_S = 15, 135  # an answer's view: from 15 s before its first word to 135 s after
VIEW_LEAD_S, VIEW_TAIL_S = 65, 50  # the whole press conference: this long before it begins and after its last move
PAD_BP, MIN_SPAN_BP = 0.5, 4.0  # around the lines in view, and the narrowest y axis
N_WHISKERS = 4  # shapes[3..6]: the clicked security's range at each horizon
STRIP_W, STRIP_H = 1000, 100  # the timeline strip's own units: its SVG stretches to the panel's width
STRIP_TICK_MS = 300_000  # a clock label every 5 minutes under the strip
HOLD_MS = 5000  # a picked answer counts as on air this long before its first word (its audio starts a moment early)
# What the lines are measured from, the default first (user decision 2026-12-16): the label on each switch button
ZEROS = {"start": "the start of the press conference", "answer": "this answer's first word"}
ZERO = "start"
SYNC_JS = Path(__file__).with_name("sync.js").read_text(encoding="utf-8")  # both are inlined into the page
ONECHART_JS = Path(__file__).with_name("onechart.js").read_text(encoding="utf-8")
NS = 10**9


# ---------------------------------------------------------------- time and number helpers

def et_offset_ms(date):
    """New York's UTC offset on the event date, in ms (from config.ET, never typed in)."""
    return int(config.ET.utcoffset(datetime.fromisoformat(date).replace(hour=12)).total_seconds() * 1000)


def wall(utc_ns, offset_ms):
    """New York wall-clock ms, rounded: one time or an array of them. Integers throughout: float64 can't hold ns since
    the epoch (4 points came out 1 ms off)."""
    return (utc_ns + 500_000) // 1_000_000 + offset_ms


def iso(wall_ms):
    """Wall-clock ms as a Plotly date-axis value: a naive ISO string. Plotly shows a numeric date in the viewer's own
    time zone (seen: 2:30 PM ET drawn as 7:30 AM in a Los Angeles browser) but a string exactly as written."""
    return str(np.datetime_as_string(np.int64(wall_ms).astype("datetime64[ms]"), unit="ms"))


def et(utc_ns, seconds=True):
    t = datetime.fromtimestamp(utc_ns / NS, tz=timezone.utc).astimezone(config.ET)
    return t.strftime("%I:%M:%S %p" if seconds else "%I:%M %p").lstrip("0")


def wall_clock(wall_ms):
    """'2:45 PM' from New York wall-clock ms."""
    d = datetime.fromtimestamp(wall_ms / 1000, tz=timezone.utc)
    return f"{d.hour % 12 or 12}:{d.minute:02d} {'AM' if d.hour < 12 else 'PM'}"


def signed(v, digits=1):
    s = f"{v:+.{digits}f}"
    return ("0." + "0" * digits if float(s) == 0 else s).replace("-", "−")


def horizon_words(h):
    return f"{h // 60} min" if h >= 60 and h % 60 == 0 else f"{h} s"


def horizon(h):
    return "+" + horizon_words(h)


def duration(seconds):
    if seconds < 1:
        return "under 1 s"
    m, s = divmod(round(seconds), 60)
    return f"{m} min {s} s" if m else f"{s} s"


def and_list(items):
    """'a', 'a and b', 'a, b and c': the funds in the explainer."""
    return " and ".join([", ".join(items[:-1]), items[-1]] if len(items) > 1 else items)


# ---------------------------------------------------------------- the model, built once per process

def word_ms(air0_ns, t_audio):
    """A word's data-t in integer ms: its UTC time cut to the ms (as sync.js prints it), minus air_t0 cut to the ms.
    So window.FT.air_t0_ms + data-t * 1000 is exactly the ms the page prints for that word (Gate 6b-1 compares the
    cursor's UTC with the word's), and data-t never exceeds the word's audio start while air_t0 is a whole ms, so a click
    that seeks to the first word lands on it (user decision 2026-10-06: 3 decimals; at 2, 0.3% of words were 1-5 ms off)."""
    return (int(air0_ns) + round(float(t_audio) * NS)) // 10**6 - int(air0_ns) // 10**6


def word_spans(turns, words, air0_ns):
    """{turn: html} with each display word in a span carrying the audio start of its first official token (word_ms).
    Display words map to tokens through align.normalize, the same function that made official_words."""
    out = {}
    for t in turns.itertuples():
        toks = words[words.turn == t.turn]
        starts, given = toks.t_audio_start.to_numpy(), toks.word.tolist()
        k, spans = 0, []
        for w in t.text.split():
            mine = align.normalize(w)
            n = len(mine)
            if n == 0:
                spans.append(f'<span class="w0">{html.escape(w)}</span>')
                continue
            if mine != given[k:k + n]:
                raise ValueError(f"turn {t.turn}: display word {w!r} doesn't match official tokens {given[k:k + n]}")
            spans.append(f'<span class="w" data-t="{word_ms(air0_ns, starts[k]) / 1000:.3f}">{html.escape(w)}</span>')
            k += n
        if k != len(given):
            raise ValueError(f"turn {t.turn}: {len(given) - k} official tokens left after the display words")
        out[t.turn] = " ".join(spans)
    return out


CLOSING_MAX_WORDS = 20  # a closing remark is a thank-you (Sep 16: "Thank you."); a last answer is far longer


def answer_rows(turns, words, air_t0):
    """The chair turns with their labels: the first is the opening statement, the last is the closing remark when it is
    short (a press conference can also end on an answer), the rest are numbered answers. Each carries the reporter who
    asked (the nearest earlier reporter turn)."""
    ans = bars.answers(words, air_t0)
    n = len(ans)
    size = turns.set_index("turn").text.str.split().str.len()
    rows = []
    for i, a in enumerate(ans.itertuples()):
        earlier = turns[(turns.turn < a.turn) & (turns.role == "reporter")]
        closing = i == n - 1 and n > 1 and size[a.turn] <= CLOSING_MAX_WORDS
        kind = "opening" if i == 0 else "closing" if closing else "answer"
        label = {"opening": "Opening statement", "closing": "Closing remark"}.get(kind, f"Answer {i}")
        chip = {"opening": "Opening", "closing": "Close"}.get(kind, str(i))
        rows.append({"turn": int(a.turn), "kind": kind, "label": label, "chip": chip,
                     "asker": earlier.speaker.iloc[-1] if kind == "answer" and len(earlier) else "",
                     "t0_ns": int(a.t0_ns), "end_ns": int(a.end_ns),
                     "t_start": float(words.loc[words.turn == a.turn, "t_audio_start"].iloc[0]),
                     "estimated": a.first_word_method != "matched"})
    return rows


def turn_labels(turns, answers):
    """A name for every turn as the moves cards use it: answers by label, a reporter's or the moderator's turn by
    the question it belongs to (the next answer)."""
    by_turn = {a["turn"]: a for a in answers}
    names, nxt = {}, None
    for t in reversed(list(turns.itertuples())):
        if t.turn in by_turn:
            nxt = by_turn[t.turn]
            names[t.turn] = nxt["label"]
        else:
            names[t.turn] = nxt["label"].replace("Answer", "Question") if nxt and nxt["kind"] == "answer" else (
                "the closing remarks" if nxt else "the end")
    return names


def now_labels(turns, answers):
    """What the Now line calls each turn while it airs (sync.js reads it from the turn's data-now): an answer by its
    label, a reporter by the question they ask, anyone else by role. A reporter who only speaks around someone else's
    question (a thank-you after their answer, say) gets just their name, never that other question's number (review
    finding, 2026-10-06)."""
    by_turn, names = {a["turn"]: a for a in answers}, turn_labels(turns, answers)
    askers = {a["label"].replace("Answer", "Question"): a["asker"] for a in answers if a["kind"] == "answer"}
    out = {}
    for t in turns.itertuples():
        if t.turn in by_turn:
            out[t.turn] = by_turn[t.turn]["label"]
        elif t.role == "reporter":
            q = names[t.turn]
            out[t.turn] = f"{q} · {t.speaker}" if askers.get(q) == t.speaker else t.speaker
        else:
            out[t.turn] = t.role.capitalize()
    return out


def now_attr(label):
    """A turn's data-now attribute, which sync.js reads back as text (a name may hold a quote or an ampersand)."""
    return f'data-now="{html.escape(label)}"'


def runs_into(t_ns, answer_turn, turn_start_ns, turn_ids, names, broadcast_end_ns):
    """What a window that ends after its answer runs into: the turn airing at t_ns, or the next turn when t_ns falls in
    the pause after the answer (seen on Sep 16: Answer 7's +30 s window ends 3.9 s before the moderator speaks)."""
    if t_ns > broadcast_end_ns:
        return "after the press conference"
    i = max(int(np.searchsorted(turn_start_ns, t_ns, side="right")) - 1, 0)
    if turn_ids[i] == answer_turn:
        i += 1
    return f"runs into {names[turn_ids[i]]}" if i < len(turn_ids) else "after the press conference"


def direction(row):
    """up / down when every clock shift agrees, no change when every shift gives exactly 0, else could be zero."""
    lo, hi = row["move_lo_c"], row["move_hi_c"]
    return "up" if lo > 0 else "down" if hi < 0 else "no change" if lo == hi == 0 else "could be zero"


def move_view(row, into, u):
    """(row classes, pills, sentence keys) for one move: the single place that decides how it looks."""
    if row.get("reason"):  # no price: nothing else about the move means anything
        return "mv-row mv-grey", [("grey", row["reason"])], ["missing"]
    pills, keys = [], []
    grey = bool(row["below_anchor_resolution"])
    if grey:
        pills.append(("grey", "too short to time"))
        keys.append("grey")
    if row["crosses_next_turn"]:
        pills.append(("amber", into))
        keys.append("cross")
    if row["wide"]:
        pills.append(("amber", "wide quote"))
        keys.append("wide")
    if row["stale"]:
        if row.get("quiet"):  # a valid quote that only went quiet, on a gapless feed: a note (user decision 2026-11-25)
            pills.append(("grey", "quote unchanged over 5 s"))
            keys.append("quiet")
        else:
            pills.append(("red", "stale quote"))
            keys.append("stale")
    if direction(row) == "could be zero":
        pills.append(("grey", "could be zero"))
        keys.append("zero")
    flagged = row["crosses_next_turn"] or row["wide"] or (row["stale"] and not row.get("quiet"))
    cls = "mv-row mv-grey" if grey else "mv-row mv-flag" if flagged else "mv-row"
    return cls, pills, keys


SENTENCES = {
    "grey": "Too short to time: the window is shorter than twice our timing uncertainty (2 × {u:.2f} s), so we "
            "can't tell whether the price changed before or after the word.",
    "cross": "Runs into: the Chair had finished by then, so this change also covers what came next; it isn't this "
             "answer alone.",
    "wide": "Wide quote: IEX's buy/sell gap was wider than 1 cent at the start or end, so this midpoint may differ "
            "from the national one (by up to half a cent when the gap is 2 cents).",
    "stale": "Stale quote: IEX's quote at the start or end was unusable, or more than 5 s old on a day when IEX "
             "messages may be missing, so the price may be out of date.",
    "quiet": "Quote unchanged over 5 s: IEX's quote at the start or end hadn't changed for more than 5 s. IEX sends a "
             "quote only when its best bid or offer changes, and no IEX messages were missing that day, so it was "
             "still IEX's price: the fund was just trading quietly on IEX.",
    "zero": "Could be zero: depending on exactly when the word aired, the price may not have moved at all, or moved "
            "the other way.",
    "missing": "No price: IEX had no usable quote at the start or end of this window.",
}


def range_bar(lo, hi, c, scale):
    pos = lambda v: 50 + 45 * v / scale  # noqa: E731
    return (f'<div class="mv-bar"><span class="mv-zero"></span>'
            f'<span class="mv-seg" style="left:{pos(lo):.1f}%;width:{max(pos(hi) - pos(lo), 0.8):.1f}%"></span>'
            f'<span class="mv-dot" style="left:{pos(c):.1f}%"></span></div>')


def moves_rows_html(rows, intos, u):
    """The rows of a moves card plus the plain-words lines for the flags present."""
    ok = [r for r in rows if not r.get("reason")]
    scale = max([1.0] + [abs(v) for r in ok for v in (r["move_lo_c"], r["move_hi_c"], r["move_c"])])
    out, keys = ['<div class="mv-head"><span>after</span><span>change</span>'
                 f'<span>if the clock is off ±{u:.2f} s</span><span>direction</span></div>'], []
    for r, into in zip(rows, intos):
        cls, pills, k = move_view(r, into, u)
        keys += k
        h = horizon(int(r["h_s"]))
        attrs = f'data-h="{int(r["h_s"])}"'
        if r.get("reason"):
            out.append(f'<div class="{cls}" {attrs}><span class="mv-h">{h}</span><span class="mv-c">—</span>'
                       f'<span></span><span></span>{pill_line(pills)}</div>')
            continue
        lo, hi, c = r["move_lo_c"], r["move_hi_c"], r["move_c"]
        rng = "exact" if lo == hi else f"{signed(lo)} to {signed(hi)}¢"
        change = f"({signed(c)}¢)" if r["below_anchor_resolution"] else f"{signed(c)}¢"
        tip = html.escape(r.get("tip", ""), quote=True)
        bar = "" if r["below_anchor_resolution"] else range_bar(lo, hi, c, scale)
        out.append(f'<div class="{cls}" {attrs} title="{tip}"><span class="mv-h">{h}</span>'
                   f'<span><span class="mv-c">{change}</span><br><span class="mv-bp">{signed(r["move_bp"])} bp</span></span>'
                   f'<span class="mv-rng">{rng}{bar}</span><span class="mv-dir">{direction(r)}</span>{pill_line(pills)}</div>')
    lines = [SENTENCES[k].format(u=u) for k in dict.fromkeys(keys)]
    return "".join(out), lines


def pill_line(pills):
    if not pills:
        return ""
    return '<span class="mv-pills">' + "".join(f'<span class="pill pill-{k}">{html.escape(t)}</span>' for k, t in pills) + "</span>"


def read_it_as(rows, sym, u):
    """One sentence for the longest window that is timeable, priced and doesn't run into the next turn."""
    usable = [r for r in rows if not r.get("reason") and not r["below_anchor_resolution"] and not r["crosses_next_turn"]]
    if not usable:
        return ""
    r = usable[-1]
    c, bp, lo, hi = r["move_c"], r["move_bp"], r["move_lo_c"], r["move_hi_c"]
    what = (f"{abs(c):.1f} cents ({abs(bp):.1f} bp) {'higher' if c > 0 else 'lower'}" if c else "unchanged")
    then = ("the change would be the same" if lo == hi else
            f"the change would be between {signed(lo)} and {signed(hi)} cents")
    return (f"Read it as: {horizon_words(int(r['h_s']))} after the first word aired, {sym}'s midpoint was {what}. "
            f"If the word aired up to {u:.2f} s earlier or later, {then}.")


def moves_card(sym, about, rows, intos, u, note=""):
    body, lines = moves_rows_html(rows, intos, u)
    base = next((r["base_mid"] for r in rows if not r.get("reason")), None)
    title = f'<b>{html.escape(sym)}</b>' + (f" · price at first word ${base:.3f} (IEX midpoint)" if base else "")
    extra = "".join(f'<div class="mv-line">{html.escape(x)}</div>' for x in [read_it_as(rows, sym, u), *lines, note] if x)
    return (f'<div class="mv-card" data-sym="{html.escape(sym)}"><div class="mv-title" title="{html.escape(about)}">'
            f'{title}</div>{body}{extra}</div>')


def tip(r):
    t = (f"midpoint ${r['base_mid']:.3f} → ${r['end_mid']:.3f}; spread {r['base_spread_c']:.0f}¢ → "
         f"{r['end_spread_c']:.0f}¢; quote ages {r['base_quote_age_s']:.1f} s / {r['end_quote_age_s']:.1f} s")
    if pd.notna(r["trade_move_c"]):
        t += (f". IEX trades alone: {signed(r['trade_move_c'])}¢ (last trades {r['trade_base_age_s']:.1f} s and "
              f"{r['trade_end_age_s']:.1f} s old{'; one is over 5 s old' if r['trade_stale'] else ''})")
    return t


def midpoint_steps(quotes, offset_ms):
    """The midpoint as a step line: New York wall-clock ms and dollars at every quote that changed it."""
    mid = ((quotes.bid + quotes.ask) / 2).to_numpy()
    keep = np.diff(mid, prepend=np.nan) != 0  # the first quote always counts
    return {"t": wall(quotes.ts_utc_ns.to_numpy()[keep], offset_ms), "mid": [round(float(v), 4) for v in mid[keep]]}


def quiet_moves(m, gapless):
    """Which stale moves only went quiet: both ends' standing quotes valid, on a feed that lost no messages. Moves
    files built before the validity columns existed count as stale."""
    both_valid = m.get("base_quote_valid", False) & m.get("end_quote_valid", False)
    return m.stale & both_valid & bool(gapless)


def load_symbol(date, sym, src):
    """One security's moves file, its quotes (the valid ones, one state per ns) and whether its feed lost messages."""
    path = config.DERIVED / date / f"moves_{sym}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path.name} not built: run `uv run python iex.py`, then `uv run python bars.py`")
    source = bars.READERS[src]
    quotes = source.quotes(sym, date)
    quotes = quotes[bars.valid_quotes(quotes)].drop_duplicates("ts_utc_ns", keep="last")  # one state per ns: feed order
    return {"moves": pd.read_parquet(path), "quotes": quotes,
            "gapless": bool(getattr(source, "gapless", lambda d: False)(date))}


def check_built(date, symbols):
    """The moves files come from the current inputs. bars.py records each input's sha256 in bars_stats.json, so a new
    anchor (even one that only changes uncertainty_s), re-aligned words or a re-decoded quote file fails here, loudly,
    instead of showing moves computed from the old ones."""
    out = config.DERIVED / date
    paths = {"bars_stats": out / "bars_stats.json", **bars.input_paths(date, symbols)}
    missing = [p.name for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{', '.join(missing)} not built: run `uv run python iex.py`, then `uv run python bars.py`")
    built = json.loads(paths.pop("bars_stats").read_text())["inputs"]
    changed = [name for name, p in paths.items() if built.get(name) != fetch.sha256(p)]
    if changed:
        raise ValueError(f"the moves files were built from older inputs ({', '.join(changed)} changed since): "
                         "re-run `uv run python bars.py`")


def build_model(date, symbols):
    """Everything the page shows, computed once from data/derived/<date>/ (pure apart from reading those files)."""
    out = config.DERIVED / date
    check_built(date, symbols)
    turns = pd.read_parquet(out / "turns.parquet")
    words = pd.read_parquet(out / "official_words.parquet")
    anchor = bars.check_anchor(json.loads((out / "anchor.json").read_text()))
    u, air0 = float(anchor["uncertainty_s"]), bars.anchor_ns(anchor["air_t0"])
    offset = et_offset_ms(date)
    answers = answer_rows(turns, words, anchor["air_t0"])
    names = turn_labels(turns, answers)
    starts = words.groupby("turn", sort=True).t_audio_start.first()  # a turn starts at its first word, as t0 does
    turn_ids = starts.index.to_numpy()
    turn_start_ns = air0 + np.rint(starts.to_numpy() * NS).astype(np.int64)
    if (np.diff(turn_start_ns) < 0).any():  # runs_into binary-searches these, so they must be in airing order
        k = int(np.flatnonzero(np.diff(turn_start_ns) < 0)[0])
        raise ValueError(f"official_words: turn {turn_ids[k + 1]} starts before turn {turn_ids[k]}, so the page can't "
                         "tell which turn is airing; check the alignment (align.py)")
    on_air = (air0 + round(words.t_audio_start.min() * NS), air0 + round(words.t_audio_end.max() * NS))
    model = {"date": date, "u": u, "air0_ns": air0, "offset_ms": offset, "turns": turns, "answers": answers,
             "spans": word_spans(turns, words, air0), "now_labels": now_labels(turns, answers), "on_air": on_air,
             "symbols": {}}
    for sym, src in symbols.items():
        data = load_symbol(date, sym, src)
        m = data["moves"]
        m = m.assign(quiet=quiet_moves(m, data["gapless"]))
        about = instruments.ABOUT.get(sym, "")
        for a in answers:  # and the moves file is the one that build wrote (its t0s match), checked loudly too
            t0 = m.loc[m.turn == a["turn"], "t0"]
            if t0.empty or abs(int(t0.iloc[0].value) - a["t0_ns"]) > 10**6:
                raise ValueError(f"moves_{sym}.parquet doesn't match the current anchor and words (turn {a['turn']}): "
                                 "re-run `uv run python bars.py`")
        cards, moves = {}, {}
        for a in answers:
            rows = [dict(r._asdict(), tip=tip(r._asdict()) if not r.reason else "")
                    for r in m[m.turn == a["turn"]].sort_values("h_s").itertuples(index=False)]
            intos = [runs_into(a["t0_ns"] + int(r["h_s"]) * NS, a["turn"], turn_start_ns, turn_ids, names, on_air[1])
                     for r in rows]
            note = (f"The broadcast ended at {et(on_air[1])}; windows that end after it also cover trading after the "
                    "press conference." if a["kind"] == "closing" else "")
            cards[a["turn"]] = moves_card(sym, about, rows, intos, u, note)
            moves[a["turn"]] = list(zip(rows, intos))  # the rows themselves, for the table
        mids = (data["quotes"].bid + data["quotes"].ask) / 2
        held = data["quotes"].ts_utc_ns.between(*on_air)
        price = float(mids[held].mean()) if held.any() else float("nan")
        model["symbols"][sym] = {"about": about, "price": price, "cards": cards, "moves": moves,
                                 "midpoint": midpoint_steps(data["quotes"], offset)}
    return model


@cache
def model(date):
    return build_model(date, dict(instruments.INSTRUMENTS))


# ---------------------------------------------------------------- what the browser gets (pure)

def series(steps, lo_ms, hi_ms, ref_ms):
    """One security's midpoint steps over [lo_ms, hi_ms]: the quote standing at lo_ms plus every change up to hi_ms,
    as ms since ref_ms and dollars."""
    t = steps["t"]
    first = max(int(np.searchsorted(t, lo_ms, side="right")) - 1, 0)
    last = int(np.searchsorted(t, hi_ms, side="right"))
    ts, ys = (t[first:last] - ref_ms).tolist(), steps["mid"][first:last]
    if ts and ts[-1] < hi_ms - ref_ms:  # the last quote stands to the end of the view: draw it that far
        ts, ys = ts + [int(hi_ms - ref_ms)], ys + ys[-1:]
    return {"t": ts, "mid": ys}


def standing(s, t_rel):
    """The midpoint standing t_rel ms after the series' reference time (its first point when t_rel is before them
    all; None for an empty series). As onechart.js's standing."""
    return s["mid"][max(bisect.bisect_right(s["t"], t_rel) - 1, 0)] if s["mid"] else None


def cell(r, into, u):
    """One number in the table: a move in basis points, how it looks, and its range in plain words (the tooltip).
    move_view decides the look, so the table and the moves card can't disagree."""
    h = int(r["h_s"])
    if r.get("reason"):
        return {"h": h, "text": "—", "grey": True, "flag": False, "faint": False, "tip": r["reason"], "lo": None,
                "hi": None}
    cls, pills, _ = move_view(r, into, u)
    grey, flag = "mv-grey" in cls, "mv-flag" in cls
    lo, hi, c, bp = r["move_lo_c"], r["move_hi_c"], r["move_c"], r["move_bp"]
    text = signed(bp)
    text = f"({text})" if grey else text  # a flagged cell gets its * from the CSS, so the digits stay in line
    rng = "the same" if lo == hi else f"{signed(lo)} to {signed(hi)}¢"
    tip = (f"{signed(c)}¢ ({signed(bp)} bp) {horizon_words(h)} after the first word. If the word aired up "
           f"to {u:.2f} s earlier or later: {rng}." + "".join(f" {t[0].upper()}{t[1:]}." for _, t in pills))
    per_cent = 100 / r["base_mid"]  # one cent in bp of the price at the first word
    return {"h": h, "text": text, "grey": grey, "flag": flag,
            "faint": direction(r) in ("could be zero", "no change"), "tip": tip,
            "lo": round(lo * per_cent, 3), "hi": round(hi * per_cent, 3)}


def short_name(about):
    """'long-term US government bonds' from instruments.ABOUT's 'iShares ...: a fund of long-term US government
    bonds'; nothing for a symbol without a description."""
    what = about.split(":", 1)[1].strip() if ":" in about else ""
    return what.removeprefix("a fund of ")


def chart_model(m):
    """Everything onechart.js needs, as JSON-ready values. Times are New York wall-clock ms (UTC ms + the day's
    offset), the numbers behind Plotly's x strings."""
    off = m["offset_ms"]
    answers = m["answers"]
    horizons = sorted({int(r["h_s"]) for s in m["symbols"].values() for rows in s["moves"].values() for r, _ in rows})
    last_end = max(a["t0_ns"] for a in answers) + max(horizons, default=120) * NS
    view = [wall(m["on_air"][0] - VIEW_LEAD_S * NS, off), wall(max(m["on_air"][1], last_end) + VIEW_TAIL_S * NS, off)]
    out = {"cap": CAP, "palette": PALETTE, "lead_s": LEAD_S, "tail_s": TAIL_S, "pad": PAD_BP, "min_span": MIN_SPAN_BP,
           "view": view, "t_ref": view[0], "on_air": [wall(t, off) for t in m["on_air"]], "horizons": horizons,
           "whiskers": N_WHISKERS, "u_ms": round(m["u"] * 1000), "u_text": f"±{m['u']:.2f} s", "hold_ms": HOLD_MS,
           "zero": ZERO, "zeros": ZEROS, "began_et": et(m["on_air"][0]),  # to the second, as each answer's "et"
           "answers": [{"turn": a["turn"], "label": a["label"], "asker": a["asker"], "t0": wall(a["t0_ns"], off),
                        "end": wall(a["end_ns"], off), "t_start": a["t_start"], "et": et(a["t0_ns"])}
                       for a in answers],
           "symbols": list(m["symbols"]), "series": {}, "moves": {}, "base": {}, "so_far": {}, "cards": {}}
    for sym, s in m["symbols"].items():
        out["series"][sym] = series(s["midpoint"], view[0], view[1], view[0])
        rows = [s["moves"][a["turn"]] for a in answers]
        out["moves"][sym] = [[cell(r, into, m["u"]) for r, into in rs] for rs in rows]
        out["base"][sym] = [next((float(r["base_mid"]) for r, _ in rs if not r.get("reason")), None) for rs in rows]
        # "so far": from the midpoint standing when the press conference began to each answer's first-word price, bp
        began = standing(out["series"][sym], out["on_air"][0] - view[0])
        out["so_far"][sym] = [None if b is None or not began else round((b / began - 1) * 1e4, 6)
                              for b in out["base"][sym]]
        out["cards"][sym] = [s["cards"][a["turn"]] for a in answers]
    return out


def figure(cm, answers):
    """The one chart as a plain dict, built once with CAP empty lines: onechart.js fills a line when a box is ticked
    (line k wears PALETTE[k]) and only restyles and relayouts after that. shapes[0..6] are slots it moves: the
    word's cursor, the shown answer, its first word +/- uncertainty_s, then the whiskers."""
    x0 = iso(cm["view"][0])
    line = {"type": "line", "xref": "x", "yref": "paper", "x0": x0, "x1": x0, "y0": 0, "y1": 1, "visible": False,
            "line": {"color": INK, "width": 1.5}}
    band = dict(line, type="rect", line={"width": 0}, layer="below")
    shapes = [line,  # 0: the word playing now
              dict(band, fillcolor="rgba(44,44,42,0.07)"),  # 1: the picked answer
              dict(band, fillcolor="rgba(44,44,42,0.22)")]  # 2: its first word +/- uncertainty_s
    shapes += [dict(line, yref="y", line={"color": INK, "width": 5}, opacity=0.4) for _ in range(N_WHISKERS)]
    notes, last = [], None
    gap = (cm["view"][1] - cm["view"][0]) / 45  # a tag needs about this much room at the widest view
    for a, c in zip(answers, cm["answers"]):
        shapes.append(dict(band, x0=iso(c["t0"]), x1=iso(c["end"]), visible=True, fillcolor="rgba(44,44,42,0.035)"))
        if last is None or c["t0"] - last >= gap:  # tags that would overprint are left out; the bands still click
            notes.append({"text": a["chip"], "xref": "x", "yref": "paper", "x": iso(c["t0"]), "y": 1, "yanchor": "top",
                          "xanchor": "left", "showarrow": False, "font": {"size": 10, "color": "#5F5E5A"}})
            last = c["t0"]
    return {
        "data": [{"type": "scattergl", "mode": "lines", "x": [], "y": [], "visible": False, "hoverinfo": "none",
                  "line": {"color": color, "width": 2, "shape": "hv"}} for color in PALETTE],
        "layout": {
            "height": 330, "margin": {"l": 48, "r": 14, "t": 8, "b": 40}, "showlegend": False,
            "plot_bgcolor": "#ffffff", "paper_bgcolor": "#ffffff", "dragmode": "zoom",
            "hovermode": "x", "hoverdistance": -1, "spikedistance": -1,
            "xaxis": {"type": "date", "range": [iso(v) for v in cm["view"]], "gridcolor": "#EEEDE8", "tickangle": 0,
                      "showspikes": True, "spikemode": "across", "spikesnap": "cursor", "spikethickness": 1,
                      "spikedash": "solid", "spikecolor": "#B4B2A9",
                      "tickformatstops": [{"dtickrange": [None, 60_000], "value": "%-I:%M:%S"},
                                          {"dtickrange": [60_000, None], "value": "%-I:%M %p"}]},
            "yaxis": {"range": [-MIN_SPAN_BP / 2, MIN_SPAN_BP / 2], "fixedrange": True, "tickformat": "+.1~f",
                      "gridcolor": "#EEEDE8", "zeroline": True, "zerolinecolor": "#B4B2A9",
                      "title": {"text": "bp", "font": {"size": 11, "color": "#5F5E5A"}, "standoff": 4}},
            "shapes": shapes, "annotations": notes,
        },
        "config": {"displaylogo": False, "responsive": True, "scrollZoom": False, "displayModeBar": False,
                   "doubleClick": False},
    }


# ---------------------------------------------------------------- the page's HTML (pure)

CSS = """
.nicegui-content{padding:0!important;gap:0!important}
body{background:#FAFAF8;color:#2C2C2A}
.ft-page{display:flex;flex-direction:column;height:100vh;width:100%}
.ft-top{display:flex;align-items:center;gap:14px;flex-wrap:wrap;padding:8px 18px;border-bottom:1px solid #E5E3DC;
background:#fff}
.ft1-title{font-size:15px;font-weight:500}.ft1-date{font-size:13px;color:#5F5E5A;margin-left:6px}
.ft-now{display:none}.ft1-now-box{flex:1;min-width:0}.ft1-now{font-size:13px;color:#444441}
.ft1-help,.ft1-follow,.ft1-close{font:inherit;font-size:13px;border:1px solid #D3D1C7;background:#fff;
border-radius:8px;padding:3px 10px;cursor:pointer;color:#2C2C2A;white-space:nowrap}
.ft1-help:hover,.ft1-follow:hover,.ft1-close:hover{background:#F5F4EF}
.ft-grid{flex:1;min-height:0;display:grid;grid-template-columns:minmax(0,5fr) minmax(0,7fr)}
.ft-col{overflow-y:auto;padding:12px 18px}.ft-col+.ft-col{border-left:1px solid #E5E3DC}
.t-mod{font-size:13px;color:#888780;margin:6px 0}.t-rep{font-size:14px;color:#5F5E5A;margin:10px 0}
.t-who{font-size:12px;font-weight:500;letter-spacing:.02em;color:#5F5E5A;margin-bottom:2px}
.answer{border:1px solid #E5E3DC;border-radius:12px;padding:8px 12px;margin:10px 0;background:#fff;width:100%}
.answer.selected{border-color:#85B7EB;background:#F5F9FD}
.ft1-play{font:inherit;font-size:13px;font-weight:500;color:#0F6E56;display:inline-flex;align-items:center;gap:2px;
cursor:pointer;border:0;background:none;padding:2px 8px 2px 2px;border-radius:6px}
.ft1-play:hover{background:#E1F5EE}.ft1-play .material-icons{font-size:18px}
.a-meta{font-size:12px;color:#5F5E5A;margin-left:6px}.a-body{font-size:15px;line-height:1.65;margin-top:4px}
.w.now{background:#ffe9a8;border-radius:3px}
.ft-follow-box{position:sticky;bottom:12px;height:0;z-index:5}
.ft-follow{position:absolute;bottom:0;left:50%;transform:translateX(-50%);border:1px solid #85B7EB;border-radius:999px;
background:#E6F1FB;color:#0C447C;font-size:12px;padding:3px 12px;cursor:pointer;white-space:nowrap}
.ft1-strip{position:relative;height:56px;border:1px solid #E5E3DC;border-radius:8px;background:#fff;cursor:pointer;
overflow:hidden}.ft1-strip svg{position:absolute;inset:0;width:100%;height:100%;display:block}
.ft1-strip .b{fill:rgba(44,44,42,0.07)}.ft1-strip .b:hover{fill:rgba(44,44,42,0.14)}
.ft1-slines,.ft1-swin,.ft1-scur{pointer-events:none}
.ft1-slines path{fill:none;stroke-width:1.25;vector-effect:non-scaling-stroke}
.ft1-swin{fill:rgba(44,44,42,0.10);stroke:#2C2C2A;stroke-width:1.5;vector-effect:non-scaling-stroke}
.ft1-scur{stroke:#2C2C2A;stroke-width:1.5;vector-effect:non-scaling-stroke}
.ft1-stag{position:absolute;top:1px;padding-left:2px;font-size:10px;color:#5F5E5A;pointer-events:none}
.ft1-saxis{position:relative;height:15px;font-size:10px;color:#888780;margin:1px 0 8px}
.ft1-saxis span{position:absolute;transform:translateX(-50%);white-space:nowrap}
.ft1-head{display:flex;align-items:baseline;gap:10px;justify-content:space-between}
.ft1-what{font-size:16px;font-weight:500}.ft1-sub{font-size:13px;color:#5F5E5A;margin:2px 0 8px}
.ft1-zero{display:flex;align-items:center;flex-wrap:wrap;gap:0;font-size:13px;color:#5F5E5A;margin:4px 0 2px}
.ft1-zero span{margin-right:8px}
.ft1-zero button{font:inherit;font-size:13px;border:1px solid #D3D1C7;background:#fff;color:#2C2C2A;padding:3px 10px;
cursor:pointer;white-space:nowrap}.ft1-zero button:first-of-type{border-radius:8px 0 0 8px}
.ft1-zero button:last-of-type{border-radius:0 8px 8px 0;border-left:0}.ft1-zero button:hover{background:#F5F4EF}
.ft1-zero button.on{background:#2C2C2A;border-color:#2C2C2A;color:#fff;cursor:default}
.ft1-chart{border:1px solid #E5E3DC;border-radius:12px;background:#fff;padding:4px 6px;cursor:pointer}
.ft1-key{font-size:12px;color:#5F5E5A;margin:6px 2px 0}.ft1-key a{color:#185FA5}
.ft1-table{border:1px solid #E5E3DC;border-radius:12px;background:#fff;margin-top:10px;font-size:13px}
.ft1-row{display:grid;grid-template-columns:24px 18px minmax(0,1fr) 58px repeat(var(--n),64px) 84px;
align-items:center;gap:4px;padding:5px 10px;border-top:1px solid #EEEDE8}
.ft1-row:first-child{border-top:0}.ft1-hd{font-size:12px;color:#5F5E5A}
.ft1-row[data-sym]:hover,.ft1-row.focus{background:#F5F4EF}
.ft1-row .n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.ft1-row .n.faint{color:#888780}.ft1-row .n.flag{color:#854F0B}.ft1-row .n.grey{color:#B4B2A9}
.ft1-row .hz{position:relative;padding-right:10px}.ft1-row .hz.flag::after{content:"*";position:absolute;right:1px}
.ft1-row .pt{color:#5F5E5A}.ft1-row .sf{color:#5F5E5A;border-right:1px solid #E5E3DC;padding-right:8px}
.ft1-row input{width:15px;height:15px;cursor:pointer}
.ft1-sw{width:14px;height:4px;border-radius:2px;box-shadow:inset 0 0 0 1px #D3D1C7}.ft1-row.on .ft1-sw{box-shadow:none}
.ft1-name{font:inherit;border:0;background:none;padding:0;text-align:left;cursor:pointer;color:#2C2C2A;
white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.ft1-name span{color:#5F5E5A;margin-left:4px}
.ft1-note{font-size:12px;color:#854F0B;margin:6px 2px 0}
.ft1-detail{margin-top:10px}.ft1-detail .mv-card{max-width:520px}
.mv-card{border:1px solid #E5E3DC;border-radius:12px;padding:8px 12px;background:#fff}
.mv-title{font-size:13px;margin-bottom:4px}
.mv-head,.mv-row{display:grid;grid-template-columns:52px 74px minmax(0,1fr) 84px;gap:8px;align-items:center}
.mv-head{font-size:11px;color:#888780;padding-left:9px}
.mv-row{padding:5px 0 5px 6px;border-top:1px solid #EEEDE8;border-left:3px solid transparent}
.mv-row.mv-flag{border-left-color:#EF9F27}.mv-row.mv-grey{opacity:.45}
.mv-h{font-size:12px;color:#5F5E5A}.mv-c{font-size:15px;font-weight:500}.mv-bp{font-size:11px;color:#888780}
.mv-rng{font-size:12px}.mv-dir{font-size:12px;color:#5F5E5A}
.mv-bar{position:relative;height:8px;margin-top:3px;background:#F1EFE8;border-radius:4px}
.mv-zero{position:absolute;left:50%;top:-2px;bottom:-2px;width:1px;background:#888780}
.mv-seg{position:absolute;top:2px;height:4px;background:#5F5E5A;border-radius:2px}
.mv-dot{position:absolute;top:0;width:8px;height:8px;margin-left:-4px;border-radius:50%;background:#2C2C2A}
.mv-pills{grid-column:1/-1;display:flex;flex-wrap:wrap;gap:4px;padding-left:2px}
.pill{font-size:11px;padding:1px 8px;border-radius:999px;white-space:nowrap}
.pill-amber{background:#FAEEDA;color:#633806}.pill-red{background:#FCEBEB;color:#791F1F}
.pill-grey{background:#F1EFE8;color:#444441}
.mv-line{font-size:12px;color:#444441;margin-top:5px}
.ft-foot{font-size:11.5px;color:#888780;border-top:1px solid #E5E3DC;padding-top:8px;margin-top:12px}
.ft-foot a{color:#185FA5}
.ft1-dialog{border:1px solid #E5E3DC;border-radius:12px;padding:14px 18px;max-width:760px;width:calc(100% - 32px);
color:#2C2C2A}.ft1-dialog::backdrop{background:rgba(44,44,42,0.35)}
.ft1-dialog p{font-size:13.5px;line-height:1.55;margin:0 0 8px}
.ft1-dhead{display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;font-weight:500}
.ft-explain{background:#fff;font-size:12.5px;color:#444441}
.ft-explain summary{cursor:pointer;font-weight:500;color:#2C2C2A}
.ft-explain dl{display:grid;grid-template-columns:110px 1fr;gap:2px 12px;margin:6px 0}
.ft-explain dt{font-weight:500}.ft-explain .ex{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:8px}
@media """ + NARROW + """{.ft-page{height:auto}.ft-grid{display:flex;flex-direction:column}.ft1-side{order:-1}
.ft-col{overflow:visible}.ft-col+.ft-col{border-left:0}.ft-top{position:sticky;top:0;z-index:10}
.ft-explain dl{grid-template-columns:80px 1fr}.ft-follow-box{display:none}
.mv-head,.mv-row{grid-template-columns:46px 66px minmax(0,1fr) 70px;gap:6px}
.ft1-row{grid-template-columns:18px 12px minmax(34px,1fr) 38px repeat(var(--n),45px);gap:3px;padding:5px 6px;
font-size:12px}.ft1-row .hz{padding-right:7px}
.ft1-row .pt{display:none}.ft1-row .sf{padding-right:4px}
.ft1-name span{display:none}}
"""


def transcript_html(m):
    """The transcript column: every turn, with the Chair's answers as cards whose header plays them. The classes and
    data-now attributes are the ones sync.js reads (.w[data-t], [data-now], .answer, .ft-follow)."""
    by_turn = {a["turn"]: (i, a) for i, a in enumerate(m["answers"])}
    out = []
    for t in m["turns"].itertuples():
        spans, now_as = m["spans"][t.turn], now_attr(m["now_labels"][t.turn])
        who = html.escape(t.speaker)
        if t.turn in by_turn:
            i, a = by_turn[t.turn]
            meta = f"{et(a['t0_ns'], seconds=False)} ET · {duration((a['end_ns'] - a['t0_ns']) / NS)}"
            if a["asker"]:
                meta += f" · to {html.escape(a['asker'])}"
            if a["estimated"]:
                meta += " · start time estimated"
            out.append(f'<div class="answer" data-i="{i}"><button type="button" class="ft1-play" data-i="{i}" '
                       'title="Play from the first word"><i class="material-icons" aria-hidden="true">play_arrow</i>'
                       f'{a["label"]}</button><span class="a-meta">{meta}</span>'
                       f'<div class="a-body" {now_as}>{spans}</div></div>')
        elif t.role == "reporter":
            out.append(f'<div class="t-rep" {now_as}><div class="t-who">{who} · question</div>{spans}</div>')
        else:
            out.append(f'<div class="t-mod" {now_as}><b>{who}</b> ({t.role}) {spans}</div>')
    out.append('<div class="ft-follow-box"><button type="button" class="ft-follow" hidden>↓ Back to the current '
               'word</button></div>')
    return "".join(out)


def strip_html(cm, answers):
    """The timeline: the whole press conference in one thin strip above the chart, each answer a band, with a clock
    label every 5 minutes underneath. It carries no numbers: onechart.js draws the ticked securities' lines in it
    (.ft1-slines), the stretch the chart is showing (.ft1-swin) and the word playing (.ft1-scur)."""
    v0, v1 = cm["view"]
    x = lambda wall_ms: round((wall_ms - v0) / (v1 - v0) * STRIP_W, 2)  # noqa: E731  (as onechart.js's stripX)
    bands, tags, shown = [], [], None
    gap = (v1 - v0) / 45  # a tag needs about this much room
    for i, (a, c) in enumerate(zip(answers, cm["answers"])):
        bands.append(f'<rect class="b" data-i="{i}" x="{x(c["t0"])}" y="0" width="{round(x(c["end"]) - x(c["t0"]), 2)}" '
                     f'height="{STRIP_H}"><title>{html.escape(a["label"])} · {c["et"]} ET</title></rect>')
        if shown is None or c["t0"] - shown >= gap:  # as figure(): a tag that would overprint is left out
            tags.append(f'<span class="ft1-stag" style="left:{x(c["t0"]) / 10:.2f}%">{html.escape(a["chip"])}</span>')
            shown = c["t0"]
    ticks = "".join(f'<span style="left:{x(t) / 10:.2f}%">{wall_clock(t)}</span>'
                    for t in range(-(-v0 // STRIP_TICK_MS) * STRIP_TICK_MS, v1 + 1, STRIP_TICK_MS))
    return (f'<div class="ft1-strip" title="The whole press conference: click to play from there">'
            f'<svg viewBox="0 0 {STRIP_W} {STRIP_H}" preserveAspectRatio="none" role="img" '
            f'aria-label="The whole press conference">{"".join(bands)}<g class="ft1-slines"></g>'
            f'<rect class="ft1-swin" x="0" y="1" width="0" height="{STRIP_H - 2}"/>'
            f'<line class="ft1-scur" x1="0" x2="0" y1="0" y2="{STRIP_H}" visibility="hidden"/></svg>'
            f'{"".join(tags)}</div><div class="ft1-saxis">{ticks}</div>')


def table_html(cm):
    """The checklist: one row per security with its tick box, colour swatch, name, its change so far (.sf: from the
    start of the press conference to the answer's first word), one cell per horizon (.hz) and one for the pointer
    (.pt). onechart.js fills the cells."""
    hz = "".join(f'<span class="n hz" title="Change from this answer\'s first word to {horizon_words(h)} '
                 f'after it">{horizon(h)}</span>' for h in cm["horizons"])
    began = cm["began_et"]
    rows = [f'<div class="ft1-row ft1-hd"><span></span><span></span><span>Security</span><span class="n sf" '
            f'title="Change from the start of the press conference ({began} ET) to this answer\'s first word">so far'
            f'</span>{hz}<span class="n pt" data-pt title="Each line\'s height at the time under the mouse: its change '
            f'since {html.escape(ZEROS[cm["zero"]])}">pointer'
            f'</span></div>']
    for sym in cm["symbols"]:
        about = instruments.ABOUT.get(sym, "")
        s = html.escape(sym)
        cells = "".join(f'<span class="n hz" data-h="{h}"></span>' for h in cm["horizons"])
        rows.append(f'<div class="ft1-row" data-sym="{s}" title="{html.escape(about)}">'
                    f'<input type="checkbox" aria-label="Show {s} on the chart"><span class="ft1-sw"></span>'
                    f'<button type="button" class="ft1-name"><b>{s}</b><span>{html.escape(short_name(about))}</span>'
                    f'</button><span class="n sf"></span>{cells}<span class="n pt">–</span></div>')
    return f'<div class="ft1-table" style="--n:{len(cm["horizons"])}">{"".join(rows)}</div>'


def side_head_html(zero=ZERO):
    """The chart's title, the switch for where its zero is, and what the lines measure. The follow button shows only
    while the chart is not following the audio."""
    buttons = "".join(f'<button type="button" data-zero="{z}" class="{"on" if z == zero else ""}" '
                      f'aria-pressed="{"true" if z == zero else "false"}">{html.escape(label)}</button>'
                      for z, label in ZEROS.items())
    return ('<div class="ft1-head"><span class="ft1-what"></span><button type="button" class="ft1-follow" hidden>'
            'Back to the current word</button></div>'
            f'<div class="ft1-zero" role="group" aria-label="Where the chart\'s zero is"><span>Zero at</span>{buttons}'
            '</div><div class="ft1-sub"></div>')


def side_foot_html(m, cm, date):
    """Under the chart: one key and one IEX credit for every line, the checklist, the notes and the footer."""
    key = (f'<div class="ft1-key">Each line is one security\'s IEX quote midpoint. Dark band: this answer\'s first '
           f'word {cm["u_text"]}. Shaded: the Chair\'s answers. Vertical line: the word playing now. The time axis '
           'counts from this answer\'s first word. The timeline on top is the whole press conference: click it to '
           f'play from there; its clock times are ET, as aired. {CHART_LABEL}. '
           f'<a href="{IEX_TERMS}" target="_blank" rel="noopener">{IEX_LINE}</a></div>')
    notes = (f'<div class="ft1-note" data-cap hidden>The chart draws at most {CAP} at once: untick one first.</div>'
             '<div class="ft1-note" data-audio hidden>The audio didn\'t start. Try the play button on the player.</div>'
             '<div class="ft1-key" data-legend>* (amber): read with care. The number also covers what came next, or '
             'the quote was wide or stale; point at it for which, and for whether it could be zero. Grey: no change, '
             'or small enough that it could be zero given our timing. In brackets: too short to time. So far: the '
             'change from the start of the press conference to this answer\'s first word; the columns after it: the '
             'change from that first word. Click a name for the detail; bars on the chart then show the range each '
             'of its moves could take if our timing is off.</div>')
    return key + table_html(cm) + notes + '<div class="ft1-detail" hidden></div>' + footer(date)


def fed_source(date):
    """The official transcript, the same URL fetch.py downloads from."""
    return fetch.FED_TRANSCRIPT.format(ymd=date.replace("-", ""))


def footer(date):
    return (f'<div class="ft-foot">Not investment advice. <a href="{IEX_TERMS}" target="_blank" rel="noopener">{IEX_LINE}</a> '
            f'<a href="{fed_source(date)}" target="_blank" rel="noopener">Transcript and audio: Board of Governors of the Federal '
            'Reserve System, public domain.</a> Prices are IEX\'s own best bid and offer, not the national best bid and '
            'offer (NBBO); the two midpoints are equal whenever IEX\'s spread is 1 cent, unless the NBBO is locked or '
            'crossed.</div>')


EXAMPLE_ROWS = [  # labelled examples of every state, drawn by the real renderer (Sep 16 has no greyed moves)
    dict(h_s=10, move_c=2.0, move_bp=2.5, move_lo_c=1.5, move_hi_c=2.5, base_mid=81.0, crosses_next_turn=False,
         wide=False, stale=False, below_anchor_resolution=False, reason=""),
    dict(h_s=30, move_c=-1.0, move_bp=-1.2, move_lo_c=-2.0, move_hi_c=0.5, base_mid=81.0, crosses_next_turn=False,
         wide=True, stale=False, below_anchor_resolution=False, reason=""),
    dict(h_s=60, move_c=-3.0, move_bp=-3.7, move_lo_c=-3.5, move_hi_c=-2.5, base_mid=81.0, crosses_next_turn=False,
         wide=False, stale=True, quiet=False, below_anchor_resolution=False, reason=""),
    dict(h_s=120, move_c=4.0, move_bp=4.9, move_lo_c=3.0, move_hi_c=5.0, base_mid=81.0, crosses_next_turn=True,
         wide=False, stale=False, below_anchor_resolution=False, reason=""),
    dict(h_s=2, move_c=0.5, move_bp=0.6, move_lo_c=0.0, move_hi_c=1.0, base_mid=81.0, crosses_next_turn=False,
         wide=False, stale=False, below_anchor_resolution=True, reason=""),
    dict(h_s=30, move_c=0.0, move_bp=0.0, move_lo_c=0.0, move_hi_c=0.0, base_mid=81.0, crosses_next_turn=False,
         wide=False, stale=True, quiet=True, below_anchor_resolution=False, reason=""),
]


def explainer(m):
    u = m["u"]
    abouts = "".join(f"<dt>{html.escape(s)}</dt><dd>{html.escape(v['about'] or s)}</dd>" for s, v in m["symbols"].items())
    rows, lines = moves_rows_html(EXAMPLE_ROWS, ["", "", "", "runs into Question 5", "", ""], u)
    notes = "".join(f'<div class="mv-line">{html.escape(x)}</div>' for x in lines)
    per_cent = and_list([f"{100 / v['price']:.1f} bp of {html.escape(s)}'s price (${v['price']:.0f})"
                         for s, v in m["symbols"].items() if v["price"] == v["price"]])  # NaN-safe
    one_cent = f"<dt>1 cent</dt><dd>About {per_cent}. A basis point (bp) is 1/100 of 1%.</dd>" if per_cent else ""
    return f"""<details open class="ft-explain"><summary>How to read this page</summary><dl>{abouts}
<dt>Bid / ask</dt><dd>The best prices to sell / buy on IEX right now; the gap between them is the spread.</dd>
<dt>Midpoint</dt><dd>Halfway between bid and ask: the dark line. With a 1-cent spread it moves in half-cent steps.</dd>
{one_cent}
<dt>Change</dt><dd>The midpoint 10, 30, 60 and 120 s after the answer's first word aired, minus the midpoint at that word.</dd>
<dt>±{u:.2f} s</dt><dd>We know when each word aired to about ±{u:.2f} s (from TV networks' on-screen clocks). The
range is every change you'd get if the word aired anywhere in that window.</dd>
<dt>Caution</dt><dd>Prices move all afternoon for many reasons. A change after an answer does not show that the answer
caused it.</dd></dl>
<div class="ex"><div class="mv-card"><div class="mv-title"><b>Examples, not real data</b> · how each kind of move
is shown</div>{rows}{notes}</div></div></details>"""


def help_html(m):
    return ('<dialog class="ft1-dialog"><div class="ft1-dhead"><span>How to read this page</span>'
            '<button type="button" class="ft1-close">Close</button></div>'
            '<p>Each line is one security\'s price, drawn as its change since a starting moment in basis points '
            '(1 bp is 1/100 of 1%), so funds at different prices can share one chart. "Zero at", above the chart, '
            'picks the starting moment. The start of the press conference: the lines run on from one answer to the '
            'next; a line\'s height at the answer\'s first word (the middle of the dark band) is "so far" in the '
            'table, and what it does in the next 30 s is the "+30 s" number. This answer\'s first word: every line starts the answer at zero, and its height '
            '30 s later is the "+30 s" number itself.</p>'
            '<p>The timeline on top is the whole press conference. The chart follows the audio to the answer on air; '
            'zoom by dragging, and "Back to the current word" follows again.</p>'
            '<p>Tick a box to draw a security and untick it to hide it. Click a name for that security\'s detail: the '
            'change in cents, and the range it could take if our timing is off.</p>'
            f'{explainer(m)}</dialog>')


def script_json(value):
    """JSON safe inside a <script>: the moves cards hold closing tags."""
    return json.dumps(value).replace("</", "<\\/")


# ---------------------------------------------------------------- the page

def root(date):
    """Build the page: everything goes in once, inside the HTTP page; after that the browser does the work."""
    from nicegui import ui

    m = model(date)
    cm = chart_model(m)
    ui.add_css(CSS)
    day = datetime.fromisoformat(date)
    with ui.element("div").classes("ft-page"):
        with ui.element("div").classes("ft-top"):
            ui.html(f'<span class="ft1-title">fedtape</span><span class="ft1-date">FOMC press conference, {day:%a %b} '
                    f'{day.day} {day.year}</span>', sanitize=False)
            audio = ui.audio(AUDIO_URL).style("height:36px;min-width:300px").mark("audio")
            # sync.js writes its own Now line into .ft-now (hidden here); onechart.js writes the short one beside it
            now = ui.html('<span class="ft-now">Now: —</span><span class="ft1-now"></span>',
                          sanitize=False).classes("ft1-now-box").mark("now")
            ui.html('<button type="button" class="ft1-help">How to read this</button>', sanitize=False)
        with ui.element("div").classes("ft-grid"):
            with ui.element("div").classes("ft-col"):
                ui.html(transcript_html(m), sanitize=False).mark("transcript")
            with ui.element("div").classes("ft-col ft1-side"):
                ui.html(strip_html(cm, m["answers"]) + side_head_html(), sanitize=False).mark("strip")
                with ui.element("div").classes("ft1-chart"):
                    plot = ui.plotly(figure(cm, m["answers"])).classes("w-full").mark("plot")
                ui.html(side_foot_html(m, cm, date), sanitize=False).mark("table")
        ui.html(help_html(m), sanitize=False)
    ft = {"air_t0_ms": m["air0_ns"] // 10**6, "et_offset_ms": m["offset_ms"], "u_text": cm["u_text"],
          "audio": audio.id, "now": now.id, "narrow": NARROW}  # what sync.js reads, and onechart.js some of it
    ui.add_head_html(f"<script>window.FT = {json.dumps(ft)};</script>")
    ui.add_head_html(f"<script>window.FT1 = {script_json(dict(cm, plot=plot.id))};</script>")
    ui.add_head_html(f"<script>{SYNC_JS}</script>")
    ui.add_head_html(f"<script>{ONECHART_JS}</script>")


def setup(date=config.DATE):
    """Register the media route and the page; call once per process (and once per test, after NiceGUI's reset)."""
    from nicegui import app, ui

    app.add_media_file(local_file=config.RAW / date / "audio.wav", url_path=AUDIO_URL)

    @ui.page("/")
    def index():
        root(date)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", default=config.DATE, help="event date YYYY-MM-DD (default %(default)s)")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args(argv)
    from nicegui import ui

    model(args.date)  # build (and check) everything before serving
    setup(args.date)
    ui.run(host="127.0.0.1", port=args.port, show=False, reload=False, title="fedtape replay")


if __name__ in {"__main__", "__mp_main__"}:
    main()
