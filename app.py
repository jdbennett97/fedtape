"""Steps 6a and 6b: the replay page.

    uv run python app.py                 # then open http://127.0.0.1:8080
    uv run python app.py --port 8081 --date 2026-09-16

One page: the Fed's audio, the official transcript (every word tagged with its audio time), and for each instrument in
INSTRUMENTS a moves card and a price chart. Clicking an answer plays it from its first word and shows what each price
did 10, 30, 60 and 120 s later, with the range of each change if the anchor clock is off by up to uncertainty_s.
During playback (Step 6b, sync.js) the word being spoken is highlighted, a cursor on each chart sits at its start and
the Now line shows its time, all in the browser: playback sends nothing to the server.

Everything comes from data/derived/<date>/ plus the raw audio.wav, served read-only through NiceGUI's media route
(HTTP range requests, so seeking is exact). The page makes no network calls: NiceGUI serves every asset, plotly.js
included, from /_nicegui/. Each figure is built once; afterwards only Plotly.relayout touches it, so Step 6b's
per-word cursor never resends a figure. The audio is passed to ui.audio as a URL string, never a Path: a Path makes a
shared auto route that NiceGUI deletes when any tab closes (found in the Step 6a research, 2026-10-02).
"""
import argparse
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
CHART_LABEL = "IEX-only prices: IEX quote midpoint (line), IEX trades (dots)"
INK, AMBER, GREY = "#2C2C2A", "#BA7517", "#B4B2A9"
CURSOR = "#D85A30"  # Step 6b's playback cursor: full height, unlike the short amber whiskers
SLOT_SHAPES, SLOT_NOTES = 8, 6  # shapes[0..7] and annotations[0..5] are fixed slots; static ones follow
BAND = (0, 1)  # trace indices of the ask and bid lines: sync.js refits the price axis from them when it turns the page
Y_PAD, Y_MIN_SPAN = 0.015, 0.10  # $ around the prices in an answer's view, and the narrowest price axis
NARROW = "(max-width:1000px)"  # the stacked (phone) layout, in the CSS and in sync.js
SYNC_JS = Path(__file__).with_name("sync.js").read_text(encoding="utf-8")  # Step 6b, inlined into the page
NS = 10**9


# ---------------------------------------------------------------- time and number helpers

def et_offset_ms(date):
    """New York's UTC offset on the event date, in ms (from config.ET, never typed in)."""
    return int(config.ET.utcoffset(datetime.fromisoformat(date).replace(hour=12)).total_seconds() * 1000)


def xts(utc_ns, offset_ms, unit="ms"):
    """Plotly date-axis values as naive New York wall-clock strings. Plotly shows a numeric date in the viewer's own
    time zone (seen: 2:30 PM ET drawn as 7:30 AM in a Los Angeles browser) but a string exactly as written."""
    ns = np.asarray(utc_ns, dtype=np.int64)  # integers: float64 can't hold ns since the epoch (4 points came out 1 ms off)
    ms = (ns + 500_000) // 1_000_000 + offset_ms
    return np.datetime_as_string(ms.astype("datetime64[ms]"), unit=unit).tolist()


def xt(utc_ns, offset_ms):
    return xts([utc_ns], offset_ms)[0]


def et(utc_ns, seconds=True):
    t = datetime.fromtimestamp(utc_ns / NS, tz=timezone.utc).astimezone(config.ET)
    return t.strftime("%I:%M:%S %p" if seconds else "%I:%M %p").lstrip("0")


def utc_clock(utc_ns):
    t = datetime.fromtimestamp(utc_ns // NS, tz=timezone.utc)
    return f"{t:%H:%M:%S}.{utc_ns % NS // 10**6:03d}"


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
    """'a', 'a and b', 'a, b and c': the funds in the header and the explainer."""
    return " and ".join([", ".join(items[:-1]), items[-1]] if len(items) > 1 else items)


def clock(seconds):
    m, s = divmod(int(seconds), 60)
    return f"{m}:{s:02d}"


# ---------------------------------------------------------------- the model, built once per process

def word_ms(air0_ns, t_audio):
    """A word's data-t in integer ms: its UTC time cut to the ms (as utc_clock prints it), minus air_t0 cut to the ms.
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


def steps(ts_ns, values, offset_ms, unit="ms"):
    """An hv step series keeping only the points where the value changes (exact for hv lines), plus the last."""
    values = np.asarray(values)
    if len(values) == 0:
        return [], []
    keep = np.r_[True, values[1:] != values[:-1]]
    keep[-1] = True
    return xts(np.asarray(ts_ns)[keep], offset_ms, unit), [round(float(v), 4) for v in values[keep]]


def standing(q, lo_ns, hi_ns):
    """The quotes that set the price over [lo_ns, hi_ns]: the one standing at lo_ns plus every update up to hi_ns."""
    ts = q.ts_utc_ns.to_numpy()
    first = max(int(np.searchsorted(ts, lo_ns, side="right")) - 1, 0)
    return q.iloc[first:int(np.searchsorted(ts, hi_ns, side="right"))]


def figure(sym, about, data, answers, offset_ms, on_air, u, statement, window):
    """The chart for one instrument as a plain dict, built once. shapes[0..7] and annotations[0..5] are slots that
    a click fills through Plotly.relayout; shapes[0] is Step 6b's cursor, which only sync.js moves. Every series is
    drawn from the exact quote and trade times (a band from 1 s bars trailed the line by up to 1 s)."""
    q, t = data["quotes"], data["trades"]
    mx, my = steps(q.ts_utc_ns, (q.bid + q.ask) / 2, offset_ms)
    bx, by = steps(q.ts_utc_ns, q.bid, offset_ms)
    ax, ay = steps(q.ts_utc_ns, q.ask, offset_ms)

    def y_range(lo_ns, hi_ns):  # over the x range shown (from the broadcast alone, TLT's dip after it was cut off)
        held = standing(q, lo_ns, hi_ns)
        if held.empty:
            return [0, 1]
        return [round(float(held.bid.min()) - 0.02, 4), round(float(held.ask.max()) + 0.02, 4)]

    last_end = max(a["t0_ns"] for a in answers) + 120 * NS
    air = (on_air[0] - 65 * NS, max(on_air[1], last_end) + 50 * NS)
    x_air, x_all = [xt(ns, offset_ms) for ns in air], [xt(ns, offset_ms) for ns in window]
    y_air, y_all = y_range(*air), y_range(*window)
    slot_line = {"type": "line", "xref": "x", "yref": "y", "x0": x_air[0], "x1": x_air[0], "y0": y_air[0], "y1": y_air[0],
                 "visible": False, "line": {"color": INK, "width": 1}}
    band = dict(slot_line, type="rect", yref="paper", y0=0, y1=1, line={"width": 0}, layer="below")
    shapes = [dict(slot_line, yref="paper", y0=0, y1=1, line={"color": CURSOR, "width": 1.5}),  # 0: Step 6b cursor
              dict(band, fillcolor="rgba(29,158,117,0.14)"),  # 1: the selected answer (full height at any zoom)
              dict(band, fillcolor="rgba(127,119,221,0.28)"),  # 2: first word +/- uncertainty_s
              dict(slot_line, line={"color": "#888780", "width": 1, "dash": "dash"})]  # 3: price at first word
    shapes += [dict(slot_line, line={"color": INK, "width": 5}, opacity=0.35) for _ in range(4)]  # 4-7: whiskers
    shapes.append({"type": "line", "xref": "x", "yref": "paper", "x0": xt(statement, offset_ms),
                   "x1": xt(statement, offset_ms), "y0": 0, "y1": 1, "line": {"color": GREY, "width": 1, "dash": "dot"}})
    shapes.append({"type": "rect", "xref": "x", "yref": "paper", "x0": xt(on_air[0], offset_ms),
                   "x1": xt(on_air[1], offset_ms), "y0": 0, "y1": 1, "line": {"width": 0},
                   "fillcolor": "rgba(136,135,128,0.05)", "layer": "below"})
    notes = [{"text": CHART_LABEL, "xref": "paper", "yref": "paper", "x": 0, "y": 1.0, "xanchor": "left",
              "yanchor": "bottom", "xshift": -50, "showarrow": False, "font": {"size": 10, "color": "#5F5E5A"}}]
    notes += [{"text": "", "xref": "x", "yref": "y", "axref": "x", "ayref": "y", "x": x_air[0], "y": y_air[0],
               "ax": x_air[0], "ay": y_air[0], "visible": False, "showarrow": True, "arrowhead": 2, "arrowsize": 1,
               "arrowwidth": 1.4, "arrowcolor": INK, "font": {"size": 10, "color": INK}, "yanchor": "bottom"}
              for _ in range(4)]  # 1-4: arrows from the price at the first word to the price at t0 + h
    notes.append({"text": f"first word ±{u:.2f} s", "xref": "x", "yref": "paper", "x": x_air[0], "y": 0,
                  "yanchor": "bottom", "xanchor": "left", "showarrow": False, "visible": False,
                  "font": {"size": 10, "color": "#534AB7"}})  # 5
    notes.append({"text": f"FOMC statement, {et(statement, seconds=False)}", "xref": "x", "yref": "paper", "x": xt(statement, offset_ms),
                  "y": 0.9, "yanchor": "top", "xanchor": "left", "showarrow": False,
                  "font": {"size": 10, "color": "#888780"}})
    for a in answers:
        shapes.append({"type": "rect", "xref": "x", "yref": "paper", "x0": xt(a["t0_ns"], offset_ms),
                       "x1": xt(a["end_ns"], offset_ms), "y0": 0, "y1": 1, "line": {"width": 0},
                       "fillcolor": "rgba(29,158,117,0.06)", "layer": "below"})
        notes.append({"text": a["chip"] if a["kind"] != "answer" else f"A{a['chip']}", "xref": "x", "yref": "paper",
                      "x": xt(a["t0_ns"], offset_ms), "y": 1, "yanchor": "top", "xanchor": "left",
                      "showarrow": False, "font": {"size": 9, "color": "#0F6E56"}})
    clear = {f"shapes[{k}].visible": False for k in range(1, SLOT_SHAPES)}
    clear |= {f"annotations[{k}].visible": False for k in range(1, SLOT_NOTES)}
    labels = range(SLOT_NOTES + 1, len(notes))  # the answer tags: readable over the press conference, a blur all afternoon
    name = about.split(":")[0]  # the fund's name; the description is in the explainer
    title = f"<b>{html.escape(sym)}</b>" + (f" · {html.escape(name)}" if name else "")
    when = "%{x|%-I:%M:%S.%L %p}"
    return {
        "data": [
            {"type": "scattergl", "mode": "lines", "x": ax, "y": ay, "line": {"width": 0, "shape": "hv"},
             "hoverinfo": "skip", "name": "IEX ask"},
            {"type": "scattergl", "mode": "lines", "x": bx, "y": by, "line": {"width": 0, "shape": "hv"},
             "fill": "tonexty", "fillcolor": "rgba(136,135,128,0.22)", "hoverinfo": "skip", "name": "IEX bid–ask"},
            {"type": "scattergl", "mode": "lines", "x": mx, "y": my, "line": {"color": INK, "width": 1.6, "shape": "hv"},
             "name": "IEX quote midpoint", "hovertemplate": f"{when}<br>midpoint $%{{y:.3f}}<extra></extra>"},
            {"type": "scattergl", "mode": "markers", "x": xts(t.ts_utc_ns, offset_ms),
             "y": [round(float(p), 4) for p in t.price], "customdata": [int(s) for s in t["size"]],
             "marker": {"size": 4, "color": "#378ADD", "opacity": 0.55}, "name": "IEX trades (odd lots left out)",
             "hovertemplate": f"{when}<br>trade $%{{y:.3f}} × %{{customdata}} sh<extra></extra>"},
        ],
        "layout": {
            "title": {"text": title, "x": 0, "xanchor": "left", "y": 0.985, "yanchor": "top", "font": {"size": 13}},
            "height": 340, "margin": {"l": 56, "r": 12, "t": 52, "b": 58}, "hovermode": "closest",
            "showlegend": False,  # the legend is HTML under the chart, so it wraps on a phone
            "plot_bgcolor": "#ffffff", "paper_bgcolor": "#ffffff",
            "xaxis": {"type": "date", "range": x_air, "showgrid": False, "hoverformat": "%-I:%M:%S.%L %p",
                      "tickformatstops": [{"dtickrange": [None, 60_000], "value": "%-I:%M:%S"},
                                          {"dtickrange": [60_000, None], "value": "%-I:%M %p"}]},
            "yaxis": {"range": y_air, "tickprefix": "$", "tickformat": ".2f", "gridcolor": "#EEEDE8"},
            "shapes": shapes, "annotations": notes,
            "updatemenus": [{"type": "buttons", "direction": "right", "x": 0, "xanchor": "left", "y": -0.16,
                             "yanchor": "top", "showactive": False, "pad": {"t": 0}, "font": {"size": 10},
                             "buttons": [{"label": "Press conference", "method": "relayout",
                                          "args": [{"xaxis.range": x_air, "yaxis.range": y_air, **clear,
                                                    **{f"annotations[{k}].visible": True for k in labels}}]},
                                         {"label": "Whole afternoon", "method": "relayout",
                                          "args": [{"xaxis.range": x_all, "yaxis.range": y_all, **clear,
                                                    **{f"annotations[{k}].visible": False for k in labels}}]}]}],
        },
        "config": {"displaylogo": False, "responsive": True, "scrollZoom": False, "displayModeBar": False,
                   "doubleClick": "reset"},
    }


def patch(rows, answer, data, offset_ms, u, intos, n_labels):
    """The Plotly.relayout keys (dotted paths only) that show one answer on one chart; it also turns the answer tags
    back on after the 'Whole afternoon' button hid them."""
    t0, end = answer["t0_ns"], answer["end_ns"]
    lo_ns, hi_ns = t0 - 15 * NS, t0 + 135 * NS
    win = standing(data["quotes"], lo_ns, hi_ns)  # includes the quote standing at t0, so the first-word price too
    ok = [r for r in rows if not r.get("reason")]
    ys = list(win.bid) + list(win.ask) + [r["base_mid"] + r[k] / 100 for r in ok for k in ("move_lo_c", "move_hi_c")]
    y0, y1 = (min(ys) - Y_PAD, max(ys) + Y_PAD) if ys else (0, 1)
    if y1 - y0 < Y_MIN_SPAN:
        mid = (y0 + y1) / 2
        y0, y1 = mid - Y_MIN_SPAN / 2, mid + Y_MIN_SPAN / 2
    x = lambda ns: xt(ns, offset_ms)  # noqa: E731
    p = {"xaxis.range": [x(lo_ns), x(hi_ns)], "yaxis.range": [round(y0, 4), round(y1, 4)],
         "shapes[1].x0": x(t0), "shapes[1].x1": x(end), "shapes[1].visible": True,
         "shapes[2].x0": x(t0 - round(u * NS)), "shapes[2].x1": x(t0 + round(u * NS)), "shapes[2].visible": True,
         "annotations[5].x": x(t0 + round(u * NS)), "annotations[5].visible": True}
    p |= {f"annotations[{k}].visible": True for k in range(SLOT_NOTES + 1, SLOT_NOTES + 1 + n_labels)}  # answer tags
    base = ok[0]["base_mid"] if ok else None
    if base is not None:
        p |= {"shapes[3].x0": x(t0), "shapes[3].x1": x(t0 + max(int(r["h_s"]) for r in rows) * NS),
              "shapes[3].y0": base, "shapes[3].y1": base, "shapes[3].visible": True}
    else:
        p["shapes[3].visible"] = False
    for k, (r, into) in enumerate(zip(rows[:4], intos[:4])):
        if r.get("reason"):
            p[f"shapes[{4 + k}].visible"] = False
            p[f"annotations[{1 + k}].visible"] = False
            continue
        cls, _, _ = move_view(r, into, u)
        color = GREY if "mv-grey" in cls else AMBER if "mv-flag" in cls else INK
        xh = x(t0 + int(r["h_s"]) * NS)
        p |= {f"shapes[{4 + k}].x0": xh, f"shapes[{4 + k}].x1": xh,
              f"shapes[{4 + k}].y0": r["base_mid"] + r["move_lo_c"] / 100,
              f"shapes[{4 + k}].y1": r["base_mid"] + r["move_hi_c"] / 100,
              f"shapes[{4 + k}].line.color": color, f"shapes[{4 + k}].visible": True,
              f"annotations[{1 + k}].x": xh, f"annotations[{1 + k}].y": r["end_mid"],
              f"annotations[{1 + k}].ax": xh, f"annotations[{1 + k}].ay": r["base_mid"],
              f"annotations[{1 + k}].text": f"{signed(r['move_c'])}¢" + (" (too short)" if "mv-grey" in cls else ""),
              # the label sits at the arrow's tail: put it on the side away from the arrow so it doesn't hide it
              f"annotations[{1 + k}].yanchor": "top" if r["end_mid"] > r["base_mid"] else "bottom",
              f"annotations[{1 + k}].showarrow": bool(r["move_c"]),  # a 0.0¢ arrow is just a head pointing nowhere
              f"annotations[{1 + k}].arrowcolor": color, f"annotations[{1 + k}].font.color": color,
              f"annotations[{1 + k}].visible": True}
    return p


def quiet_moves(m, gapless):
    """Which stale moves only went quiet: both ends' standing quotes valid, on a feed that lost no messages. Moves
    files built before the validity columns existed count as stale."""
    both_valid = m.get("base_quote_valid", False) & m.get("end_quote_valid", False)
    return m.stale & both_valid & bool(gapless)


def load_symbol(date, sym, src):
    out = config.DERIVED / date
    paths = {"bars": out / f"bars_{sym}.parquet", "moves": out / f"moves_{sym}.parquet"}
    missing = [p.name for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{', '.join(missing)} not built: run `uv run python iex.py`, then `uv run python bars.py`")
    source = bars.READERS[src]
    trades, quotes = source.trades(sym, date), source.quotes(sym, date)
    lo, hi = config.window_ns(date)
    trades = trades[bars.price_eligible(trades) & (trades.ts_utc_ns >= lo) & (trades.ts_utc_ns < hi)]
    quotes = quotes[bars.valid_quotes(quotes)].drop_duplicates("ts_utc_ns", keep="last")  # one state per ns: feed order
    return {"bars": pd.read_parquet(paths["bars"]), "moves": pd.read_parquet(paths["moves"]), "trades": trades,
            "quotes": quotes, "gapless": bool(getattr(source, "gapless", lambda d: False)(date))}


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
    statement = config.on_date(date, config.STATEMENT_ET)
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
        cards, patches, moves = {}, {}, {}
        for a in answers:
            rows = [dict(r._asdict(), tip=tip(r._asdict()) if not r.reason else "")
                    for r in m[m.turn == a["turn"]].sort_values("h_s").itertuples(index=False)]
            intos = [runs_into(a["t0_ns"] + int(r["h_s"]) * NS, a["turn"], turn_start_ns, turn_ids, names, on_air[1])
                     for r in rows]
            note = (f"The broadcast ended at {et(on_air[1])}; windows that end after it also cover trading after the "
                    "press conference." if a["kind"] == "closing" else "")
            cards[a["turn"]] = moves_card(sym, about, rows, intos, u, note)
            moves[a["turn"]] = list(zip(rows, intos))  # the rows themselves, for onechart.py's table
            patches[a["turn"]] = patch(rows, a, data, offset, u, intos, len(answers))
        priced = m[m.reason == ""]
        zero = sum(direction(r) == "could be zero" for r in priced.to_dict("records"))
        counts = (f"Of {len(m)} {sym} moves: {int(priced.crosses_next_turn.sum())} run into a later turn, "
                  f"{int(priced.wide.sum())} had a wide quote, {int((priced.stale & ~priced.quiet).sum())} a stale "
                  f"quote, {int(priced.quiet.sum())} a quote unchanged for over 5 s, "
                  f"{int(priced.below_anchor_resolution.sum())} too short to time; {zero} could be zero over the clock "
                  "range" + (f"; {len(m) - len(priced)} have no price." if len(priced) < len(m) else "."))
        mids = (data["quotes"].bid + data["quotes"].ask) / 2
        held = data["quotes"].ts_utc_ns.between(*on_air)
        price = float(mids[held].mean()) if held.any() else float("nan")
        model["symbols"][sym] = {"about": about, "price": price, "cards": cards, "patches": patches, "moves": moves,
                                 "counts": counts,
                                 "figure": figure(sym, about, data, answers, offset, on_air, u, statement,
                                                  config.window_ns(date))}
    return model


@cache
def model(date):
    return build_model(date, dict(instruments.INSTRUMENTS))


# ---------------------------------------------------------------- the page

CSS = """
.nicegui-content{padding:0!important;gap:0!important}
body{background:#FAFAF8;color:#2C2C2A}
.ft-page{display:flex;flex-direction:column;height:100vh;width:100%}
.ft-top{padding:10px 18px;border-bottom:1px solid #E5E3DC;background:#fff}
.ft-title{font-size:15px;font-weight:500}.ft-sub{font-size:12.5px;color:#5F5E5A}
.ft-row{display:flex;align-items:center;gap:14px;flex-wrap:wrap;margin-top:6px}
.ft-now{font-size:12.5px;color:#444441}
.ft-chips .q-btn{min-height:22px;padding:0 8px;font-size:11.5px;border-radius:999px}
.ft-chips .chip-on{background:#E6F1FB!important;color:#0C447C!important}
.ft-explain{padding:8px 12px;border:1px solid #E5E3DC;border-radius:12px;background:#fff;font-size:12.5px;
color:#444441;margin-bottom:12px}
.ft-explain summary{cursor:pointer;font-weight:500;color:#2C2C2A}
.ft-explain dl{display:grid;grid-template-columns:110px 1fr;gap:2px 12px;margin:6px 0}
.ft-explain dt{font-weight:500}.ft-explain .ex{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:8px}
.ft-grid{flex:1;min-height:0;display:grid;grid-template-columns:minmax(0,5fr) minmax(0,7fr)}
.ft-col{overflow-y:auto;padding:12px 18px}.ft-col+.ft-col{border-left:1px solid #E5E3DC}
.t-mod{font-size:12.5px;color:#888780;margin:6px 0}.t-rep{font-size:13px;color:#5F5E5A;margin:10px 0}
.t-who{font-size:11.5px;font-weight:500;letter-spacing:.02em;color:#5F5E5A;margin-bottom:2px}
.answer{border:1px solid #E5E3DC;border-radius:12px;padding:8px 12px;margin:10px 0;background:#fff;width:100%}
.answer.selected{border-color:#85B7EB;background:#F5F9FD}
.a-head{font-size:11.5px;color:#0F6E56;font-weight:500}.a-meta{font-size:11.5px;color:#5F5E5A}
.a-body{font-size:13.5px;line-height:1.6;margin-top:4px}
.w.now{background:#ffe9a8;border-radius:3px}
.ft-follow-box{position:sticky;bottom:12px;height:0;z-index:5}
.ft-follow{position:absolute;bottom:0;left:50%;transform:translateX(-50%);border:1px solid #85B7EB;border-radius:999px;
background:#E6F1FB;color:#0C447C;font-size:12px;padding:3px 12px;cursor:pointer;white-space:nowrap}
.mv-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:10px;margin:8px 0}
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
.ft-sel{font-size:13px;font-weight:500;margin:2px 0 4px}.ft-empty{font-size:13px;color:#5F5E5A;margin:6px 0}
.ft-chart{border:1px solid #E5E3DC;border-radius:12px;padding:6px 8px;background:#fff;margin:10px 0}
.ft-cite{font-size:11px;color:#888780;margin:2px 4px}.ft-cite a,.ft-foot a{color:#185FA5}
.ft-counts{font-size:12px;color:#5F5E5A;margin:2px 0 10px}
.ft-foot{font-size:11.5px;color:#888780;border-top:1px solid #E5E3DC;padding-top:8px;margin-top:12px}
.ft-legend{display:flex;flex-wrap:wrap;gap:4px 12px;font-size:11px;color:#5F5E5A;margin:0 4px 2px}
.ft-legend .lg{display:inline-flex;align-items:center;gap:4px}.ft-legend .sw{display:inline-block;width:12px}
@media """ + NARROW + """{.ft-page{height:auto}.ft-grid{display:block}.ft-col{overflow:visible}
.ft-col+.ft-col{border-left:0}.ft-top{position:sticky;top:0;z-index:10}
.ft-explain dl{grid-template-columns:80px 1fr}.mv-grid{grid-template-columns:minmax(0,1fr)}
.mv-head,.mv-row{grid-template-columns:46px 66px minmax(0,1fr) 70px;gap:6px}.ft-follow-box{display:none}}
"""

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


def legend(u):
    """The chart's legend as HTML under the plot, so it wraps on a phone (a Plotly legend covered the title there)."""
    item = '<span class="lg"><span class="sw" style="{}"></span>{}</span>'
    return ('<div class="ft-legend">' + "".join(item.format(s, t) for s, t in [
        (f"height:2px;background:{INK}", "IEX quote midpoint"),
        ("height:9px;background:rgba(136,135,128,0.35)", "IEX bid–ask"),
        ("height:6px;width:6px;border-radius:50%;background:#378ADD", "IEX trades (odd lots left out)"),
        ("height:9px;background:rgba(127,119,221,0.5)", f"first word ±{u:.2f} s"),
        ("height:12px;width:4px;background:#888780", f"range if the clock is off ±{u:.2f} s"),
        ("height:9px;background:rgba(29,158,117,0.25)", "the Chair's answers"),
        (f"height:12px;width:2px;background:{CURSOR}", "the word playing now"),
    ]) + '<span class="lg">Times are ET, as aired.</span></div>')


def fed_source(date):
    """The official transcript, the same URL fetch.py downloads from."""
    return fetch.FED_TRANSCRIPT.format(ymd=date.replace("-", ""))


def footer(date):
    return (f'<div class="ft-foot">Not investment advice. <a href="{IEX_TERMS}" target="_blank" rel="noopener">{IEX_LINE}</a> '
            f'<a href="{fed_source(date)}" target="_blank" rel="noopener">Transcript and audio: Board of Governors of the Federal '
            'Reserve System, public domain.</a> Prices are IEX\'s own best bid and offer, not the national best bid and '
            'offer (NBBO); the two midpoints are equal whenever IEX\'s spread is 1 cent, unless the NBBO is locked or '
            'crossed.</div>')


def root(date):
    """Build the page. Figures go in once, inside the HTTP page; clicks only send small messages."""
    from nicegui import ui

    m = model(date)
    ui.add_css(CSS)
    page = ui.element("div").classes("ft-page")
    state = {"turn": None}
    cards, chips, boxes, plots = {}, {}, {}, {}

    def play_here(t):
        """Seek, then play, in the browser inside the click itself: playback starts in tens of ms, before the server
        round trip and the redraw of the cards and charts (Gate 6a measured up to 0.83 s through Python), and the user
        gesture lets play() through. emit() then runs select() for the panels. A play() that fails (other than being
        cut short by the next click, AbortError) is logged and reported on the page."""
        return (f"(e) => {{ const a = getHtmlElement({audio.id}); a.currentTime = {t}; "
                "a.play().catch((err) => { if (err.name !== 'AbortError') { console.warn('fedtape: audio did not start', "
                "err); emitEvent('ft_audio_failed', err.name); } }); emit(); }")

    ui.on("ft_audio_failed", lambda e: ui.notify(f"The audio didn't start ({e.args}). Try the play button on the "
                                                 "player.", type="warning"))
    day = datetime.fromisoformat(date)
    funds = and_list(list(m["symbols"]))
    with page:
        with ui.element("div").classes("ft-top"):
            ui.html(f'<div class="ft-title">fedtape · FOMC press conference, {day:%a %b} {day.day} {day.year}</div>'
                    f'<div class="ft-sub">Hear what the Fed Chair said and see what {html.escape(funds)} did in the '
                    'seconds after. Click any answer to start. All times are US Eastern (ET), as aired.</div>',
                    sanitize=False)
            with ui.element("div").classes("ft-row"):
                audio = ui.audio(AUDIO_URL).style("height:36px;min-width:360px").mark("audio")
                now = ui.html('<span class="ft-now">Now: —</span>', sanitize=False).mark("now")
            with ui.element("div").classes("ft-row ft-chips"):
                ui.html('<span class="ft-sub">Answers:</span>', sanitize=False)
                for a in m["answers"]:
                    chips[a["turn"]] = ui.button(a["chip"]).props("flat dense no-caps").mark(f"chip-{a['turn']}").on(
                        "click", lambda _, t=a["turn"]: select(t, True), js_handler=play_here(a["t_start"]))
        with ui.element("div").classes("ft-grid"):
            with ui.element("div").classes("ft-col"):
                ui.html(explainer(m), sanitize=False)  # read first, then it scrolls away with the transcript
                by_turn = {a["turn"]: a for a in m["answers"]}
                for t in m["turns"].itertuples():
                    spans = m["spans"][t.turn]
                    now_as = now_attr(m["now_labels"][t.turn])
                    if t.turn in by_turn:
                        a = by_turn[t.turn]
                        meta = f"aired {et(a['t0_ns'])} ET (±{m['u']:.2f} s) · {duration((a['end_ns'] - a['t0_ns']) / NS)}"
                        if a["asker"]:
                            meta += f" · to {html.escape(a['asker'])}"
                        if a["estimated"]:
                            meta += " · * start time estimated from the words around it"
                        with ui.element("div").classes("answer").mark(f"card-{t.turn}") as card:
                            ui.html(f'<div class="a-head">{a["label"].upper()} · {html.escape(t.speaker)}</div>'
                                    f'<div class="a-meta">{meta}</div>', sanitize=False)
                            ui.button("Play answer", icon="play_arrow").props("flat dense no-caps size=sm").mark(
                                f"answer-{t.turn}").on("click", lambda _, tt=t.turn: select(tt),
                                                       js_handler=play_here(a["t_start"]))
                            ui.html(f'<div class="a-body" {now_as}>{spans}</div>', sanitize=False)
                        cards[t.turn] = card
                    elif t.role == "reporter":
                        ui.html(f'<div class="t-rep" {now_as}><div class="t-who">{html.escape(t.speaker)} · question'
                                f'</div>{spans}</div>', sanitize=False)
                    else:
                        ui.html(f'<div class="t-mod" {now_as}><b>{html.escape(t.speaker)}</b> ({t.role}) {spans}</div>',
                                sanitize=False)
                # shown by sync.js once the reader scrolls the transcript during playback (two-column layout only)
                ui.html('<button type="button" class="ft-follow" hidden>↓ Back to the current word</button>',
                        sanitize=False).classes("ft-follow-box").mark("follow")
            with ui.element("div").classes("ft-col"):
                header = ui.html('<div class="ft-empty">Click any answer (the Play answer buttons, or the row of '
                                 'numbers above) to hear it from its first word. This panel then shows what each price '
                                 'did 10, 30, 60 and 120 s later.</div>', sanitize=False).classes("ft-sel-box").mark(
                                     "selected")
                with ui.element("div").classes("mv-grid"):
                    for sym in m["symbols"]:
                        boxes[sym] = ui.html("", sanitize=False).mark(f"moves-{sym}")
                for sym, s in m["symbols"].items():
                    with ui.element("div").classes("ft-chart"):
                        plots[sym] = ui.plotly(s["figure"]).classes("w-full").mark(f"plot-{sym}")
                        ui.html(legend(m["u"]) + f'<div class="ft-cite">{CHART_LABEL}. <a href="{IEX_TERMS}" '
                                f'target="_blank" rel="noopener">{IEX_LINE}</a></div>', sanitize=False)
                    ui.html(f'<div class="ft-counts">{html.escape(s["counts"])}</div>', sanitize=False)
                ui.html(footer(date), sanitize=False)

    def select(turn, from_rail=False):
        """The panels for one answer (the click's js_handler has already started the audio at its first word)."""
        a = by_turn[turn]
        prev = state["turn"]
        if prev is not None:
            cards[prev].classes(remove="selected")
            chips[prev].classes(remove="chip-on")
        cards[turn].classes(add="selected")
        chips[turn].classes(add="chip-on")
        state["turn"] = turn
        to = f" · to {html.escape(a['asker'])}" if a["asker"] else ""
        header.set_content(f'<div class="ft-sel">{a["label"]}{to} · first word aired {et(a["t0_ns"])} ET '
                           f'±{m["u"]:.2f} s <span class="ft-sub">({clock(a["t_start"])} into the recording, '
                           f'{utc_clock(a["t0_ns"])} UTC)</span></div>')
        # the Now line is sync.js's alone from here on: it follows the audio (and a set_content would overwrite it)
        for sym, s in m["symbols"].items():
            boxes[sym].set_content(s["cards"][turn])
            plots[sym].run_plot_method("relayout", s["patches"][turn])
        # stacked (narrow) layout: show the result, which sits below the transcript; wide layout: a chip click brings
        # the answer into the transcript column
        go = '.scrollIntoView({block:"start",behavior:"smooth"})'
        narrow = (f"const h = getHtmlElement({header.id}), bar = document.querySelector('.ft-top').offsetHeight; "
                  "window.scrollTo({top: h.getBoundingClientRect().top + scrollY - bar - 8, behavior: 'smooth'});")
        ui.run_javascript(f"if (window.matchMedia({json.dumps(NARROW)}).matches) {{ {narrow} }}"  # below the sticky bar
                          + (f" else getHtmlElement({cards[turn].id}){go};" if from_rail else ""))

    hooks = {"air_t0_ms": m["air0_ns"] // 10**6, "et_offset_ms": m["offset_ms"], "u_text": f"±{m['u']:.2f} s",
             "audio": audio.id, "now": now.id,
             "plots": {sym: p.id for sym, p in plots.items()}, "band": BAND, "y_pad": Y_PAD, "y_min": Y_MIN_SPAN,
             "narrow": NARROW}
    ui.add_head_html(f"<script>window.FT = {json.dumps(hooks)};</script>")  # what sync.js reads
    ui.add_head_html(f"<script>{SYNC_JS}</script>")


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
