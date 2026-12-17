"""Step 8 (prototype): the replay page with ONE shared chart.

    uv run python onechart.py                 # then open http://127.0.0.1:8080/next (the current page stays at /)
    uv run python onechart.py --port 8082

User decisions, 2026-12-15: every security goes on one chart, drawn as its change since a base time in basis points
(funds at $79 and $106 can't share a dollar axis); the checklist under the chart picks which are drawn and is also the
colour key and the table of moves, so another security is one more row; a colour is handed out when a box is ticked
and kept until it is unticked; everything is ticked up to the cap (the palette's 8 colours); before any answer is
picked the chart shows the whole press conference, and its answer bands are clickable.

User decisions, later on 2026-12-15 (after trying the page): the whole press conference moves to a thin timeline strip above
the chart, without numbers; the chart always shows ONE answer, as change since its first word, and follows the audio
to the answer on air (so the play button at the top zooms in too); the table gains a "so far" column, the change from
the start of the press conference to the answer's first word, so the two starting points are both on screen by name.

User decision, 2026-12-16: the reader picks where the chart's zero is with a switch above it ("Zero at"), and the
default is the start of the press conference, so the lines don't restart at every answer; the other choice is the
shown answer's first word, where a line's height reads as the table's number. Built as a switch so both can be
tried on the real page.

The page is built once from app.model (the same answers, word spans and moves the current page shows). After that
everything happens in the browser (onechart.js): picking an answer, ticking a box and playback send nothing to the
server. sync.js runs unchanged for the word highlight and the transcript's following; it is given no charts
(FT.plots is empty), and onechart.js moves this page's one cursor to the highlighted word.

A prototype: app.py's page and its tests are untouched, and this page borrows its CSS, its moves cards (shown when a
row is clicked) and its explainer. If the layout is kept, the two merge in the step proper.
"""
import argparse
import bisect
import html
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import app
import config
import instruments

NS = app.NS
# The eight categorical colours, in the order whose neighbours stay apart for colour-blind readers (checked with the
# dataviz validator on a white surface, 2026-12-15). A ninth line would need a ninth hue, and none stays distinct, so
# the palette's length is the cap on lines drawn at once.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
CAP = len(PALETTE)
LEAD_S, TAIL_S = 15, 135  # an answer's view: from 15 s before its first word to 135 s after, as app.patch
VIEW_LEAD_S, VIEW_TAIL_S = 65, 50  # the whole press conference: as app.figure's x_air
PAD_BP, MIN_SPAN_BP = 0.5, 4.0  # around the lines in view, and the narrowest y axis
MIDPOINT = "IEX quote midpoint"  # app.figure's trace this page draws
CHART_LABEL = "IEX-only prices: IEX quote midpoint (lines)"  # no trade dots here: Gate 7's wording for such a chart
N_WHISKERS = 4  # shapes[3..6]: the clicked security's range at each horizon
SLOT_SHAPES = 3 + N_WHISKERS  # shapes[0] cursor, [1] the picked answer, [2] first word +/- u, then the whiskers
STRIP_W, STRIP_H = 1000, 100  # the timeline strip's own units: its SVG stretches to the panel's width
STRIP_TICK_MS = 300_000  # a clock label every 5 minutes under the strip
HOLD_MS = 5000  # a picked answer counts as on air this long before its first word (its audio starts a moment early)
# What the lines are measured from, the default first (user decision 2026-12-16): the label on each switch button
ZEROS = {"start": "the start of the press conference", "answer": "this answer's first word"}
ZERO = "start"
ONECHART_JS = Path(__file__).with_name("onechart.js").read_text(encoding="utf-8")


# ---------------------------------------------------------------- the model the browser gets (pure)

def wall(utc_ns, offset_ms):
    """New York wall-clock ms, rounded as app.xts rounds: the number behind a Plotly x string."""
    return int((int(utc_ns) + 500_000) // 1_000_000 + offset_ms)


def iso(wall_ms):
    """Wall-clock ms as the naive ISO string Plotly's date axis takes (app.xts writes the same)."""
    return str(np.datetime_as_string(np.int64(wall_ms).astype("datetime64[ms]"), unit="ms"))


def series(fig, lo_ms, hi_ms, ref_ms):
    """One security's midpoint steps over [lo_ms, hi_ms] from app's figure: the quote standing at lo_ms plus every
    change up to hi_ms, as ms since ref_ms and dollars."""
    mid = next(tr for tr in fig["data"] if tr["name"] == MIDPOINT)
    t = np.array(mid["x"], dtype="datetime64[ms]").astype(np.int64)
    first = max(int(np.searchsorted(t, lo_ms, side="right")) - 1, 0)
    last = int(np.searchsorted(t, hi_ms, side="right"))
    ts, ys = (t[first:last] - ref_ms).tolist(), [float(v) for v in mid["y"][first:last]]
    if ts and ts[-1] < hi_ms - ref_ms:  # the last quote stands to the end of the view: draw it that far
        ts, ys = ts + [int(hi_ms - ref_ms)], ys + ys[-1:]
    return {"t": ts, "mid": ys}


def standing(s, t_rel):
    """The midpoint standing t_rel ms after the series' reference time (its first point when t_rel is before them
    all; None for an empty series). As onechart.js's standing."""
    return s["mid"][max(bisect.bisect_right(s["t"], t_rel) - 1, 0)] if s["mid"] else None


def clock(wall_ms):
    """'2:45 PM' from New York wall-clock ms."""
    d = datetime.fromtimestamp(wall_ms / 1000, tz=timezone.utc)
    return f"{d.hour % 12 or 12}:{d.minute:02d} {'AM' if d.hour < 12 else 'PM'}"


def cell(r, into, u):
    """One number in the table: a move in basis points, how it looks, and its range in plain words (the tooltip).
    app.move_view decides the look, so the table and the moves card can't disagree."""
    h = int(r["h_s"])
    if r.get("reason"):
        return {"h": h, "text": "—", "grey": True, "flag": False, "faint": False, "tip": r["reason"], "lo": None,
                "hi": None}
    cls, pills, _ = app.move_view(r, into, u)
    grey, flag = "mv-grey" in cls, "mv-flag" in cls
    lo, hi, c, bp = r["move_lo_c"], r["move_hi_c"], r["move_c"], r["move_bp"]
    text = app.signed(bp)
    text = f"({text})" if grey else text  # a flagged cell gets its * from the CSS, so the digits stay in line
    rng = "the same" if lo == hi else f"{app.signed(lo)} to {app.signed(hi)}¢"
    tip = (f"{app.signed(c)}¢ ({app.signed(bp)} bp) {app.horizon_words(h)} after the first word. If the word aired up "
           f"to {u:.2f} s earlier or later: {rng}." + "".join(f" {t[0].upper()}{t[1:]}." for _, t in pills))
    per_cent = 100 / r["base_mid"]  # one cent in bp of the price at the first word
    return {"h": h, "text": text, "grey": grey, "flag": flag,
            "faint": app.direction(r) in ("could be zero", "no change"), "tip": tip,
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
           "zero": ZERO, "zeros": ZEROS, "began_et": app.et(m["on_air"][0]),  # to the second, as each answer's "et"
           "answers": [{"turn": a["turn"], "label": a["label"], "asker": a["asker"], "t0": wall(a["t0_ns"], off),
                        "end": wall(a["end_ns"], off), "t_start": a["t_start"], "et": app.et(a["t0_ns"])}
                       for a in answers],
           "symbols": list(m["symbols"]), "series": {}, "moves": {}, "base": {}, "so_far": {}, "cards": {}}
    for sym, s in m["symbols"].items():
        out["series"][sym] = series(s["figure"], view[0], view[1], view[0])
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
    (line k wears PALETTE[k]) and only restyles and relayouts after that. shapes[0..6] are slots (see SLOT_SHAPES)."""
    x0 = iso(cm["view"][0])
    line = {"type": "line", "xref": "x", "yref": "paper", "x0": x0, "x1": x0, "y0": 0, "y1": 1, "visible": False,
            "line": {"color": app.INK, "width": 1.5}}
    band = dict(line, type="rect", line={"width": 0}, layer="below")
    shapes = [line,  # 0: the word playing now
              dict(band, fillcolor="rgba(44,44,42,0.07)"),  # 1: the picked answer
              dict(band, fillcolor="rgba(44,44,42,0.22)")]  # 2: its first word +/- uncertainty_s
    shapes += [dict(line, yref="y", line={"color": app.INK, "width": 5}, opacity=0.4) for _ in range(N_WHISKERS)]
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
.ft-top{display:flex;align-items:center;gap:14px;flex-wrap:wrap;padding:8px 18px}
.ft1-title{font-size:15px;font-weight:500}.ft1-date{font-size:13px;color:#5F5E5A;margin-left:6px}
.ft-now{display:none}.ft1-now-box{flex:1;min-width:0}.ft1-now{font-size:13px;color:#444441}
.ft1-help,.ft1-follow,.ft1-close{font:inherit;font-size:13px;border:1px solid #D3D1C7;background:#fff;
border-radius:8px;padding:3px 10px;cursor:pointer;color:#2C2C2A;white-space:nowrap}
.ft1-help:hover,.ft1-follow:hover,.ft1-close:hover{background:#F5F4EF}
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
.ft1-link{font-size:13px;color:#185FA5;margin-left:10px}
.ft1-play{font:inherit;font-size:13px;font-weight:500;color:#0F6E56;display:inline-flex;align-items:center;gap:2px;
cursor:pointer;border:0;background:none;padding:2px 8px 2px 2px;border-radius:6px}
.ft1-play:hover{background:#E1F5EE}.ft1-play .material-icons{font-size:18px}
.answer .a-meta{margin-left:6px;font-size:12px}.a-body{font-size:15px;line-height:1.65}
.t-rep{font-size:14px}.t-mod{font-size:13px}.t-who{font-size:12px}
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
.ft1-dialog{border:1px solid #E5E3DC;border-radius:12px;padding:14px 18px;max-width:760px;width:calc(100% - 32px);
color:#2C2C2A}.ft1-dialog::backdrop{background:rgba(44,44,42,0.35)}
.ft1-dialog p{font-size:13.5px;line-height:1.55;margin:0 0 8px}.ft1-dialog .ft-explain{border:0;padding:0;margin:0}
.ft1-dhead{display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;font-weight:500}
@media """ + app.NARROW + """{.ft-grid{display:flex;flex-direction:column}.ft1-side{order:-1}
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
        spans, now_as = m["spans"][t.turn], app.now_attr(m["now_labels"][t.turn])
        who = html.escape(t.speaker)
        if t.turn in by_turn:
            i, a = by_turn[t.turn]
            meta = f"{app.et(a['t0_ns'], seconds=False)} ET · {app.duration((a['end_ns'] - a['t0_ns']) / NS)}"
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
    ticks = "".join(f'<span style="left:{x(t) / 10:.2f}%">{clock(t)}</span>'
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
    hz = "".join(f'<span class="n hz" title="Change from this answer\'s first word to {app.horizon(h).lstrip("+")} '
                 f'after it">{app.horizon(h)}</span>' for h in cm["horizons"])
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
           f'<a href="{app.IEX_TERMS}" target="_blank" rel="noopener">{app.IEX_LINE}</a></div>')
    notes = (f'<div class="ft1-note" data-cap hidden>The chart draws at most {CAP} at once: untick one first.</div>'
             '<div class="ft1-note" data-audio hidden>The audio didn\'t start. Try the play button on the player.</div>'
             '<div class="ft1-key" data-legend>* (amber): read with care. The number also covers what came next, or '
             'the quote was wide or stale; point at it for which, and for whether it could be zero. Grey: no change, '
             'or small enough that it could be zero given our timing. In brackets: too short to time. So far: the '
             'change from the start of the press conference to this answer\'s first word; the columns after it: the '
             'change from that first word. Click a name for the detail; bars on the chart then show the range each '
             'of its moves could take if our timing is off.</div>')
    return key + table_html(cm) + notes + '<div class="ft1-detail" hidden></div>' + app.footer(date)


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
            f'{app.explainer(m)}</dialog>')


def script_json(value):
    """JSON safe inside a <script>: the moves cards hold closing tags."""
    return json.dumps(value).replace("</", "<\\/")


# ---------------------------------------------------------------- the page

def root(date):
    from nicegui import ui

    m = app.model(date)
    cm = chart_model(m)
    ui.add_css(app.CSS + CSS)
    day = datetime.fromisoformat(date)
    with ui.element("div").classes("ft-page"):
        with ui.element("div").classes("ft-top"):
            ui.html(f'<span class="ft1-title">fedtape</span><span class="ft1-date">FOMC press conference, {day:%a %b} '
                    f'{day.day} {day.year}</span>', sanitize=False)
            audio = ui.audio(app.AUDIO_URL).style("height:36px;min-width:300px").mark("audio")
            # sync.js writes its own Now line into .ft-now (hidden here); onechart.js writes the short one beside it
            now = ui.html('<span class="ft-now">Now: —</span><span class="ft1-now"></span>',
                          sanitize=False).classes("ft1-now-box").mark("now")
            ui.html('<button type="button" class="ft1-help">How to read this</button>'
                    '<a class="ft1-link" href="/">Current page</a>', sanitize=False)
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
          "audio": audio.id, "now": now.id, "plots": {}, "band": app.BAND, "y_pad": app.Y_PAD,
          "y_min": app.Y_MIN_SPAN, "narrow": app.NARROW}  # what sync.js reads; no plots: the cursor is onechart.js's
    ui.add_head_html(f"<script>window.FT = {json.dumps(ft)};</script>")
    ui.add_head_html(f"<script>window.FT1 = {script_json(dict(cm, plot=plot.id))};</script>")
    ui.add_head_html(f"<script>{app.SYNC_JS}</script>")
    ui.add_head_html(f"<script>{ONECHART_JS}</script>")


def setup(date=config.DATE):
    """Register this page at /next; app.setup registers the audio route and the current page at /."""
    from nicegui import ui

    @ui.page("/next")
    def index():
        root(date)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", default=config.DATE, help="event date YYYY-MM-DD (default %(default)s)")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args(argv)
    from nicegui import ui

    app.model(args.date)  # build (and check) everything before serving
    app.setup(args.date)
    setup(args.date)
    ui.run(host="127.0.0.1", port=args.port, show=False, reload=False, title="fedtape replay")


if __name__ in {"__main__", "__mp_main__"}:
    main()
