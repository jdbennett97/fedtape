"""The replay page's one chart, its table and its timeline strip (Step 8; the page itself since Step 9).

uv run pytest tests/test_app.py
Pure tests check the model the browser gets (every table cell against the moves it comes from, the series against
the midpoint steps, the figure's slots); onechart.js's pure helpers run under node and are compared with Python's
own numbers and formatting, on every real move; User-fixture tests (headless NiceGUI, no browser) check the page's
hooks and that it only references local assets. The browser half of onechart.js (clicks, ticks, following, the strip)
runs under node on a fake page, tests/onechart_page.js, built from the HTML app.py really writes, with a stand-in for
sync.js and then together with the real one; tools/gate8_check.js is the same check on the live page.
"""
import bisect
import html
import json
import math
import random
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pytest

import app
import config
import instruments
from conftest import utc_clock
from test_app import copy_derived

DATE = config.DATE
NODE = shutil.which("node")
JS = Path(app.__file__).with_name("onechart.js")
SYNC = Path(app.__file__).with_name("sync.js")
needs_node = pytest.mark.skipif(NODE is None, reason="node not installed")

# Runs {name: [args, ...]} through the exported helpers; an argument {"$": key} stands for refs[key] (big arrays go once)
DRIVER = r"""
const h = require(process.argv[1]);
let buf = '';
process.stdin.on('data', (d) => { buf += d; });
process.stdin.on('end', () => {
  const q = JSON.parse(buf), refs = q.refs || {}, out = {};
  const arg = (a) => (a && typeof a === 'object' && !Array.isArray(a) && '$' in a ? refs[a.$] : a);
  for (const [name, calls] of Object.entries(q.calls)) out[name] = calls.map((args) => h[name](...args.map(arg)));
  process.stdout.write(JSON.stringify(out));
});
"""


def run(calls, refs=None):
    r = subprocess.run([NODE, "-e", DRIVER, str(JS)], input=json.dumps({"calls": calls, "refs": refs or {}}),
                       capture_output=True, text=True, encoding="utf-8", check=True, timeout=60)
    return json.loads(r.stdout)


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def real_model():
    try:
        return app.model(DATE)
    except FileNotFoundError as e:
        pytest.skip(f"derived files not built yet: {e}")


@pytest.fixture
def cm(real_model):
    return app.chart_model(real_model)


def row(**kw):
    base = dict(h_s=10, move_c=1.0, move_bp=1.2, move_lo_c=0.5, move_hi_c=1.5, base_mid=81.0, end_mid=81.01,
                crosses_next_turn=False, wide=False, stale=False, below_anchor_resolution=False, reason="")
    return base | kw


def real_moves(real_model, cm):
    """(symbol, answer index, the move's row, its 'runs into' text, its table cell) for every move on the page."""
    for sym, s in real_model["symbols"].items():
        for i, a in enumerate(real_model["answers"]):
            for (r, into), c in zip(s["moves"][a["turn"]], cm["moves"][sym][i], strict=True):
                yield sym, i, r, into, c


# ---------------------------------------------------------------- the model (pure)

def test_a_plain_cell():
    c = app.cell(row(), "", 1.451)
    assert c == {"h": 10, "text": "+1.2", "grey": False, "flag": False, "faint": False,
                 "tip": "+1.0¢ (+1.2 bp) 10 s after the first word. If the word aired up to 1.45 s earlier or later: "
                        "+0.5 to +1.5¢.",
                 "lo": round(0.5 * 100 / 81.0, 3), "hi": round(1.5 * 100 / 81.0, 3)}
    assert (c["lo"], c["hi"]) == (0.617, 1.852)  # cents as bp of the first-word price: where the whiskers are drawn


@pytest.mark.parametrize("kw, into, want, tip_end", [
    (dict(crosses_next_turn=True), "runs into Question 5", dict(text="+1.2", flag=True, grey=False, faint=False),
     "+0.5 to +1.5¢. Runs into Question 5."),
    (dict(wide=True, h_s=60), "", dict(text="+1.2", flag=True, grey=False), "+0.5 to +1.5¢. Wide quote."),
    (dict(stale=True, quiet=True), "", dict(flag=False, grey=False), "Quote unchanged over 5 s."),  # a note, no flag
    (dict(below_anchor_resolution=True, h_s=2), "", dict(text="(+1.2)", grey=True, flag=False), "Too short to time."),
    (dict(move_lo_c=-0.5), "", dict(text="+1.2", faint=True, flag=False), "−0.5 to +1.5¢. Could be zero."),
    (dict(move_c=0.0, move_bp=0.0, move_lo_c=0.0, move_hi_c=0.0), "", dict(text="0.0", faint=True), ": the same."),
    (dict(move_c=-2.0, move_bp=-2.5, move_lo_c=-2.0, move_hi_c=-2.0), "", dict(text="−2.5", faint=False),
     "later: the same."),
])
def test_cell_looks(kw, into, want, tip_end):
    c = app.cell(row(**kw), into, 1.451)
    assert {k: c[k] for k in want} == want
    assert c["tip"].endswith(tip_end), c["tip"]


def test_a_move_without_a_price_is_a_dash():
    c = app.cell(row(reason="no IEX quote"), "", 1.451)
    assert c == {"h": 10, "text": "—", "grey": True, "flag": False, "faint": False, "tip": "no IEX quote", "lo": None,
                 "hi": None}


def test_one_minute_reads_as_a_minute():
    assert "1 min after the first word" in app.cell(row(h_s=60), "", 1.451)["tip"]
    assert "0.30 s earlier" in app.cell(row(), "", 0.3)["tip"]  # the page's own uncertainty, 2 decimals


def test_table_cells_are_the_moves_cards_numbers(real_model, cm):
    """Every cell shows the move's own move_bp as the moves card prints it, with the look app.move_view gives it."""
    n = 0
    for sym, i, r, into, c in real_moves(real_model, cm):
        cls, pills, _ = app.move_view(r, into, real_model["u"])
        assert c["h"] == int(r["h_s"]) and not r["reason"]  # Sep 16 has a price for every move
        assert c["text"] == app.signed(r["move_bp"]), (sym, i, c)
        assert (c["flag"], c["grey"]) == ("mv-flag" in cls, "mv-grey" in cls)
        assert c["faint"] == (r["move_lo_c"] <= 0 <= r["move_hi_c"])
        assert f'{app.signed(r["move_bp"])} bp' in cm["cards"][sym][i]  # the card a click on the name shows
        assert c["lo"] == pytest.approx(r["move_lo_c"] / r["base_mid"] * 100, abs=6e-4)
        assert c["hi"] == pytest.approx(r["move_hi_c"] / r["base_mid"] * 100, abs=6e-4)
        for _, text in pills:  # each flag's reason, the one the moves card gives for this very horizon
            assert f"{text[0].upper()}{text[1:]}." in c["tip"] and html.escape(text) in cm["cards"][sym][i]
        assert cm["base"][sym][i] == r["base_mid"]
        n += 1
    assert n == 18 * 4 * len(real_model["symbols"]) == 432
    looks = [(c["flag"], c["faint"]) for *_, c in real_moves(real_model, cm)]
    assert sum(f for f, _ in looks) > 100 and sum(z for _, z in looks) > 100  # both looks are really exercised
    turn = real_model["answers"][5]["turn"]
    assert cm["cards"]["TLT"][5] is real_model["symbols"]["TLT"]["cards"][turn]


def test_answers_view_and_constants(real_model, cm):
    m, off = real_model, real_model["offset_ms"]
    assert [a["turn"] for a in cm["answers"]] == [a["turn"] for a in m["answers"]]
    for a, c in zip(m["answers"], cm["answers"]):
        assert c["t0"] == app.wall(a["t0_ns"], off) and c["end"] == app.wall(a["end_ns"], off)
        assert (c["label"], c["asker"], c["t_start"], c["et"]) == (a["label"], a["asker"], a["t_start"],
                                                                  app.et(a["t0_ns"]))
        # every answer's own view (15 s before its first word to 135 s after) lies inside the series' view
        assert cm["view"][0] <= c["t0"] - app.LEAD_S * 1000 and c["t0"] + app.TAIL_S * 1000 <= cm["view"][1]
    assert cm["answers"][5]["et"] == "2:42:23 PM" and cm["answers"][5]["label"] == "Answer 5"
    assert cm["on_air"] == [app.wall(t, off) for t in m["on_air"]]
    assert cm["view"][0] == cm["on_air"][0] - 65_000 == cm["t_ref"]
    assert cm["horizons"] == [10, 30, 60, 120] and cm["symbols"] == list(instruments.INSTRUMENTS)
    assert (cm["u_ms"], cm["u_text"]) == (1451, "±1.45 s")
    assert (cm["cap"], cm["palette"], cm["whiskers"]) == (8, app.PALETTE, 4)
    assert (cm["lead_s"], cm["tail_s"], cm["pad"], cm["min_span"], cm["hold_ms"]) == (15, 135, 0.5, 4.0, 5000)
    json.dumps(cm)  # plain values only


def test_so_far_is_the_change_since_the_press_conference_began(real_model, cm):
    """User decision 2026-12-15 (second round). Checked against the midpoint's own steps and the moves' own base prices."""
    for sym, s in real_model["symbols"].items():
        mid = s["midpoint"]
        began = mid["mid"][bisect.bisect_right(mid["t"].tolist(), cm["on_air"][0]) - 1]
        assert len(cm["so_far"][sym]) == 18
        for i, a in enumerate(real_model["answers"]):
            base = s["moves"][a["turn"]][0][0]["base_mid"]
            assert cm["so_far"][sym][i] == pytest.approx((base / began - 1) * 1e4, abs=1e-6), (sym, i)
        assert cm["so_far"][sym][0] == 0  # the opening statement's first word IS the start
    assert [app.signed(cm["so_far"]["TLT"][i]) for i in (1, 5, 6)] == ["\u221219.7", "\u22121.2", "+7.4"]
    assert [app.signed(cm["so_far"][sym][1]) for sym in ("IEF", "SHY")] == ["\u221222.0", "\u22128.6"]


def test_standing_and_clock():
    s = {"t": [0, 10, 10, 20], "mid": [1.0, 2.0, 3.0, 4.0]}
    assert [app.standing(s, v) for v in (-5, 0, 9, 10, 15, 20, 99)] == [1.0, 1.0, 1.0, 3.0, 3.0, 4.0, 4.0]
    assert app.standing({"t": [], "mid": []}, 5) is None
    assert [app.wall_clock(ms) for ms in (0, 43_200_000, 46_799_999, 86_400_000 + 52_200_000)] == [
        "12:00 AM", "12:00 PM", "12:59 PM", "2:30 PM"]


def test_palette_is_eight_distinct_colours():
    assert len(set(app.PALETTE)) == app.CAP == 8
    assert all(re.fullmatch(r"#[0-9a-f]{6}", c) for c in app.PALETTE)


def steps(ms, mids):
    return {"t": app.np.array(ms, dtype=app.np.int64), "mid": mids}


def test_series_keeps_the_standing_quote_and_reaches_the_end():
    s = steps([1000, 2000, 3000, 4000], [81.0, 81.005, 81.01, 81.0])
    # the quote standing at 2500 (set at 2000) comes first; the last one in view is drawn on to the view's end
    assert app.series(s, 2500, 3500, 2500) == {"t": [-500, 500, 1000], "mid": [81.005, 81.01, 81.01]}
    assert app.series(s, 2000, 3000, 2000) == {"t": [0, 1000], "mid": [81.005, 81.01]}  # ends on a quote
    assert app.series(s, 500, 1500, 0) == {"t": [1000, 1500], "mid": [81.0, 81.0]}  # none standing yet
    assert app.series(steps([], []), 0, 1000, 0) == {"t": [], "mid": []}
    # several quotes in one ms: the last of them stands at the view's start
    assert app.series(steps([1000, 1000, 1500], [1.0, 2.0, 3.0]), 1000, 1500, 0) == {"t": [1000, 1500], "mid": [2.0, 3.0]}


def test_series_are_the_midpoint_steps_in_view(real_model, cm):
    span = cm["view"][1] - cm["view"][0]
    for sym, s in cm["series"].items():
        mid = real_model["symbols"][sym]["midpoint"]
        t, x = mid["t"].tolist(), [v + cm["t_ref"] for v in s["t"][:-1]]
        first = bisect.bisect_right(t, x[0]) - 1  # several quotes can share a ms: the last of them stands
        assert t[first:first + len(x)] == x and mid["mid"][first:first + len(x)] == s["mid"][:-1]
        assert s["t"][0] <= 0 < s["t"][1] and s["t"][-1] == span and s["mid"][-1] == s["mid"][-2]
        assert s["t"] == sorted(s["t"]) and t[first + len(x)] > cm["view"][1]  # nothing left out


@pytest.mark.parametrize("about, want", [
    ("iShares 20+ Year Treasury Bond ETF: a fund of long-term US government bonds", "long-term US government bonds"),
    ("Some index: tracks things", "tracks things"), ("No colon here", ""), ("", ""),
])
def test_short_name(about, want):
    assert app.short_name(about) == want


def test_figure_contract(real_model, cm):
    fig = app.figure(cm, real_model["answers"])
    assert [t["line"]["color"] for t in fig["data"]] == app.PALETTE
    for t in fig["data"]:  # empty lines: onechart.js fills them
        assert (t["type"], t["mode"], t["x"], t["y"], t["visible"], t["hoverinfo"]) == (
            "scattergl", "lines", [], [], False, "none")
        assert t["line"]["shape"] == "hv" and t["line"]["width"] == 2
    shapes = fig["layout"]["shapes"]
    assert 3 + app.N_WHISKERS == 7 and len(shapes) == 7 + len(cm["answers"])
    assert all(s["visible"] is False for s in shapes[:7])
    assert (shapes[0]["y0"], shapes[0]["y1"], shapes[0]["line"]) == (0, 1, {"color": app.INK, "width": 1.5})  # full height, seen
    assert [s["type"] for s in shapes[:7]] == ["line", "rect", "rect", "line", "line", "line", "line"]
    assert all(s["yref"] == "paper" for s in shapes[:3]) and all(s["yref"] == "y" for s in shapes[3:7])
    for s, c in zip(shapes[7:], cm["answers"], strict=True):
        assert (s["x0"], s["x1"], s["visible"], s["type"]) == (app.iso(c["t0"]), app.iso(c["end"]), True, "rect")
    lay = fig["layout"]
    assert lay["xaxis"]["range"] == [app.iso(v) for v in cm["view"]] and lay["xaxis"]["type"] == "date"
    assert lay["yaxis"]["fixedrange"] is True and lay["showlegend"] is False and lay["hovermode"] == "x"
    assert fig["config"]["doubleClick"] is False and fig["config"]["displayModeBar"] is False
    assert [n["text"] for n in lay["annotations"]] == [a["chip"] for a in real_model["answers"]]
    assert [n["x"] for n in lay["annotations"]] == [app.iso(c["t0"]) for c in cm["answers"]]


def test_answer_tags_that_would_overprint_are_left_out(real_model, cm):
    close = [dict(c) for c in cm["answers"][:3]]
    close[1]["t0"] = close[0]["t0"] + 1000  # one second after the first: no room for its tag
    fig = app.figure(dict(cm, answers=close), real_model["answers"][:3])
    assert [n["text"] for n in fig["layout"]["annotations"]] == ["Opening", "2"]
    assert len(fig["layout"]["shapes"]) == 7 + 3  # its band is still there to click
    strip = app.strip_html(dict(cm, answers=close), real_model["answers"][:3])
    assert re.findall(r'class="ft1-stag" style="[^"]+">([^<]+)<', strip) == ["Opening", "2"]
    assert strip.count('<rect class="b"') == 3


def test_strip_is_the_whole_press_conference(real_model, cm):
    """User decision 2026-12-15 (second round): a band per answer where it aired, a clock label every 5 minutes, and no numbers."""
    page = app.strip_html(cm, real_model["answers"])
    v0, v1 = cm["view"]
    at = lambda wall_ms: (wall_ms - v0) / (v1 - v0) * 1000  # noqa: E731
    bands = re.findall(r'<rect class="b" data-i="(\d+)" x="([\d.]+)" y="0" width="([\d.]+)" height="100">'
                       r'<title>([^<]+)</title></rect>', page)
    assert [int(b[0]) for b in bands] == list(range(18))
    for (_, x, w, title), a, c in zip(bands, real_model["answers"], cm["answers"]):
        assert float(x) == pytest.approx(at(c["t0"]), abs=0.0051)
        assert float(x) + float(w) == pytest.approx(at(c["end"]), abs=0.011)
        assert title == f'{a["label"]} · {c["et"]} ET'
    assert bands[5][3] == "Answer 5 · 2:42:23 PM ET" and bands[0][1:3] == ("33.36", "218.53")
    tags = re.findall(r'<span class="ft1-stag" style="left:([\d.]+)%">([^<]+)</span>', page)
    assert [text for _, text in tags] == [n["text"] for n in
                                           app.figure(cm, real_model["answers"])["layout"]["annotations"]]
    assert tags[0] == ("3.34", "Opening")
    ticks = re.findall(r'<span style="left:([\d.]+)%">([^<]+)</span>', page)
    assert [text for _, text in ticks] == ["2:30 PM", "2:35 PM", "2:40 PM", "2:45 PM", "2:50 PM", "2:55 PM", "3:00 PM"]
    day = v0 - v0 % 86_400_000
    for (left, _), minute in zip(ticks, range(30, 61, 5)):
        assert float(left) == pytest.approx(at(day + (14 * 60 + minute) * 60_000) / 10, abs=0.0051)
    assert 'viewBox="0 0 1000 100" preserveAspectRatio="none"' in page
    assert page.count('</rect><g class="ft1-slines"></g><rect class="ft1-swin" x="0" y="1" width="0" height="98"/>'
                      '<line class="ft1-scur" x1="0" x2="0" y1="0" y2="100" visibility="hidden"/></svg>') == 1
    assert not re.search(r"\d bp|[+\u2212]\d", page)  # no numbers to disagree with the chart's
    head = app.side_head_html()
    assert '<button type="button" class="ft1-follow" hidden>Back to the current word</button>' in head


def test_transcript_keeps_what_sync_js_reads(real_model):
    page = app.transcript_html(real_model)
    assert len(re.findall(r'<span class="w" data-t="', page)) == 4327
    assert page.count("data-now=") == len(real_model["turns"])  # every turn names itself for the Now line
    cards = re.findall(r'<div class="answer" data-i="(\d+)"><button type="button" class="ft1-play" data-i="(\d+)"', page)
    assert cards == [(str(i), str(i)) for i in range(18)]
    first = page.index('<div class="answer" data-i="5">')
    head = page[first:page.index('<div class="a-body"', first)]
    assert "Answer 5</button>" in head and "2:42 PM ET · 1 min 30 s · to CHRIS RUGABER" in head
    assert page.endswith('<div class="ft-follow-box"><button type="button" class="ft-follow" hidden>↓ Back to the '
                         'current word</button></div>')
    assert app.now_attr("Answer 5") in page and "· question</div>" in page


def test_table_has_a_row_per_security(cm):
    page = app.table_html(cm)
    assert re.findall(r'<div class="ft1-row" data-sym="(\w+)"', page) == cm["symbols"]
    assert page.startswith('<div class="ft1-table" style="--n:4">')
    assert page.count('<input type="checkbox"') == len(cm["symbols"]) and page.count("ft1-sw") == len(cm["symbols"])
    for h in cm["horizons"]:  # a cell per horizon in every row: onechart.js finds them by data-h
        assert page.count(f'<span class="n hz" data-h="{h}"></span>') == len(cm["symbols"])
    assert page.count('</button><span class="n sf"></span><span class="n hz" data-h="10">') == len(cm["symbols"])
    assert page.count('<span class="n pt">–</span></div>') == len(cm["symbols"])
    assert ('title="Change from the start of the press conference (2:30:35 PM ET) to this answer\'s first word">so far'
            '</span><span class="n hz" title="Change from this answer\'s first word to 10 s after it">+10 s</span>') in page
    assert re.findall(r'<span class="n hz" title="Change from this answer\'s first word to ([^"]+) after it">([^<]+)<',
                      page) == [("10 s", "+10 s"), ("30 s", "+30 s"), ("1 min", "+1 min"), ("2 min", "+2 min")]
    assert ('<span class="n pt" data-pt title="Each line\'s height at the time under the mouse: its change since the '
            'start of the press conference">pointer</span>') in page
    assert "<b>TLT</b><span>long-term US government bonds</span>" in page
    assert 'aria-label="Show HYG on the chart"' in page and page.count("data-pt") == 1
    bare = app.table_html(dict(cm, symbols=["ZZ<Z"]))  # no ABOUT entry: the bare ticker, escaped
    assert '<b>ZZ&lt;Z</b><span></span>' in bare and 'data-sym="ZZ&lt;Z" title=""' in bare


def test_script_json_cannot_close_its_script():
    out = app.script_json({"card": "<div></div></script><b>"})
    assert "</" not in out and json.loads(out) == {"card": "<div></div></script><b>"}


def test_onechart_js_sends_nothing_and_names_no_security():
    """Picking an answer, ticking a box and playback all stay in the browser; the script loops over FT1.symbols."""
    js = app.ONECHART_JS
    for script in (js, app.SYNC_JS):  # review 2026-12-16: sync.js runs on this page too
        assert not re.search(r"\bemit|socket|fetch\(|XMLHttpRequest|WebSocket|sendBeacon|EventSource|http", script)
    py = Path(app.__file__).read_text(encoding="utf-8")
    for sym in {*instruments.INSTRUMENTS, *instruments.ABOUT, "SPY"}:  # nor does the Python that writes the page
        assert not re.search(rf"\b{re.escape(sym)}\b", py), sym
    assert set(re.findall(r"\bP\.(\w+)\(", js)) == {"update", "restyle", "relayout"}
    assert "</script" not in js
    for sym in {*instruments.INSTRUMENTS, *instruments.ABOUT, "SPY"}:
        assert sym not in js, sym


def test_ten_securities_are_ten_rows_and_eight_lines(tmp_path, monkeypatch, real_model):
    """More securities than colours: every one gets a row and its numbers; the chart starts with the first eight."""
    src, dst = copy_derived(tmp_path, monkeypatch, files=())
    syms = [f"Z{k}" for k in range(10)]
    stats = json.loads((dst / "bars_stats.json").read_text())
    for s in syms:  # as if bars.py had built each from copies of TLT's files
        for kind in ("bars_{}.parquet", "moves_{}.parquet", "trades_{}_iex.parquet", "quotes_{}_iex.parquet"):
            shutil.copy(src / kind.format("TLT"), dst / kind.format(s))
        stats["inputs"] |= {f"{kind}_{s}": stats["inputs"][f"{kind}_TLT"] for kind in ("trades", "quotes")}
    (dst / "bars_stats.json").write_text(json.dumps(stats))
    cm10 = app.chart_model(app.build_model(DATE, {s: "iex_hist" for s in syms}))
    assert cm10["symbols"] == syms and set(cm10["series"]) == set(cm10["moves"]) == set(syms)
    assert cm10["series"]["Z9"] == app.chart_model(real_model)["series"]["TLT"]
    assert re.findall(r'data-sym="(\w+)"', app.table_html(cm10)) == syms
    assert len(app.figure(cm10, real_model["answers"])["data"]) == 8
    if NODE:
        assert run({"firstSlots": [[syms, cm10["cap"]]]})["firstSlots"] == [syms[:8]]


# ---------------------------------------------------------------- onechart.js's helpers (node)

@needs_node
def test_the_line_at_each_horizon_is_the_tables_number(real_model, cm):
    """What the page promises: a line's height h seconds after the first word is the table's number for h. For all 432
    moves, the line (the midpoint standing at t0 + h, as its change from the midpoint standing at t0, in bp) equals
    the move's own move_bp, and prints as the table cell does."""
    moves = list(real_moves(real_model, cm))
    refs = {}
    for sym, s in cm["series"].items():
        refs[f"t_{sym}"], refs[f"m_{sym}"] = [v + cm["t_ref"] for v in s["t"]], s["mid"]
    at = lambda sym, x: [{"$": f"t_{sym}"}, {"$": f"m_{sym}"}, x]  # noqa: E731
    out = run({"standing": [at(sym, cm["answers"][i]["t0"]) for sym, i, *_ in moves]
               + [at(sym, cm["answers"][i]["t0"] + c["h"] * 1000) for sym, i, _, _, c in moves]}, refs)["standing"]
    base, end = out[:len(moves)], out[len(moves):]
    assert base == [r["base_mid"] for _, _, r, _, _ in moves]  # the line's zero is the move's own base price
    drawn = run({"toBp": [[e, b] for e, b in zip(end, base)], "bp": [[e, b] for e, b in zip(end, base)]})
    for (sym, i, r, _, c), y, exact in zip(moves, drawn["toBp"], drawn["bp"]):
        assert y == pytest.approx(r["move_bp"], abs=0.0051), (sym, i, c["h"])  # drawn to 2 decimals
        assert exact == pytest.approx(r["move_bp"], abs=1e-6)
    assert run({"fmtBp": [[v] for v in drawn["bp"]]})["fmtBp"] == [c["text"] for *_, c in moves]  # the pointer's text


@needs_node
def test_fmt_bp_prints_as_python_does():
    rng = random.Random(8)
    vals = [rng.uniform(-60, 60) for _ in range(3000)] + [0.0, -0.0, 0.04, -0.04, 0.06, -0.06, 9.96, -9.96, 12.0]
    assert run({"fmtBp": [[v] for v in vals]})["fmtBp"] == [app.signed(v) for v in vals]


@needs_node
def test_rebase_and_bp():
    out = run({"rebase": [[[81.0, 81.01, 80.99, 81.0], 81.0]], "toBp": [[81.375 + 0.04, 81.375]],
               "bp": [[105.0, 100.0]]})
    assert out["rebase"] == [[0, 1.23, -1.23, 0]] and out["toBp"] == [4.92]
    assert out["bp"][0] == pytest.approx(500.0)


@needs_node
def test_upper_and_standing_agree_with_bisect():
    rng = random.Random(3)
    ts = sorted(rng.randrange(0, 500) for _ in range(200))  # with repeats: several quotes in one ms
    ys = [rng.random() for _ in ts]
    xs = [-5, 0, 499, 500, 600] + [rng.randrange(-10, 520) for _ in range(300)]
    out = run({"upper": [[{"$": "t"}, x] for x in xs], "standing": [[{"$": "t"}, {"$": "y"}, x] for x in xs]},
              {"t": ts, "y": ys})
    assert out["upper"] == [bisect.bisect_right(ts, x) for x in xs]
    assert out["standing"] == [ys[max(bisect.bisect_right(ts, x) - 1, 0)] for x in xs]  # the LAST quote of a ms
    assert run({"standing": [[[], [], 5]], "upper": [[[], 5]]}) == {"standing": [None], "upper": [0]}


@needs_node
def test_y_fit():
    a = {"t": [0, 10, 20, 30, 40], "y": [5.0, 1.0, 2.0, 9.0, -7.0]}
    b = {"t": [0, 25], "y": [-1.0, 3.0]}
    fit = lambda *args: run({"yFit": [list(args)]})["yFit"][0]  # noqa: E731
    assert fit([a, b], 12, 25, [], 0.5, 4.0) == [-1.5, 3.5]  # a's 1 (standing at 12) and 2; b's -1 and 3; and zero
    assert fit([a, b], 12, 30, [], 0.5, 4.0) == [-1.5, 9.5]  # the change AT the right edge is in view
    assert fit([a], 12, 25, [], 0.5, 4.0) == [-1, 3]  # 0 to 2, padded to -0.5..2.5, widened to the 4 bp floor
    assert fit([a], 12, 25, [6.0, -3.0], 0.5, 4.0) == [-3.5, 6.5]  # the whiskers count
    assert fit([], 0, 10, [], 0.5, 4.0) == [-2, 2] and fit([a], 100, 200, [], 0.5, 4.0) == [-7.5, 0.5]
    assert fit([a], -50, -10, [], 0.5, 4.0) == [-2, 2]  # before the first quote: nothing is drawn there yet
    # free: zero is not kept in view (the lines measured from the start of the press conference drift far from it)
    low = {"t": [0, 10], "y": [-30.0, -20.0]}
    assert fit([low], 0, 20, [], 0.5, 4.0) == [-30.5, 0.5] and fit([low], 0, 20, [], 0.5, 4.0, True) == [-30.5, -19.5]
    assert fit([low], 0, 20, [-35.0], 0.5, 4.0, True) == [-35.5, -19.5] and fit([low], 0, 20, [5.0], 0.5, 4.0, True) == [-30.5, 5.5]
    assert fit([a], 12, 25, [], 0.5, 4.0, True) == [-0.5, 3.5]  # 1 to 2, padded, widened around its own middle
    assert fit([], 0, 10, [], 0.5, 4.0, True) == [-2, 2]


@needs_node
def test_a_colour_is_kept_until_its_box_is_unticked():
    """User decision 2026-12-15: ticking takes the lowest free colour; unticking frees only that one."""
    t = lambda slots, sym, on: run({"tickSlots": [[slots, sym, on]]})["tickSlots"][0]  # noqa: E731
    start = run({"firstSlots": [[["A", "B", "C"], 4], [[], 2], [["A", "B", "C"], 2]]})["firstSlots"]
    assert start == [["A", "B", "C", None], [None, None], ["A", "B"]]
    assert t(["A", "B", "C", None], "B", False) == ["A", None, "C", None]  # A and C keep their colours
    assert t(["A", None, "C", None], "D", True) == ["A", "D", "C", None]  # the lowest free one, not the last
    assert t(["A", "D", "C", None], "B", True) == ["A", "D", "C", "B"]  # B comes back in a new colour
    assert t(["A", "D", "C", "B"], "E", True) is None  # every colour taken: refused
    assert t(["A", "D", "C", "B"], "D", True) == ["A", "D", "C", "B"]  # already drawn: nothing moves
    assert t(["A", None, "C", None], "Z", False) == ["A", None, "C", None]  # not drawn: nothing moves


@needs_node
def test_answer_at(cm):
    ans = cm["answers"]
    xs = [a["t0"] for a in ans] + [a["end"] for a in ans] + [a["t0"] - 1 for a in ans] + [ans[-1]["end"] + 1]
    out = run({"answerAt": [[{"$": "a"}, x] for x in xs]}, {"a": ans})["answerAt"]
    assert out[:18] == list(range(18)) and out[18:36] == list(range(18))
    assert out[36:] == [-1] * 19  # the ms before an answer's first word is a question, a pause or before the start


@needs_node
def test_clock_and_axis_strings_match_pythons(real_model, cm):
    off = real_model["offset_ms"]
    walls = [c["t0"] for c in cm["answers"]] + cm["view"] + [0, 86_399_999, 43_200_000, 43_199_999]
    out = run({"iso": [[w] for w in walls], "etClock": [[c["t0"]] for c in cm["answers"]]
               + [[0], [43_200_000], [46_800_000 - 1]]})
    assert out["iso"] == [app.iso(w) for w in walls]
    assert out["etClock"][:18] == [app.et(a["t0_ns"]) for a in real_model["answers"]]
    assert out["etClock"][18:] == ["12:00:00 AM", "12:00:00 PM", "12:59:59 PM"]
    assert app.iso(app.wall(real_model["answers"][5]["t0_ns"], off)) == "2026-09-16T14:42:23.153"
    back = run({"parseWall": [[s] for s in out["iso"]] + [["2026-09-16 14:42:23.1534"], ["2026-09-16 14:42"],
                                                          ["2026-09-16"], ["nonsense"]]})["parseWall"]
    assert back[:len(walls)] == walls
    assert back[len(walls):] == [cm["answers"][5]["t0"], 1789569720000, 1789516800000, None]  # NaN arrives as null


@needs_node
def test_parse_wall_reads_what_plotly_writes():
    cases = {
        "2026-09-16T14:40:05.113": "2026-09-16T14:40:05.113",
        "2026-09-16 14:40:05.1134": "2026-09-16T14:40:05.113",  # Plotly's own range strings: a space, 4 digits
        "2026-09-16 14:40:05.1136": "2026-09-16T14:40:05.114",  # rounded, not cut
        "2026-09-16 14:40:05.9996": "2026-09-16T14:40:06.000",
        "2026-09-16 14:40:05.1": "2026-09-16T14:40:05.100",
        "2026-09-16 14:40:05": "2026-09-16T14:40:05.000",
        "2026-09-16 14:40": "2026-09-16T14:40:00.000",
        "2026-09-16": "2026-09-16T00:00:00.000",
    }
    ms = run({"parseWall": [[k] for k in cases]})["parseWall"]
    assert run({"iso": [[m] for m in ms]})["iso"] == list(cases.values())
    assert run({"parseWall": [["not a date"], [None]]})["parseWall"] == [None, None]  # NaN serialises as null


@needs_node
def test_answer_view_ticks():
    out = run({"relTicks": [[1000, [10, 30, 60, 120], 1000 + 310_000], [0, [], 120_000]],  # a tick AT the end counts
               "relLabel": [[0], [10], [60], [90], [120], [-15], [3600]]})
    assert out["relTicks"][0] == {
        "vals": [-119000, -59000, -29000, -9000, 1000, 11000, 31000, 61000, 121000, 181000, 241000, 301000],
        "text": ["−2 min", "−1 min", "−30 s", "−10 s", "0 s", "+10 s", "+30 s", "+1 min", "+2 min",
                 "+3 min", "+4 min", "+5 min"], "zero": 4}  # review 2026-12-16: the end of the question has ticks too
    assert out["relTicks"][1] == {"vals": [0, 60000, 120000], "text": ["0 s", "+1 min", "+2 min"], "zero": 0}
    assert out["relLabel"] == ["0 s", "+10 s", "+1 min", "+90 s", "+2 min", "−15 s", "+60 min"]


@needs_node
def test_the_chart_follows_the_answer_on_air(cm):
    """User decision 2026-12-15 (second round): the last answer whose first word has aired, so a question stays on the answer before
    it; an answer picked by hand also counts for the 5 s before its first word."""
    ans = cm["answers"]
    calls = ([[{"$": "a"}, a["t0"], None, 5000] for a in ans] + [[{"$": "a"}, a["t0"] - 1, None, 5000] for a in ans]
             + [[{"$": "a"}, a["end"] + 1, None, 5000] for a in ans]
             + [[{"$": "a"}, ans[0]["t0"] - 60_000, None, 5000], [{"$": "a"}, ans[-1]["end"] + 10**6, None, 5000]])
    out = run({"answerOnAir": calls}, {"a": ans})["answerOnAir"]
    assert out[:18] == list(range(18))  # from its first word's own ms
    assert out[18:36] == [0] + list(range(17))  # the ms before: still the answer before (the first, before any)
    assert out[36:54] == list(range(18))  # after it ends, through the next question
    assert out[54:] == [0, 17]
    t5 = ans[5]["t0"]
    held = run({"answerOnAir": [[{"$": "a"}, t5 - 4000, 5, 5000], [{"$": "a"}, t5 - 5000, 5, 5000],
                                [{"$": "a"}, t5 - 5001, 5, 5000], [{"$": "a"}, t5 - 4000, 7, 5000],
                                [{"$": "a"}, ans[9]["t0"] + 5, 5, 5000]]}, {"a": ans})["answerOnAir"]
    assert held == [5, 5, 4, 4, 9]  # held from 5 s before; another answer's hold changes nothing; later ones still win


@needs_node
def test_follow_range():
    f = lambda *args: run({"followRange": [list(args)]})["followRange"][0]  # noqa: E731
    assert f(0, 150, 0, 150, True, 100) is None  # the word is in view: stay
    assert f(0, 150, 0, 150, True, 150) is None and f(0, 150, 0, 150, True, 0) is None  # the edges are in view
    assert f(0, 150, 0, 150, True, 151) == [136, 286]  # past the right edge: the page turns, the word 10% in
    assert f(0, 150, 136, 286, True, 100) == [0, 150]  # sought back: the answer's own view
    assert f(0, 150, 300, 450, True, 200) == [185, 335]  # sought elsewhere in a long answer
    assert f(1000, 1150, 0, 150, False, 1100) == [1000, 1150]  # another answer: its own view
    assert f(1000, 1150, 1000, 1150, False, 1100) == [1000, 1150]  # never "stay" for another answer
    assert f(1000, 1150, 0, 150, False, 1500) == [1485, 1635]


@needs_node
def test_strip_x_is_where_python_put_the_bands(real_model, cm):
    v0, v1 = cm["view"]
    xs = [float(x) for x in re.findall(r'data-i="\d+" x="([\d.]+)"', app.strip_html(cm, real_model["answers"]))]
    out = run({"stripX": [[c["t0"], v0, v1, 1000] for c in cm["answers"]] + [[v0, v0, v1, 1000], [v1, v0, v1, 1000]]})
    assert out["stripX"] == xs + [0, 1000]


@needs_node
def test_strip_path():
    p = lambda *args: run({"stripPath": [list(args)]})["stripPath"][0]  # noqa: E731
    # a step line: across at the old height, then up or down; the top value at 6% and the bottom at 94% of the height
    assert p([0, 10, 20, 30], [0, 1, 1, -1], 0, 40, -1, 1, 1000, 100) == "M0 50H250V6H500H750V94"
    assert p([0, 10], [5, 5], 0, 10, 5, 5, 1000, 100) == "M0 50H1000"  # nothing to scale by: mid-height
    assert p([], [], 0, 10, 0, 1, 1000, 100) == ""
    assert p([0, 0.0001, 0.0002, 10], [0, 0.0001, 0, 1], 0, 10, 0, 1, 1000, 100) == "M0 94H1000V6"  # same spot: skipped


# ---------------------------------------------------------------- the page (headless NiceGUI)

def head_json(head, name):
    return json.loads(re.search(rf"window\.{name} = (\{{.*?\}});</script>", head, re.S).group(1))


@pytest.mark.anyio
async def test_the_page_is_served_at_the_root(user, real_model, cm):
    app.setup(DATE)
    await user.open("/")
    plots = user.find(marker="plot").elements
    assert len(plots) == 1  # ONE chart
    plot = plots.pop()
    assert len(plot.figure["data"]) == app.CAP
    head = user.client.head_html
    ft1 = head_json(head, "FT1")
    assert ft1.pop("plot") == plot.id and ft1 == json.loads(json.dumps(cm))
    ft = head_json(head, "FT")
    assert ft["audio"] == user.find(marker="audio").elements.pop().id
    assert ft["now"] == user.find(marker="now").elements.pop().id and ft["narrow"] == app.NARROW
    assert (ft["air_t0_ms"], ft["et_offset_ms"]) == (real_model["air0_ns"] // 10**6, real_model["offset_ms"])
    order = [head.index("window.FT = "), head.index("window.FT1 = "), head.index(f"<script>{app.SYNC_JS}</script>"),
             head.index(f"<script>{app.ONECHART_JS}</script>")]
    assert order == sorted(order)
    now = user.find(marker="now").elements.pop().content
    assert '<span class="ft-now">' in now and '<span class="ft1-now">' in now and ".ft-now{display:none}" in app.CSS
    strip = user.find(marker="strip").elements.pop().content  # the timeline, then the chart's title
    assert strip == app.strip_html(cm, real_model["answers"]) + app.side_head_html()
    await user.should_see("Not investment advice")
    # Step 9: the prototype's address is gone, and so is its link to the page this one replaced
    assert (await user.http_client.get("/next")).status_code == 404
    assert "Current page" not in (await user.http_client.get("/")).text


@pytest.mark.anyio
async def test_the_page_fetches_nothing_from_elsewhere(user, real_model):
    app.setup(DATE)
    page = (await user.http_client.get("/")).text
    remote = ("http://", "https://", "//")
    assert '&lt;a href=\\"' in page  # the elements travel as escaped text in a script: read them as the browser will
    shown = html.unescape(page).replace('\\"', '"')
    fetched = set(re.findall(r'''\bsrc=["']([^"']+)["']''', shown)) | set(re.findall(r'url\(["\']?([^"\')]+)', shown))
    fetched |= set(re.findall(r'''<link\b[^>]*\bhref=["']([^"']+)["']''', shown))
    assert len(fetched) > 10 and "/_nicegui/" in min(fetched)
    assert not sorted(u for u in fetched if u.startswith(remote))  # what the browser loads: no exceptions
    links = {app.IEX_TERMS, app.fed_source(DATE)}  # ordinary links a reader may click, never fetched
    hrefs = set(re.findall(r'''<a\b[^>]*\bhref=["']([^"']+)["']''', shown))
    assert {u for u in hrefs if u.startswith(remote)} == links
    stray = set(re.findall(r"https?://[^\s\"'<>)\\]+", page)) - links
    assert not stray, stray
    assert app.IEX_LINE in page and app.CHART_LABEL in page and app.AUDIO_URL in page
    assert app.CHART_LABEL == "IEX-only prices: IEX quote midpoint (lines)"  # Gate 7 (user decision 2026-12-16)
    assert "How to read this page" in page and "Not investment advice" in page


# ---------------------------------------------------------------- onechart.js's browser half, on a fake page (node)

PAGE = Path(__file__).with_name("onechart_page.js")
iso = app.iso
CURSOR = ["shapes[0].x0", "shapes[0].x1", "shapes[0].visible"]  # a relayout that only moves the word's line


def page_html(m, cm):
    """The page's elements in the order app.root lays them out (of NiceGUI's own wrappers, only the Now line's, whose
    id sync.js looks up)."""
    return ('<div class="ft-page"><div class="ft-top" id="c6"><span class="ft-now">Now: —</span><span class="ft1-now"></span>'
            '<button type="button" class="ft1-help">How to read this</button></div><div class="ft-grid">'
            f'<div class="ft-col">{app.transcript_html(m)}</div><div class="ft-col ft1-side">'
            f'{app.strip_html(cm, m["answers"])}{app.side_head_html()}<div class="ft1-chart"></div>'
            f'{app.side_foot_html(m, cm, DATE)}</div></div>{app.help_html(m)}</div>')


def play(m, cm, steps, narrow=False, late=False, plot_px=600, zero="answer", sync=False, at=0):
    """Load onechart.js (with the real sync.js if `sync`) into the fake page and play the steps: [0] is the page as it opened, then one snapshot after
    each step. The lines are measured from each answer's first word unless `zero` says otherwise (None: the model's
    own default, the start of the press conference)."""
    cm = cm if zero is None else dict(cm, zero=zero)
    stdin = {"ft": {"air_t0_ms": m["air0_ns"] // 10**6, "et_offset_ms": m["offset_ms"], "audio": 5, "now": 6,
                    "u_text": cm["u_text"], "narrow": app.NARROW},
             "ft1": dict(cm, plot=7), "html": page_html(m, cm), "figure": app.figure(cm, m["answers"]),
             "narrow": narrow, "late": late, "at": at, "plot_px": plot_px, "steps": steps}
    r = subprocess.run([NODE, str(PAGE), str(JS), *([str(SYNC)] if sync else [])], input=json.dumps(stdin), capture_output=True, text=True,
                       encoding="utf-8", timeout=120)
    assert r.returncode == 0, r.stderr[-3000:]
    out = json.loads(r.stdout)
    assert len(out) == len(steps) + 1
    assert all(v["sent"] == [] for v in out)  # whatever the steps were, nothing went to a server (Gate 8)
    return out


def play_z(zero, m, cm, steps, **kw):
    return play(m, cm, steps, zero=zero, **kw)


both_zeros = pytest.mark.parametrize("zero", ["answer", "start"])  # review 2026-12-16: "start" is what readers get


def home(cm, i):
    t0 = cm["answers"][i]["t0"]
    return [t0 - 15_000, t0 + 135_000]


def audio_t(m, wall):
    """Seconds into the recording at a wall-clock ms."""
    return (wall - m["offset_ms"] - m["air0_ns"] // 10**6) / 1000


def spoken(m, t):
    """The wall-clock ms of the word highlighted at audio time t: the last one that has started."""
    ts = [float(v) for v in re.findall(r'<span class="w" data-t="([\d.]+)"', app.transcript_html(m))]
    return m["air0_ns"] // 10**6 + math.floor(ts[bisect.bisect_right(ts, t) - 1] * 1000 + 0.5) + m["offset_ms"]


def sx(cm, wall):
    return (wall - cm["view"][0]) / (cm["view"][1] - cm["view"][0]) * 1000


def clock_s(wall):
    d = datetime.fromtimestamp(wall / 1000, tz=timezone.utc)
    return f"{d.hour % 12 or 12}:{d.minute:02d}:{d.second:02d} {'AM' if d.hour < 12 else 'PM'}"


def card_text(card):
    """What a moves card reads as: its HTML without the tags."""
    return html.unescape(re.sub(r"<[^>]+>", "", card))


def look(c):
    return "grey" if c["grey"] else "flag" if c["flag"] else "faint" if c["faint"] else ""


def many(cm, n):
    """The model with n made-up securities, each a copy of TLT: more than there are colours."""
    syms = [f"Z{k}" for k in range(n)]
    return dict(cm, symbols=syms, **{key: {s: cm[key]["TLT"] for s in syms}
                                     for key in ("series", "moves", "base", "so_far", "cards")})


@needs_node
def test_page_opens_on_the_opening_statement(real_model, cm):
    s = play(real_model, cm, [])[0]
    a, syms = cm["answers"][0], cm["symbols"]
    assert s["state"] == {"i": 0, "slots": syms + [None, None], "focus": None, "range": home(cm, 0), "cursor": None,
                          "follow": True, "lines": syms, "zero": "answer"}
    assert s["zero"] == [["start", "false", False], ["answer", "true", True]]
    assert (s["what"], s["follow_hidden"], s["now"], s["pt_head"]) == ("Opening statement", True, "", "pointer")
    assert s["sub"] == "Change since its first word (2:30:35 PM ET ±1.45 s), in basis points"
    assert s["x"] == [iso(v) for v in home(cm, 0)] and s["tickmode"] == "array"
    assert s["ticktext"][:10] == ["−2 min", "−1 min", "−30 s", "−10 s", "0 s", "+10 s", "+30 s", "+1 min",
                                  "+2 min", "+3 min"]
    assert s["tickvals"][:9] == [iso(a["t0"] + h * 1000) for h in (-120, -60, -30, -10, 0, 10, 30, 60, 120)]
    assert s["ticktext"][-1] == "+31 min" and len(s["tickvals"]) == len(s["ticktext"]) == 38  # to the end of the data
    assert s["pt_title"] == "Each line's height at the time under the mouse: its change since this answer's first word"
    assert s["y"][0] <= -11.1 - 0.5 and s["y"][1] >= 0.5  # TLT is 11.1 bp down two minutes in; zero is in view
    word, band, first = s["shapes"][:3]
    assert (band["visible"], band["x0"], band["x1"]) == (True, iso(a["t0"]), iso(a["end"]))
    assert (first["visible"], first["x0"], first["x1"]) == (True, iso(a["t0"] - 1451), iso(a["t0"] + 1451))
    assert word["visible"] is False and not any(w["visible"] for w in s["shapes"][3:])
    for k, sym in enumerate(syms):
        assert s["data"][k] == {"visible": True, "n": len(cm["series"][sym]["t"]), "opacity": 1, "width": 2}
        r = s["rows"][sym]
        assert (r["on"], r["checked"], r["focus"], r["sw"], r["sf"], r["pt"]) == (True, True, False,
                                                                                 app.PALETTE[k], "0.0", "–")
        assert r["hz"] == {str(c["h"]): [c["text"], look(c)] for c in cm["moves"][sym][0]}
    assert [d["visible"] for d in s["data"][6:]] == [False, False]
    assert [p[:5] for p in s["strip"]["paths"]] == [[sym, app.PALETTE[k], 1, "path", True]
                                                   for k, sym in enumerate(syms)]
    assert all(p[5] > 1000 for p in s["strip"]["paths"])  # a real line, not a stub
    lo, hi = home(cm, 0)
    assert s["strip"]["win"] == pytest.approx([sx(cm, lo), sx(cm, hi) - sx(cm, lo)], abs=0.011)
    assert s["strip"]["cur"][2] == "hidden"
    assert s["selected"] == [0] and s["detail"] == {"hidden": True, "sym": None, "text": ""}
    assert s["notes"] == {"cap": True, "audio": True} and s["audio"] == {"t": 0, "plays": 0, "paused": True}
    assert [c["call"] for c in s["calls"]] == ["update"]  # one draw
    assert s["words"] == 4327


@needs_node
def test_every_answer_on_the_page_reads_its_table(real_model, cm):
    """The page's own promise, on the page: for all 18 answers the drawn line at each horizon is the cell beside it."""
    steps = []
    for i, a in enumerate(cm["answers"]):
        steps += [["api", "select", [i, False]],
                  ["probe", [iso(a["t0"])] + [iso(a["t0"] + h * 1000) for h in cm["horizons"]]]]
    out, n = play(real_model, cm, steps)[1:], 0
    for i, a in enumerate(cm["answers"]):
        s, p = out[2 * i], out[2 * i + 1]["extra"]
        assert (s["state"]["i"], s["state"]["follow"], s["follow_hidden"]) == (i, False, False)  # shown, not played
        assert s["x"] == [iso(v) for v in home(cm, i)] and s["selected"] == [i]
        assert s["what"] == a["label"] + (f' · to {a["asker"]}' if a["asker"] else "")
        assert s["sub"] == f'Change since its first word ({a["et"]} ET ±1.45 s), in basis points'
        assert s["shapes"][1]["x0"] == iso(a["t0"]) and s["shapes"][2]["x1"] == iso(a["t0"] + 1451)
        assert s["ticktext"][3:9] == ["−10 s", "0 s", "+10 s", "+30 s", "+1 min", "+2 min"]  # a short answer too
        assert s["tickvals"][3:9] == [iso(a["t0"] + h * 1000) for h in (-10, 0, 10, 30, 60, 120)]
        for sym in cm["symbols"]:
            cells = cm["moves"][sym][i]
            assert s["rows"][sym]["sf"] == app.signed(cm["so_far"][sym][i]), (i, sym)
            assert s["rows"][sym]["hz"] == {str(c["h"]): [c["text"], look(c)] for c in cells}
            assert p["titles"][sym] == [c["tip"] for c in cells]
            assert p["lines"][sym][0] == 0  # every line starts from the first word
            for c, y in zip(cells, p["lines"][sym][1:], strict=True):
                assert y == pytest.approx(float(c["text"].strip("()").replace("−", "-")), abs=0.0501), (i, sym)
                n += 1
    assert n == 432


@needs_node
@both_zeros
def test_ticking_on_the_page(real_model, cm, zero):
    s = play_z(zero, real_model, cm, [["tick", "IEF", False], ["tick", "TLT", False], ["tick", "IEF", True],
                              ["tick", "TLT", True], ["name", "SHY"], ["tick", "SHY", False], ["name", "TIP"],
                              ["tick", "HYG", False]])
    rest = ["SHY", "TIP", "LQD", "HYG", None, None]
    assert s[1]["state"]["slots"] == ["TLT", None] + rest and s[1]["state"]["lines"] == ["TLT"] + rest[:4]
    assert s[1]["rows"]["IEF"] | {"hz": 0, "sf": 0} == {"on": False, "focus": False, "checked": False, "sw": "",
                                                        "sf": 0, "pt": "–", "hz": 0}
    assert s[1]["rows"]["IEF"]["hz"]["120"][0] == cm["moves"]["IEF"][0][3]["text"]  # its numbers stay in the table
    assert [d["visible"] for d in s[1]["data"]] == [True, False, True, True, True, True, False, False]
    assert s[1]["rows"]["SHY"]["sw"] == app.PALETTE[2]  # the others keep their colours
    assert [p[:2] for p in s[1]["strip"]["paths"]] == [["TLT", app.PALETTE[0]]] + [
        [sym, app.PALETTE[k + 2]] for k, sym in enumerate(rest[:4])]
    assert s[2]["state"]["slots"] == [None, None] + rest and s[2]["strip"]["paths"][0][0] == "SHY"
    assert s[3]["state"]["slots"] == ["IEF", None] + rest  # the LOWEST free colour: TLT's old blue
    assert s[3]["rows"]["IEF"]["sw"] == app.PALETTE[0] and s[3]["rows"]["IEF"]["checked"] is True
    assert s[4]["state"]["slots"] == ["IEF", "TLT"] + rest and s[4]["rows"]["TLT"]["sw"] == app.PALETTE[1]
    assert [p[:2] for p in s[4]["strip"]["paths"]][:2] == [["IEF", app.PALETTE[0]], ["TLT", app.PALETTE[1]]]
    assert [d["visible"] for d in s[4]["data"]] == [True] * 6 + [False] * 2
    assert all(n["cap"] for n in (v["notes"] for v in s))  # never near the cap
    assert s[5]["state"]["focus"] == "SHY" and s[5]["detail"]["sym"] == "SHY"
    assert s[6]["state"]["focus"] is None and s[6]["detail"] == {"hidden": True, "sym": None, "text": ""}  # unticked: no longer picked
    assert all(d["opacity"] == 1 for d in s[6]["data"] if d["visible"]) and s[6]["state"]["slots"][2] is None
    assert s[8]["state"]["focus"] == "TIP" and s[8]["detail"]["sym"] == "TIP"  # another one unticked: still picked
    assert s[8]["rows"]["TIP"]["focus"] and not s[8]["rows"]["HYG"]["on"]


@needs_node
@both_zeros
def test_a_ninth_security_is_refused_with_a_note(real_model, cm, zero):
    """More securities than colours, on the page: the first eight are drawn, a ninth tick says why not."""
    cm10 = many(cm, 10)
    s = play_z(zero, real_model, cm10, [["tick", "Z8", True], ["tick", "Z0", False], ["tick", "Z8", True], ["name", "Z9"],
                               ["name", "Z3"]])
    first8 = [f"Z{k}" for k in range(8)]
    assert s[0]["state"]["slots"] == first8 and all(d["visible"] for d in s[0]["data"])
    assert [s[0]["rows"][z]["on"] for z in ("Z7", "Z8", "Z9")] == [True, False, False]
    assert s[0]["rows"]["Z9"]["hz"]["10"][0] == cm["moves"]["TLT"][0][0]["text"]  # undrawn, but its row has numbers
    assert s[0]["notes"]["cap"] is True and len(s[0]["strip"]["paths"]) == 8
    assert s[1]["notes"]["cap"] is False and s[1]["rows"]["Z8"] | {"hz": 0} == s[0]["rows"]["Z8"] | {"hz": 0}
    assert s[1]["state"]["slots"] == first8 and s[1]["calls"] == []  # refused: nothing redrawn, the box unticked again
    assert s[2]["notes"]["cap"] is True and s[2]["state"]["slots"] == [None] + first8[1:]
    assert s[3]["state"]["slots"] == ["Z8"] + first8[1:] and s[3]["rows"]["Z8"]["sw"] == app.PALETTE[0]
    assert s[4]["notes"]["cap"] is False and s[4]["state"]["focus"] is None and s[4]["calls"] == []  # a name, when full
    assert s[5]["state"]["focus"] == "Z3"


@needs_node
def test_clicking_a_name_on_the_page(real_model, cm):
    s = play(real_model, cm, [["api", "select", [5, False]], ["name", "SHY"], ["enter", "HYG"], ["leave", "HYG"],
                              ["name", "SHY"], ["tick", "LQD", False], ["name", "LQD"]])
    t0, cells = cm["answers"][5]["t0"], cm["moves"]["SHY"][5]
    for v in (s[2], s[4]):  # SHY picked (and again once the mouse has left HYG's row)
        assert v["state"]["focus"] == "SHY" and v["rows"]["SHY"]["focus"] and not v["rows"]["TLT"]["focus"]
        assert [(d["opacity"], d["width"]) for d in v["data"][:6]] == [(0.25, 2)] * 2 + [(1, 3)] + [(0.25, 2)] * 3
        assert [p[2] for p in v["strip"]["paths"]] == [0.25, 0.25, 1, 0.25, 0.25, 0.25]
        assert v["detail"] == {"hidden": False, "sym": "SHY", "text": card_text(cm["cards"]["SHY"][5])}
        for w, c in zip(v["shapes"][3:], cells, strict=True):  # its range at each horizon, in its own colour
            assert w == {"visible": True, "x0": iso(t0 + c["h"] * 1000), "x1": iso(t0 + c["h"] * 1000),
                         "y0": c["lo"], "y1": c["hi"], "color": app.PALETTE[2]}
    assert [(d["opacity"], d["width"]) for d in s[3]["data"][:6]] == [(0.25, 2)] * 5 + [(1, 3)]  # pointed at: HYG
    assert s[3]["strip"]["paths"][5][2] == 1 and s[3]["strip"]["paths"][2][2] == 0.25
    assert [c["call"] for c in s[3]["calls"]] == ["restyle"] and s[3]["shapes"][3:] == s[2]["shapes"][3:]
    assert s[5]["state"]["focus"] is None and s[5]["detail"] == {"hidden": True, "sym": None, "text": ""}  # clicked again: undone
    assert [(d["opacity"], d["width"]) for d in s[5]["data"][:6]] == [(1, 2)] * 6
    assert not any(w["visible"] for w in s[5]["shapes"][3:]) and not s[5]["rows"]["SHY"]["focus"]
    assert s[7]["state"]["slots"][4] == "LQD" and s[7]["state"]["focus"] == "LQD"  # a name ticks its own box
    assert s[7]["rows"]["LQD"]["checked"] and s[7]["shapes"][3]["color"] == app.PALETTE[4]


@needs_node
@both_zeros
def test_play_on_the_page(real_model, cm, zero):
    m, a = real_model, real_model["answers"][5]
    t0 = cm["answers"][5]["t0"]
    s = play_z(zero, m, cm, [["play", 5], ["word", a["t_start"] + 1.0], ["word", a["t_start"] - 2.0],
                     ["word", a["t_start"] - 6.0], ["word", None], ["word", a["t_start"] + 1.0],
                     ["word", a["t_start"] + 1.0]])
    assert s[1]["audio"] == {"t": a["t_start"], "plays": 1, "paused": False}  # from the first word
    assert (s[1]["state"]["i"], s[1]["state"]["follow"], s[1]["follow_hidden"]) == (5, True, True)
    assert s[1]["x"] == [iso(v) for v in home(cm, 5)] and s[1]["selected"] == [5] and s[1]["scrolls"] == 0
    assert s[1]["notes"]["audio"] is True and s[1]["what"] == "Answer 5 · to CHRIS RUGABER"
    w = spoken(m, a["t_start"] + 1.0)
    assert t0 < w <= t0 + 1000 and s[2]["state"]["cursor"] == w
    assert s[2]["shapes"][0] | {"y0": 0, "y1": 0, "color": 0} == {"visible": True, "x0": iso(w), "x1": iso(w), "y0": 0,
                                                                 "y1": 0, "color": 0}
    assert s[2]["strip"]["cur"][:2] == pytest.approx([sx(cm, w)] * 2, abs=0.0051) and s[2]["strip"]["cur"][2] == "visible"
    assert s[2]["now"] == f"Answer 5 · {clock_s(w)} ET" == "Answer 5 · 2:42:24 PM ET"
    assert s[2]["calls"] == [{"call": "relayout", "keys": CURSOR}] and s[2]["state"]["i"] == 5  # the word's line only
    early = spoken(m, a["t_start"] - 2.0)  # the audio a moment before the first word: still the answer just picked
    assert t0 - 5000 < early < t0 and s[3]["state"]["cursor"] == early
    assert s[3]["state"]["i"] == 5 and s[3]["calls"] == [{"call": "relayout", "keys": CURSOR}]
    assert s[3]["now"].endswith(" ET") and not s[3]["now"].startswith("Answer 5")  # the reporter is still talking
    before = spoken(m, a["t_start"] - 6.0)  # further back than the 5 s: the answer before is the one on air
    assert before < t0 - 5000 and s[4]["state"]["i"] == 4 and s[4]["selected"] == [4]
    assert s[4]["state"]["range"][0] <= before <= s[4]["state"]["range"][1]
    assert s[5]["state"]["cursor"] is None and s[5]["now"] == "" and s[5]["shapes"][0]["visible"] is False
    assert s[5]["strip"]["cur"][2] == "hidden" and s[5]["state"]["i"] == 4
    assert s[5]["calls"] == [{"call": "relayout", "keys": ["shapes[0].visible"]}]
    assert s[6]["state"]["i"] == 5 and s[7]["calls"] == [] and s[7]["state"]["cursor"] == w  # the same word: nothing


@needs_node
@both_zeros
def test_the_page_follows_the_audio(real_model, cm, zero):
    """User decision 2026-12-15 (second round), on the page: nothing here is clicked but the audio's own position
    (and one zoom); the chart goes where the words are."""
    m, ans = real_model, cm["answers"]
    a0, a7, a8 = ans[0]["t0"], ans[7]["t0"], ans[8]["t0"]
    at = lambda wall: audio_t(m, wall)  # noqa: E731
    steps = [["word", at(a7 + 10_000)], ["word", at(a8 - 4000)], ["word", at(a8 + 1000)], ["word", at(a0 + 100_000)],
             ["word", at(a0 + 136_000)], ["word", at(a0 + 300_000)], ["word", at(a0 + 30_000)],
             ["zoom", a0, a0 + 30_000], ["word", at(a7 + 5000)], ["follow"], ["zoom", a7, a7 + 10_000],
             ["word", at(a8 + 2000)], ["dbl"], ["zoom", cm["view"][0] - 60_000, cm["view"][0] + 30_000],
             ["zoom", cm["view"][1] - 30_000, cm["view"][1] + 60_000]]
    s = play_z(zero, m, cm, steps)
    assert s[1]["state"]["i"] == 7 and s[1]["x"] == [iso(v) for v in home(cm, 7)] and s[1]["selected"] == [7]
    assert s[1]["what"].startswith("Answer 7") and s[1]["rows"]["TLT"]["sf"] == app.signed(cm["so_far"]["TLT"][7])
    assert [c["call"] for c in s[1]["calls"]] == ["relayout", "update"] and s[1]["calls"][0]["keys"] == CURSOR
    assert s[1]["audio"]["plays"] == 0 and s[1]["state"]["follow"] is True  # followed, not played
    q = spoken(m, at(a8 - 4000))  # the question before answer 8 is watched on answer 7
    assert ans[7]["end"] < q < a8 and s[2]["state"]["cursor"] == q and s[2]["state"]["i"] == 7
    assert s[2]["x"] == s[1]["x"] and s[2]["calls"] == [{"call": "relayout", "keys": CURSOR}]
    assert s[3]["state"]["i"] == 8 and s[3]["x"] == [iso(v) for v in home(cm, 8)]  # its first word has aired
    assert s[4]["state"]["i"] == 0 and s[4]["x"] == [iso(v) for v in home(cm, 0)]  # sought back to the opening
    w = spoken(m, at(a0 + 136_000))  # past the right edge of a long answer: the page turns, in one relayout
    assert w > home(cm, 0)[1] and s[5]["state"]["range"] == [w - 15_000, w + 135_000] and s[5]["state"]["i"] == 0
    assert s[5]["x"] == [iso(w - 15_000), iso(w + 135_000)] and [c["call"] for c in s[5]["calls"]] == ["relayout"]
    assert set(s[5]["calls"][0]["keys"]) == {"xaxis.range", "yaxis.range", *CURSOR}
    assert s[5]["strip"]["win"] == pytest.approx([sx(cm, w - 15_000), sx(cm, 150_000) - sx(cm, 0)], abs=0.011)
    assert s[5]["y"] != s[4]["y"]  # the price axis fits the new page
    far = spoken(m, at(a0 + 300_000))
    assert s[6]["state"]["range"] == [far - 15_000, far + 135_000] and s[6]["state"]["i"] == 0
    assert s[7]["x"] == [iso(v) for v in home(cm, 0)]  # sought back within the same answer: its own view
    zoomed = [iso(a0).replace("T", " ") + "0", iso(a0 + 30_000).replace("T", " ") + "0"]
    assert (s[8]["state"]["follow"], s[8]["follow_hidden"], s[8]["state"]["range"]) == (False, False, [a0, a0 + 30_000])
    assert s[8]["x"] == zoomed and s[8]["calls"] == [{"call": "relayout", "keys": ["yaxis.range", "xaxis.ticktext"]}]
    assert s[8]["y"][0] > s[7]["y"][0]  # 30 s of the opening has moved less than its first 135 s
    assert s[8]["strip"]["win"] == pytest.approx([sx(cm, a0), sx(cm, 30_000) - sx(cm, 0)], abs=0.011)
    assert s[9]["state"]["i"] == 0 and s[9]["x"] == zoomed  # the reader's zoom is left alone
    assert s[9]["calls"] == [{"call": "relayout", "keys": CURSOR}] and s[9]["state"]["cursor"] == spoken(m, at(a7 + 5000))
    assert (s[10]["state"]["i"], s[10]["state"]["follow"], s[10]["follow_hidden"]) == (7, True, True)  # the button
    assert s[10]["x"] == [iso(v) for v in home(cm, 7)]
    assert s[11]["state"]["follow"] is False and s[12]["state"]["i"] == 7
    assert (s[13]["state"]["i"], s[13]["state"]["follow"]) == (8, True)  # a double-click follows again too
    assert s[13]["x"] == [iso(v) for v in home(cm, 8)] and s[13]["follow_hidden"] is True
    assert s[14]["strip"]["win"] == pytest.approx([0, sx(cm, cm["view"][0] + 30_000)], abs=0.011)  # kept on the strip
    assert s[15]["strip"]["win"] == pytest.approx([sx(cm, cm["view"][1] - 30_000), sx(cm, 30_000) - sx(cm, 0)], abs=0.011)


@needs_node
@both_zeros
def test_back_to_the_current_word_before_any_word(real_model, cm, zero):
    s = play_z(zero, real_model, cm, [["api", "select", [3, False]], ["follow"]])
    assert s[1]["state"]["follow"] is False and s[2]["state"]["follow"] is True and s[2]["follow_hidden"] is True
    assert s[2]["state"]["i"] == 3 and s[2]["x"] == [iso(v) for v in home(cm, 3)]


@needs_node
@both_zeros
def test_strip_clicks_on_the_page(real_model, cm, zero):
    m, ans = real_model, cm["answers"]
    between = ans[3]["t0"] - 8000  # in the question before answer 3
    assert ans[2]["end"] < between
    s = play_z(zero, m, cm, [["strip", (ans[12]["t0"] + ans[12]["end"]) // 2], ["strip", between],
                     ["word", audio_t(m, between)], ["strip", cm["view"][0] + 1000], ["play", 5], ["strip", between],
                     ["word", m["answers"][5]["t_start"] - 2.0], ["strip", ans[0]["t0"] + 200_000],
                     ["zoom", ans[0]["t0"], ans[0]["t0"] + 20_000], ["strip", between]])
    assert s[1]["audio"] == {"t": m["answers"][12]["t_start"], "plays": 1, "paused": False}  # an answer: its first word
    assert s[1]["state"]["i"] == 12 and s[1]["state"]["follow"] is True and s[1]["selected"] == [12]
    assert s[2]["audio"]["t"] == pytest.approx(audio_t(m, between), abs=0.0021) and s[2]["audio"]["plays"] == 2
    assert s[2]["state"]["follow"] is True and s[2]["follow_hidden"] is True and s[2]["calls"] == []
    assert s[3]["state"]["i"] == 2 and s[3]["x"][0] <= iso(spoken(m, audio_t(m, between))) <= s[3]["x"][1]
    assert s[4]["audio"]["t"] == 0 and s[4]["audio"]["plays"] == 3  # before the recording starts: from its start
    assert s[5]["state"]["i"] == 5
    assert s[7]["state"]["i"] == 4  # the strip click let go of answer 5: 2 s before it is answer 4's time again
    assert s[8]["audio"]["t"] == m["answers"][0]["t_start"] and s[8]["state"]["i"] == 0  # the opening is an answer too
    assert (s[9]["state"]["follow"], s[9]["follow_hidden"]) == (False, False)
    assert (s[10]["state"]["follow"], s[10]["follow_hidden"]) == (True, True)  # a strip click follows again
    assert s[10]["audio"]["t"] == pytest.approx(audio_t(m, between), abs=0.0021)


@needs_node
def test_chart_clicks_and_the_pointer(real_model, cm):
    m, ans = real_model, cm["answers"]
    a5, a6 = ans[5], ans[6]
    assert a5["end"] + 2000 < a6["t0"] < a5["t0"] + 130_000  # answer 6 begins inside answer 5's view
    steps = [["api", "select", [5, False]], ["chart", a5["t0"] + 20_000], ["chart", a5["end"] + 1000],
             ["chart_px", 100 + 48 - 5], ["chart", a6["t0"] + 2000], ["chart", a6["t0"] + 5000],
             ["move", a6["t0"] + 30_000], ["move", [a6["t0"] + 50_000, a6["t0"] - 5000]], ["leave_chart"],
             ["move", a6["t0"] + 30_000], ["move_px", 100 + 48 + 600 + 4], ["move", a6["t0"] + 30_000],
             ["move_px", 100 + 48 - 4]]
    s = play(m, cm, steps)
    for v in s[2:5]:  # the answer already shown, a question, and left of the plot: nothing happens
        assert v["state"]["i"] == 5 and v["audio"]["plays"] == 0 and v["calls"] == []
    assert s[5]["state"]["i"] == 6 and s[5]["audio"] == {"t": m["answers"][6]["t_start"], "plays": 1, "paused": False}
    assert s[5]["state"]["follow"] is True and s[6]["audio"]["plays"] == 1 and s[6]["calls"] == []

    def at(wall):
        out = {}
        for sym in cm["symbols"]:
            price = app.standing(cm["series"][sym], wall - cm["t_ref"])
            out[sym] = app.signed((price / cm["base"][sym][6] - 1) * 1e4)
        return out
    assert s[7]["pt_head"] == "at +30 s" and {k: r["pt"] for k, r in s[7]["rows"].items()} == at(a6["t0"] + 30_000)
    assert s[7]["rows"]["TLT"]["pt"] == s[7]["rows"]["TLT"]["hz"]["30"][0].strip("()")  # the +30 s cell's own number
    assert s[7]["extra"] == {"frames": 1} and s[7]["calls"] == []
    assert s[8]["extra"] == {"frames": 1}  # two moves in one frame: one update, with the last
    assert s[8]["pt_head"] == "at −5 s" and {k: r["pt"] for k, r in s[8]["rows"].items()} == at(a6["t0"] - 5000)
    for k in (9, 11, 13):  # off the chart, right of the plot area, left of it
        assert s[k]["pt_head"] == "pointer" and all(r["pt"] == "–" for r in s[k]["rows"].values()), k
    assert s[10]["pt_head"] == s[12]["pt_head"] == "at +30 s"


@needs_node
@both_zeros
def test_audio_that_will_not_start_says_so(real_model, cm, zero):
    s = play_z(zero, real_model, cm, [["audio", {"fail": "NotAllowedError"}], ["play", 2], ["audio", {"fail": None}],
                              ["play", 3], ["audio", {"fail": "AbortError"}], ["play", 4]])
    assert (s[2]["notes"]["audio"], s[2]["warns"], s[2]["state"]["i"]) == (False, 1, 2)  # shown; the chart still moved
    assert (s[4]["notes"]["audio"], s[4]["warns"]) == (True, 1)  # it played: the note goes
    assert (s[6]["notes"]["audio"], s[6]["warns"], s[6]["audio"]["plays"]) == (True, 1, 3)  # cut short by a click: no note


@needs_node
@both_zeros
def test_a_pick_on_a_phone_brings_the_chart_up(real_model, cm, zero):
    s = play_z(zero, real_model, cm, [["play", 2], ["api", "select", [3, False]], ["word", audio_t(real_model, cm["answers"][9]["t0"])],
                              ["help"], ["close"]], narrow=True)
    assert [v["scrolls"] for v in s] == [0, 1, 1, 1, 1, 1]  # only a pick by hand scrolls; following never does
    assert [v["dialog"] for v in s] == [False, False, False, False, True, False]


@needs_node
def test_a_picked_range_is_kept_in_view(real_model, cm):
    """The price axis takes the clicked security's ranges in, both ways: TLT's +30 s range tops answer 11's lines, and
    its +2 min range reaches below answer 13's."""
    s = play(real_model, cm, [["api", "select", [11, False]], ["name", "TLT"], ["api", "select", [13, False]]])
    top = max(c["hi"] for c in cm["moves"]["TLT"][11])
    bottom = min(c["lo"] for c in cm["moves"]["TLT"][13])
    assert s[1]["y"][1] < top + 0.5 and s[2]["y"][1] == pytest.approx(top + 0.5, abs=0.0051)
    assert s[2]["y"][0] == s[1]["y"][0]
    drawn = [(w["y0"], w["y1"]) for w in s[2]["shapes"][3:]]  # each range from its bottom to its top
    assert drawn == [(c["lo"], c["hi"]) for c in cm["moves"]["TLT"][11]] and all(lo < hi for lo, hi in drawn)
    assert s[3]["state"]["focus"] == "TLT" and s[3]["y"][0] == pytest.approx(bottom - 0.5, abs=0.0051)
    assert s[3]["detail"]["text"] == card_text(cm["cards"]["TLT"][13]) != s[2]["detail"]["text"]  # the card follows


@needs_node
def test_a_security_with_gaps_on_the_page(real_model, cm):
    """Made-up gaps the real day doesn't have: no base price from the moves (the line is measured from the midpoint
    standing at the first word instead), no 'so far', and one horizon without a range (no whisker for it)."""
    cells = [[dict(c, lo=None, hi=None) if c["h"] == 30 else c for c in row] for row in cm["moves"]["TLT"]]
    gaps = dict(cm, base=dict(cm["base"], TLT=[None] * 18), so_far=dict(cm["so_far"], TLT=[None] * 18),
                moves=dict(cm["moves"], TLT=cells))
    a = cm["answers"][5]
    s = play(real_model, gaps, [["api", "select", [5, False]], ["name", "TLT"],
                                ["probe", [iso(a["t0"]), iso(a["t0"] + 120_000)]]])
    assert s[1]["rows"]["TLT"]["sf"] == "—" and s[1]["rows"]["IEF"]["sf"] == app.signed(cm["so_far"]["IEF"][5])
    assert s[1]["data"][0]["visible"] is True and s[1]["state"]["lines"] == cm["symbols"]
    at0 = app.standing(cm["series"]["TLT"], a["t0"] - cm["t_ref"])
    later = app.standing(cm["series"]["TLT"], a["t0"] + 120_000 - cm["t_ref"])
    assert s[3]["extra"]["lines"]["TLT"] == pytest.approx([0, (later / at0 - 1) * 1e4], abs=0.0051)
    kept = [c for c in cells[5] if c["lo"] is not None]
    assert [c["h"] for c in kept] == [10, 60, 120]
    assert [(w["visible"], w["x0"]) for w in s[2]["shapes"][3:]] == [
        (True, iso(a["t0"] + c["h"] * 1000)) for c in kept] + [(False, s[1]["shapes"][6]["x0"])]


@needs_node
def test_the_strip_lines_on_the_page(real_model, cm):
    """Each strip line is the security's change since the press conference went on air, on one scale for all of them,
    with room above for the answers' tags; it is the helper's own path, and it changes with the ticked set."""
    s = play(real_model, cm, [["strip_d"], ["tick", "TLT", False], ["strip_d"]])

    def expect(syms):
        ys = {}
        for sym in syms:
            se = cm["series"][sym]
            began = app.standing(se, cm["on_air"][0] - cm["t_ref"])
            ys[sym] = run({"rebase": [[se["mid"], began]]})["rebase"][0]
        lo = min(0, *(min(y) for y in ys.values()))
        hi = max(0, *(max(y) for y in ys.values()))
        hi += (hi - lo) * 0.35
        calls = [[[t + cm["t_ref"] for t in cm["series"][sym]["t"]], ys[sym], *cm["view"], lo, hi, 1000, 100]
                 for sym in syms]
        return dict(zip(syms, run({"stripPath": calls})["stripPath"], strict=True)), (lo, hi)
    all6, scale6 = expect(cm["symbols"])
    assert s[1]["extra"] == all6
    rest, scale5 = expect(cm["symbols"][1:])
    assert s[3]["extra"] == rest and scale5 != scale6 and rest["IEF"] != all6["IEF"]  # rescaled without TLT


@needs_node
def test_the_page_waits_for_the_chart(real_model, cm):
    """On a cold load the script runs before NiceGUI has mounted the chart: it looks again until it is there."""
    s = play(real_model, cm, [["play", 2]], late=True)
    # it looked three times: not mounted, mounted but not drawn yet (no _fullLayout), drawn
    assert s[0]["asked"] == 3 and s[0]["state"]["i"] == 0 and s[0]["x"] == [iso(v) for v in home(cm, 0)]
    assert s[1]["state"]["i"] == 2 and s[1]["audio"]["plays"] == 1


@needs_node
def test_every_play_button_seeks_then_plays(real_model, cm):
    """Gate 6a-1: each of the 18 starts its own answer, and play() comes after the seek, so nothing of the old spot is
    heard (tools/gate6a_check.js times it live)."""
    s = play(real_model, cm, [["play", i] for i in range(18)])
    for i, a in enumerate(real_model["answers"]):
        assert s[i + 1]["audio"] == {"t": a["t_start"], "plays": i + 1, "paused": False}, i
        assert s[i + 1]["played_from"] == a["t_start"] and s[i + 1]["state"]["i"] == i and s[i + 1]["selected"] == [i]


# ---------------------------------------------------------------- sync.js and onechart.js together, as on the page

def assert_agree(m, cm, s, t):
    """Everything that shows the word, at audio time t, shows the same one: sync.js's highlight and Now line,
    onechart.js's Now line, the chart's cursor and the strip's. Returns the word's wall-clock ms."""
    w = spoken(m, t)
    wall_s = (w - m["offset_ms"] - m["air0_ns"] // 10**6) / 1000
    assert len(s["sync"]["lit"]) == 1 and float(s["sync"]["lit"][0]) == pytest.approx(wall_s, abs=1e-6)
    label = re.fullmatch(r"Now: (?:(.*) · )?(\S+ [AP]M) ET ±1\.45 s · (\S+) UTC", s["sync"]["now"])
    assert label[2] == clock_s(w) and label[3] == utc_clock((w - m["offset_ms"]) * 10**6)
    assert s["now"] == f"{label[1]} · {clock_s(w)} ET"  # onechart.js's short one: the same turn, the same time
    assert s["state"]["cursor"] == w
    cursor = s["shapes"][0]
    assert (cursor["visible"], cursor["x0"], cursor["x1"]) == (True, iso(w), iso(w))
    assert s["strip"]["cur"][:2] == pytest.approx([sx(cm, w)] * 2, abs=0.0051) and s["strip"]["cur"][2] == "visible"
    assert s["sync"]["in_view"] is True  # and the transcript has scrolled to it
    return w


@needs_node
@both_zeros
def test_the_two_scripts_together_follow_the_audio(real_model, cm, zero):
    """Step 9: only the audio is moved here. A seek, playback frame by frame, and a play button each move the
    highlight, both Now lines, the chart's cursor, the strip's cursor and the chart that follows, all to one word."""
    m, a7, a8 = real_model, real_model["answers"][7], real_model["answers"][8]
    steps = [["seek", a7["t_start"]], ["seek", a7["t_start"] + 20], ["play", 8], ["frame", a8["t_start"] + 0.01],
             ["frame", a8["t_start"] + 1.5], ["frame", a8["t_start"] + 3.0], ["pause"], ["seek", 1.0],
             ["seek", a7["t_start"] + 5]]
    s = play(m, cm, steps, zero=zero, sync=True)
    assert s[0]["sync"] == {"lit": [], "now": "Now: —", "in_view": None} and s[0]["now"] == ""
    for k, t in ((1, a7["t_start"]), (2, a7["t_start"] + 20), (3, a8["t_start"]), (5, a8["t_start"] + 1.5),
                 (6, a8["t_start"] + 3.0), (9, a7["t_start"] + 5)):
        w = assert_agree(m, cm, s[k], t)
        i = 7 if k in (1, 2, 9) else 8
        assert s[k]["state"]["i"] == i and s[k]["state"]["follow"] is True and s[k]["what"].startswith(f"Answer {i}"), k
        assert s[k]["state"]["range"][0] <= w <= s[k]["state"]["range"][1] and s[k]["selected"] == [i]
        assert s[k]["sync"]["now"].startswith(f"Now: Answer {i} · ")
    assert s[1]["state"]["cursor"] == cm["answers"][7]["t0"]  # the answer's own first word, to the ms
    assert s[4]["calls"] == [] and s[4]["sync"] == s[3]["sync"]  # a frame inside the same word: nothing is redrawn
    assert s[7]["calls"] == [] and s[7]["state"] == s[6]["state"]  # nor on pause
    assert [c["keys"] for c in s[2]["calls"]] == [CURSOR]  # one word, one relayout
    # back before the first word: no highlight, no cursors, and the chart that follows is on the opening statement
    assert s[8]["sync"] == {"lit": [], "now": "Now: —", "in_view": None} and s[8]["now"] == ""
    assert s[8]["state"]["cursor"] is None and s[8]["shapes"][0]["visible"] is False
    assert s[8]["strip"]["cur"][2] == "hidden" and s[8]["state"]["i"] == 0


@needs_node
def test_the_two_scripts_together_on_a_long_answer_and_a_zoom(real_model, cm):
    m, t0, a0 = real_model, real_model["answers"][0]["t_start"], cm["answers"][0]["t0"]
    s = play(m, cm, [["play", 0], ["frame", t0 + 134], ["frame", t0 + 136], ["zoom", a0, a0 + 30_000],
                     ["frame", t0 + 200]], sync=True)
    assert s[2]["state"]["range"] == home(cm, 0)
    w = assert_agree(m, cm, s[3], t0 + 136)
    assert s[3]["state"]["range"] == [w - 15_000, w + 135_000]  # playback turned the page
    assert_agree(m, cm, s[5], t0 + 200)  # a reader's zoom stays put; the word's lines move on without it
    assert s[5]["state"]["range"] == [a0, a0 + 30_000] and s[5]["state"]["follow"] is False


@needs_node
@pytest.mark.parametrize("sync", [False, True])
def test_a_chart_drawn_late_starts_on_the_word_already_playing(real_model, cm, sync):
    """The chart appears long after sync.js starts (plotly.js is 1 MB), so the word's event can be over by then: it
    asks for the word once."""
    t = real_model["answers"][5]["t_start"] + 10
    s = play(real_model, cm, [], late=True, sync=sync, at=t)[0]
    w = assert_agree(real_model, cm, s, t) if sync else spoken(real_model, t)
    assert s["asked"] == 3 and s["state"]["cursor"] == w and s["state"]["i"] == 5 and s["state"]["follow"] is True
    assert s["shapes"][0]["x0"] == iso(w) and s["now"] == f"Answer 5 · {clock_s(w)} ET"


@needs_node
def test_spaced_labels():
    f = lambda *args: run({"spacedLabels": [list(args)]})["spacedLabels"][0]  # noqa: E731
    vals, text = [1000, 11_000, 31_000, 61_000, 121_000], ["0 s", "+10 s", "+30 s", "+1 min", "+2 min"]
    assert f(vals, text, 0.004, 7, 3) == text  # 40 px apart at the least: all of them
    assert f(vals, text, 0.002, 7, 3) == ["0 s", "", "+30 s", "+1 min", "+2 min"]  # a phone: +10 s would touch "0 s"
    assert f(vals, text, 0.0005, 7, 3) == ["0 s", "", "", "", "+2 min"]  # room is measured from the last label KEPT
    assert f([0, 10], ["ab", "ab"], 1, 2, 6) == ["ab", "ab"]  # exactly the gap apart is room enough
    assert f([0, 20], ["a", "a"], 1, 4, 6) == ["a", "a"] and f([0, 20], ["aaaa", "aaaa"], 1, 4, 6) == ["aaaa", ""]
    assert f([], [], 0.002, 7, 3) == []


@needs_node
def test_tick_labels_on_a_narrow_chart(real_model, cm):
    """A phone's plot area is about 300 px for the 150 s shown: '+10 s' would print over '0 s', so its label is left
    out (the grid line stays). Zoomed in, there is room again."""
    a = cm["answers"][0]
    s = play(real_model, cm, [["zoom", a["t0"] - 5000, a["t0"] + 40_000],
                              ["word", audio_t(real_model, a["t0"] + 20_000)], ["follow"]], plot_px=300)
    assert s[0]["ticktext"][:10] == ["−2 min", "−1 min", "−30 s", "", "0 s", "", "+30 s", "+1 min", "+2 min", "+3 min"]
    assert s[0]["tickvals"][3:7] == [iso(a["t0"] + h * 1000) for h in (-10, 0, 10, 30)]  # the ticks themselves stay
    assert s[1]["ticktext"][2:9] == ["−30 s", "−10 s", "0 s", "+10 s", "+30 s", "+1 min", "+2 min"]
    assert s[3]["ticktext"][3:7] == ["", "0 s", "", "+30 s"]  # back to the whole view: left out again


# ---------------------------------------------------------------- "Zero at": the start, or the answer's first word

def test_zero_is_the_start_of_the_press_conference_by_default(cm):
    """User decision 2026-12-16: a switch, and it opens on the start of the press conference."""
    assert app.ZERO == "start" == cm["zero"] and list(app.ZEROS) == ["start", "answer"]
    assert cm["began_et"] == "2:30:35 PM" == cm["answers"][0]["et"] and cm["zeros"] == app.ZEROS  # one instant
    head = app.side_head_html()
    assert ('<span>Zero at</span><button type="button" data-zero="start" class="on" aria-pressed="true">the start of '
            'the press conference</button><button type="button" data-zero="answer" class="" aria-pressed="false">this '
            'answer&#x27;s first word</button></div><div class="ft1-sub"></div>') in head
    other = app.side_head_html("answer")
    assert 'data-zero="answer" class="on" aria-pressed="true"' in other
    assert 'data-zero="start" class="" aria-pressed="false"' in other


@needs_node
def test_shift_bp():
    """A change measured from one price, seen from another: +100 bp from 99 is 99.99, which is 1 bp under 100."""
    out = run({"shiftBp": [[0, 100, 100], [50, 100, 100], [0, 99, 100], [100, 99, 100], [-25, 101, 100]]})["shiftBp"]
    assert out == [0, 50, -100, -1, 74.75]


@needs_node
def test_zero_at_the_start_on_every_answer(real_model, cm):
    """The page as it opens. For all 18 answers: a line crosses the first word at the table's "so far", and from
    there to each horizon it changes by the table's number (to the rounding: bp from two bases don't add exactly);
    the table itself is the same whichever zero is picked; the price axis fits the lines without keeping zero."""
    steps = []
    for i, a in enumerate(cm["answers"]):
        steps += [["api", "select", [i, False]],
                  ["probe", [iso(a["t0"])] + [iso(a["t0"] + h * 1000) for h in cm["horizons"]]]]
    out = play(real_model, cm, steps, zero=None)
    assert out[0]["state"]["zero"] == "start" and out[0]["zero"] == [["start", "true", True], ["answer", "false", False]]
    worst = n = 0
    for i, a in enumerate(cm["answers"]):
        s, p = out[1 + 2 * i], out[2 + 2 * i]["extra"]
        assert s["sub"] == ("Change since the start of the press conference (2:30:35 PM ET), in basis points. This "
                            f"answer's first word: {a['et']} ET ±1.45 s")
        assert s["x"] == [iso(v) for v in home(cm, i)] and s["shapes"][2]["x1"] == iso(a["t0"] + 1451)  # the same view
        for sym in cm["symbols"]:
            cells, (at0, *later) = cm["moves"][sym][i], p["lines"][sym]
            assert at0 == pytest.approx(cm["so_far"][sym][i], abs=0.0051), (i, sym)
            assert s["rows"][sym]["sf"] == app.signed(cm["so_far"][sym][i])
            assert s["rows"][sym]["hz"] == {str(c["h"]): [c["text"], look(c)] for c in cells}
            for c, y in zip(cells, later, strict=True):
                gap = abs((y - at0) - float(c["text"].strip("()").replace("−", "-")))
                worst, n = max(worst, gap), n + 1
                assert gap <= 0.12, (i, sym, c["h"])
    assert n == 432 and worst > 0
    last, ends = out[1 + 2 * 17], [cm["so_far"][sym][17] for sym in cm["symbols"]]
    assert max(ends) < -10 and last["y"][1] < -5 and last["y"][0] < min(ends)  # the closing remark: all far below zero
    assert out[1]["y"][0] < 0 < out[1]["y"][1]  # the opening statement starts at zero either way


@needs_node
def test_the_zero_switch_on_the_page(real_model, cm):
    m, a = real_model, cm["answers"][12]
    t0, cells = a["t0"], cm["moves"]["TLT"][12]
    se, first = cm["series"]["TLT"], cm["base"]["TLT"][12]
    began = app.standing(se, cm["on_air"][0] - cm["t_ref"])
    at30 = app.standing(se, t0 + 30_000 - cm["t_ref"])
    probe = ["probe", [iso(t0), iso(t0 + 120_000)]]
    steps = [["api", "select", [12, False]], ["name", "TLT"], probe, ["zero", "answer"], probe, ["zero", "answer"],
             ["zero_label"], ["api", "zero", ["middle"]], ["move", t0 + 30_000], ["zero", "start"],
             ["move", t0 + 30_000], ["zoom", t0 + 90_000, t0 + 120_000], ["zero", "answer"], ["zero", "start"],
             ["play", 12], ["zero", "answer"], ["name", "TLT"], ["zoom", t0 + 90_000, t0 + 120_000], ["zero", "start"]]
    s = play(m, cm, steps, zero=None)
    answer_sub = f"Change since its first word ({a['et']} ET ±1.45 s), in basis points"
    # from the start: TLT's ranges sit where its line is, 19.7 bp down, and zero is off the chart
    assert s[2]["state"]["zero"] == "start" and not s[2]["sub"].startswith("Change since its first word")
    for w, c in zip(s[2]["shapes"][3:], cells, strict=True):
        want = [((first * (1 + v / 1e4)) / began - 1) * 1e4 for v in (c["lo"], c["hi"])]
        assert [w["y0"], w["y1"]] == pytest.approx(want, abs=0.0051) and w["visible"] and w["y1"] < -15
    assert s[2]["y"][1] < 0 and s[2]["y"][0] <= min(w["y0"] for w in s[2]["shapes"][3:]) - 0.49
    assert s[3]["extra"]["lines"]["TLT"][0] == pytest.approx(cm["so_far"]["TLT"][12], abs=0.0051)
    # this answer's first word: one redraw, the same answer and stretch, the ranges as the table has them
    assert s[4]["state"] == dict(s[2]["state"], zero="answer") and s[4]["x"] == s[2]["x"]
    assert s[4]["zero"] == [["start", "false", False], ["answer", "true", True]] and s[4]["sub"] == answer_sub
    assert [c["call"] for c in s[4]["calls"]] == ["update"] and s[4]["follow_hidden"] is False
    assert [(w["y0"], w["y1"]) for w in s[4]["shapes"][3:]] == [(c["lo"], c["hi"]) for c in cells]
    assert s[4]["y"][0] < 0 < s[4]["y"][1] and s[5]["extra"]["lines"]["TLT"][0] == 0
    assert {k: dict(r, pt=0) for k, r in s[4]["rows"].items()} == {k: dict(r, pt=0) for k, r in s[2]["rows"].items()}
    assert s[4]["detail"] == s[2]["detail"]  # the table and the card don't depend on the zero
    for v in s[6:9]:  # the button already pressed, the label beside the buttons, a zero that doesn't exist: nothing
        assert v["calls"] == [] and v["state"]["zero"] == "answer"
    # the pointer column reads the lines' heights, so it moves with the zero
    assert s[9]["rows"]["TLT"]["pt"] == app.signed((at30 / first - 1) * 1e4) == s[9]["rows"]["TLT"]["hz"]["30"][0]
    assert s[10]["zero"] == [["start", "true", True], ["answer", "false", False]] and s[10]["x"] == s[2]["x"]
    assert s[11]["rows"]["TLT"]["pt"] == app.signed((at30 / began - 1) * 1e4) != s[9]["rows"]["TLT"]["pt"]
    # a reader's zoom survives the switch; zero stays in view only when the lines are measured from this answer
    zoomed = [t0 + 90_000, t0 + 120_000]
    assert s[12]["state"]["range"] == zoomed and s[12]["y"][1] < 0
    assert s[13]["state"]["range"] == zoomed and s[13]["x"] == [iso(v) for v in zoomed]
    assert s[13]["state"]["follow"] is False and s[13]["y"][1] == 0.5 and s[13]["y"][0] < -5
    assert s[14]["state"]["range"] == zoomed and s[14]["y"] == s[12]["y"]
    # while following: the audio and the following are left alone
    assert s[15]["state"]["follow"] is True and s[15]["audio"]["plays"] == 1
    assert s[16]["state"] == dict(s[15]["state"], zero="answer") and s[16]["audio"] == s[15]["audio"]
    assert s[16]["follow_hidden"] is True
    # no name picked (TLT's +10 s range reaches zero by itself): a stretch where every fund is at least 3 bp down
    assert s[17]["state"]["focus"] is None and s[18]["y"][1] == 0.5 and s[18]["y"][0] < -12  # zero is kept in view
    assert s[19]["state"]["zero"] == "start" and s[19]["y"][1] < -5  # and from the start it is not


# ---------------------------------------------------------------- code review 2026-12-16: what the tests had missed

@needs_node
def test_fmt_bp_rounds_halves_as_python_does():
    """An exact half of the last digit: Python's format goes to the even digit, JavaScript's toFixed goes up."""
    rnd = random.Random(8)
    vals = [k / 4 for k in range(-40, 41)] + [round(rnd.uniform(-60, 60), 6) for _ in range(300)] + [0.05, 0.15, 0.35, -0.45]
    out = run({"fmtBp": [[v] for v in vals]})["fmtBp"]
    assert out == [app.signed(v) for v in vals]
    assert out[vals.index(0.25)] == "+0.2" and out[vals.index(1.25)] == "+1.2" and out[vals.index(-0.75)] == "−0.8"


@needs_node
def test_spaced_labels_work_outwards_from_the_first_word():
    f = lambda *args: run({"spacedLabels": [list(args)]})["spacedLabels"][0]  # noqa: E731
    vals = [-119_000, -59_000, -29_000, -9000, 1000, 11_000, 31_000, 61_000]
    text = ["−2 min", "−1 min", "−30 s", "−10 s", "0 s", "+10 s", "+30 s", "+1 min"]
    assert f(vals, text, 0.004, 7, 3, 4) == text
    # a phone: "0 s" keeps its label and its two neighbours give way, not the other way round
    assert f(vals, text, 0.00175, 7, 3, 4) == ["−2 min", "−1 min", "−30 s", "", "0 s", "", "+30 s", "+1 min"]
    assert f(vals, text, 0.0005, 7, 3, 4) == ["−2 min", "", "", "", "0 s", "", "", ""]
    ab = ["ab"] * 4  # 4 px wide each; room is measured from the last label KEPT, not the last one looked at
    assert f([0, 10, 20, 30], ab, 1, 2, 7, 0) == ["ab", "", "ab", ""] and f([0, 10, 20, 30], ab, 1, 2, 7, 3) == ["", "ab", "", "ab"]
    assert f([0, 10, 20], ["ab", "ab", "ab"], 1, 2, 6, 1) == ["ab", "ab", "ab"]  # exactly the gap apart, both ways
    assert f([0, 10, 20], ["ab", "ab", "ab"], 1, 2, 7, 1) == ["", "ab", ""]
    assert f([0, 14, 28], ["aaaa", "a", "aaaa"], 1, 4, 6, 1) == ["", "a", ""] and f([0, 14, 28], list("aaa"), 1, 4, 6, 1) == list("aaa")  # a wide label needs more room
    assert f([], [], 1, 7, 3, 0) == []


@needs_node
def test_the_pointer_column_keeps_up_with_the_chart(real_model, cm):
    """Review 2026-12-16: the chart can move under a mouse that doesn't. The column is read again after every redraw,
    for the time now under the same pixel."""
    m, ans = real_model, cm["answers"]
    a5, a6 = ans[5], ans[6]

    def at(i, wall, zero):
        out = {}
        for sym in cm["symbols"]:
            se = cm["series"][sym]
            base = cm["base"][sym][i] if zero == "answer" else app.standing(se, cm["on_air"][0] - cm["t_ref"])
            out[sym] = app.signed((app.standing(se, wall - cm["t_ref"]) / base - 1) * 1e4)
        return out
    steps = [["api", "select", [5, False]], ["move", a5["t0"] + 30_000], ["api", "select", [6, False]],
             ["zero", "start"], ["zoom", a6["t0"], a6["t0"] + 75_000], ["word", audio_t(m, ans[9]["t0"] + 2000)],
             ["follow"], ["word", audio_t(m, ans[11]["t0"] + 1000)], ["leave_chart"], ["api", "select", [5, False]],
             ["move", a5["t0"] + 29_600], ["move", a5["t0"] + 29_400], ["move", a5["t0"] - 400]]
    s = play(m, cm, steps)
    pts = lambda v: {k: r["pt"] for k, r in v["rows"].items()}  # noqa: E731
    assert s[2]["pt_head"] == "at +30 s" and pts(s[2]) == at(5, a5["t0"] + 30_000, "answer")
    # the same pixel is 30 s into answer 6 now (the two views are as wide): its numbers, not answer 5's
    assert s[3]["pt_head"] == "at +30 s" and pts(s[3]) == at(6, a6["t0"] + 30_000, "answer") != pts(s[2])
    assert pts(s[3])["TLT"] == s[3]["rows"]["TLT"]["hz"]["30"][0].strip("()")
    assert pts(s[4]) == at(6, a6["t0"] + 30_000, "start") != pts(s[3])  # another zero: the heights move
    assert s[4]["pt_title"] == ("Each line's height at the time under the mouse: its change since the start of the "
                                "press conference")
    assert s[5]["pt_head"] == "at +23 s" and pts(s[5]) == at(6, a6["t0"] + 22_500, "start")  # a zoom: 45 of 150 s in
    assert s[6]["pt_head"] == s[5]["pt_head"]  # a word elsewhere while the reader holds the zoom: nothing moves
    assert s[7]["state"]["i"] == 9 and s[7]["pt_head"] == "at +30 s" and pts(s[7]) == at(9, ans[9]["t0"] + 30_000, "start")
    assert s[8]["state"]["i"] == 11 and pts(s[8]) == at(11, ans[11]["t0"] + 30_000, "start")  # following moved it
    assert s[10]["pt_head"] == "pointer" and set(pts(s[10]).values()) == {"–"}  # no mouse: a redraw invents nothing
    # to the nearest second, and never "-0 s"
    assert [s[k]["pt_head"] for k in (11, 12, 13)] == ["at +30 s", "at +29 s", "at 0 s"]
    # a long answer turns its page under the mouse: the same pixel is two minutes further on
    a0, h0 = ans[0], home(cm, 0)
    t = play(m, cm, [["move", a0["t0"] + 30_000], ["word", audio_t(m, a0["t0"] + 136_000)]])
    turned = t[2]["state"]["range"]
    under = turned[0] + (a0["t0"] + 30_000 - h0[0])
    assert t[1]["pt_head"] == "at +30 s" and turned[0] > h0[0] and t[2]["state"]["i"] == 0
    assert t[2]["pt_head"] == f"at +{round((under - a0['t0']) / 1000)} s" != t[1]["pt_head"]
    assert pts(t[2]) == at(0, under, "answer") != pts(t[1])


@needs_node
@both_zeros
def test_a_chart_that_follows_goes_to_the_opening_before_the_first_word(real_model, cm, zero):
    """Review 2026-12-16: no word is highlighted before the first one, so nothing told a following chart where to go.
    A strip click there (the strip starts 51.5 s before the recording) left it on the reader's old zoom."""
    m, ans = real_model, cm["answers"]
    a10, first = ans[10], m["answers"][0]["t_start"]
    assert cm["view"][0] + 20_000 < ans[0]["t0"] and first > 13
    at = lambda wall: audio_t(m, wall)  # noqa: E731
    steps = [["api", "select", [10, False]], ["zoom", a10["t0"], a10["t0"] + 20_000], ["strip", cm["view"][0] + 20_000],
             ["strip", cm["view"][0] + 30_000], ["word", at(ans[7]["t0"] + 5000)], ["audio", {"currentTime": 3.0}],
             ["word", None], ["word", at(ans[7]["t0"] + 5000)], ["word", None],
             ["zoom", ans[7]["t0"], ans[7]["t0"] + 20_000], ["word", at(ans[7]["t0"] + 6000)],
             ["audio", {"currentTime": 3.0}], ["word", None]]
    s = play_z(zero, m, cm, steps)
    assert (s[2]["state"]["i"], s[2]["state"]["follow"], s[2]["follow_hidden"]) == (10, False, False)
    assert s[3]["state"]["i"] == 0 and s[3]["x"] == [iso(v) for v in home(cm, 0)] and s[3]["selected"] == [0]
    assert (s[3]["state"]["follow"], s[3]["follow_hidden"], s[3]["audio"]["t"]) == (True, True, 0)
    assert s[4]["calls"] == [] and s[4]["audio"]["plays"] == 2  # already there: played from the new spot, not redrawn
    assert s[5]["state"]["i"] == 7
    # the player's own scrubber, back to before the first word: the highlight goes, the chart goes to the opening
    assert s[7]["state"]["cursor"] is None and s[7]["state"]["i"] == 0 and s[7]["x"] == [iso(v) for v in home(cm, 0)]
    # a highlight that merely blinks off mid-recording moves nothing
    assert s[8]["state"]["i"] == 7 and s[9]["state"]["i"] == 7 and s[9]["state"]["cursor"] is None
    assert [c["call"] for c in s[9]["calls"]] == ["relayout"]
    # and a reader who has zoomed is left alone here too (a word first: the highlight has to go for this to run)
    assert s[11]["state"]["cursor"] is not None
    assert s[13]["state"]["cursor"] is None and s[13]["state"]["follow"] is False and s[13]["state"]["i"] == 7
    assert s[13]["state"]["range"] == [ans[7]["t0"], ans[7]["t0"] + 20_000]


@needs_node
@both_zeros
def test_ticking_and_names_keep_the_stretch_shown(real_model, cm, zero):
    """Review 2026-12-16 (a mutant no test caught): a tick or a name redraws the stretch on screen, whether the reader
    zoomed to it or a long answer turned its page to it."""
    m, a5, a0 = real_model, cm["answers"][5], cm["answers"][0]
    zoomed = [a5["t0"] + 10_000, a5["t0"] + 40_000]
    steps = [["api", "select", [5, False]], ["zoom", *zoomed], ["tick", "IEF", False], ["name", "SHY"],
             ["name", "IEF"], ["name", "SHY"], ["follow"], ["word", audio_t(m, a0["t0"] + 136_000)],
             ["tick", "TLT", False], ["name", "HYG"]]
    s = play_z(zero, m, cm, steps)
    for v in s[3:7]:  # unticked, a name picked, a name that ticks its own box, a name unpicked
        assert v["state"]["range"] == zoomed and v["x"] == [iso(t) for t in zoomed], v["state"]
        assert v["state"]["follow"] is False and v["follow_hidden"] is False
        assert v["strip"]["win"] == pytest.approx([sx(cm, zoomed[0]), sx(cm, 30_000) - sx(cm, 0)], abs=0.011)
    page2 = s[8]["state"]["range"]
    assert s[8]["state"]["i"] == 0 and page2[0] > home(cm, 0)[0]  # following: page 2 of the opening statement
    for v in s[9:11]:
        assert v["state"]["range"] == page2 and v["x"] == [iso(t) for t in page2] and v["state"]["follow"] is True


@needs_node
@both_zeros
def test_pointing_at_an_unticked_row_fades_nothing(real_model, cm, zero):
    """Review 2026-12-16 (a mutant no test caught): every row can be pointed at, drawn or not."""
    s = play_z(zero, real_model, cm, [["tick", "TLT", False], ["enter", "TLT"], ["name", "SHY"], ["enter", "TLT"],
                                      ["leave", "TLT"]])
    shown = [d for d in s[2]["data"] if d["visible"]]
    assert len(shown) == 5 and all((d["opacity"], d["width"]) == (1, 2) for d in shown)
    assert [p[2] for p in s[2]["strip"]["paths"]] == [1] * 5 and s[2]["state"]["slots"][0] is None
    for v in s[4:6]:  # a picked name stays the one that stands out while an undrawn row is pointed at
        assert [(d["opacity"], d["width"]) for d in v["data"][1:6]] == [(0.25, 2), (1, 3)] + [(0.25, 2)] * 3


@needs_node
def test_small_things_the_review_found_untested(real_model, cm):
    m, ans = real_model, cm["answers"]
    a5 = ans[5]
    early = m["answers"][5]["t_start"] - 2.0  # 2 s before answer 5's first word: answer 4's time
    s = play(m, cm, [["api", "select", [5, False]], ["zoom", a5["t0"], a5["t0"] + 1000], ["word", early],
                     ["follow"]])
    # the strip's window never gets too thin to see: 1 s of 32 minutes is half a unit
    assert sx(cm, 1000) - sx(cm, 0) < 1 and s[2]["strip"]["win"][1] == 2
    # an answer that was only shown, not played, is not held on to: its lead-in belongs to the answer before
    assert s[3]["state"]["i"] == 5 and s[4]["state"]["i"] == 4 and s[4]["state"]["follow"] is True


def test_the_words_the_review_corrected(real_model, cm):
    """Review 2026-12-16: each of these said something the page doesn't do."""
    foot = app.side_foot_html(real_model, cm, DATE)
    legend = re.search(r'data-legend>(.*?)</div>', foot).group(1)
    # 50 could-be-zero cells are amber (a flag wins) and 46 grey ones are exactly zero: grey is not "could be zero"
    assert "Grey: no change, or small enough that it could be zero given our timing." in legend
    assert "* (amber): read with care." in legend and "for whether it could be zero" in legend
    assert "In brackets: too short to time." in legend and "bars on the chart then show the range" in legend
    key = re.search(r'<div class="ft1-key">(.*?)</div>', foot).group(1)
    assert "Dark band: this answer's first word" in html.unescape(key) and "Dark strip" not in foot
    assert "The time axis counts from this answer's first word." in html.unescape(key)  # it shows no clock times
    assert "its clock times are ET, as aired." in key and "Times are ET" not in key
    assert "The timeline on top is the whole press conference" in key
    helped = html.unescape(app.help_html(real_model))
    # the band is 2.9 s wide and half the lines step inside it: "so far" is the height at its middle
    assert 'a line\'s height at the answer\'s first word (the middle of the dark band) is "so far"' in helped
    assert "crosses the dark strip" not in helped and "The strip on top" not in helped
