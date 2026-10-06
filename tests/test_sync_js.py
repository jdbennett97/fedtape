"""Step 6b: sync.js's pure helpers, run under node and checked against Python's own formatting and data.

uv run pytest tests/test_sync_js.py
The helpers decide what Gate 6b-1 compares: which word is highlighted at a given audio time, the cursor's x value and
the UTC and ET the Now line prints. Each is checked here against app.py (utc_clock, et, xts, patch's price padding) on
every word of the real transcript. Skips when node isn't installed; the browser half of sync.js is checked live with
tools/gate6b_check.js.
"""
import bisect
import json
import random
import re
import shutil
import subprocess
from pathlib import Path

import pytest

import app
import config

NODE = shutil.which("node")
SYNC = Path(app.__file__).with_name("sync.js")
pytestmark = pytest.mark.skipif(NODE is None, reason="node not installed")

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
    r = subprocess.run([NODE, "-e", DRIVER, str(SYNC)], input=json.dumps({"calls": calls, "refs": refs or {}}),
                       capture_output=True, text=True, encoding="utf-8", check=True)
    return json.loads(r.stdout)


@pytest.fixture
def real_model():
    try:
        return app.model(config.DATE)
    except FileNotFoundError as e:
        pytest.skip(f"derived files not built yet: {e}")


def page_words(model):
    """(data-t string, the word's UTC in ns) for every word on the page, in page order."""
    words = app.pd.read_parquet(config.DERIVED / config.DATE / "official_words.parquet")
    shown = re.findall(r'data-t="([^"]+)"', "".join(model["spans"][t] for t in model["turns"].turn))
    firsts = []
    for t in model["turns"].itertuples():
        starts, k = words.loc[words.turn == t.turn, "t_audio_start"].tolist(), 0
        for w in t.text.split():
            n = len(app.align.normalize(w))
            if n:
                firsts.append(model["air0_ns"] + round(starts[k] * app.NS))
                k += n
    assert len(shown) == len(firsts)
    return shown, firsts


def test_cursor_and_now_line_print_each_word_exactly_as_python_does(real_model):
    """Gate 6b-1's 'the displayed cursor UTC equals that word's UTC', for all 4,327 words: sync.js computes
    air_t0_ms + round(data-t * 1000) and prints it; Python prints the word's own time with utc_clock, et and xt."""
    shown, utc_ns = page_words(real_model)
    air_ms, off = real_model["air0_ns"] // 10**6, real_model["offset_ms"]
    ms = [air_ms + round(float(s) * 1000) for s in shown]  # what sync.js does with data-t (Math.round(t * 1000))
    out = run({"utcClock": [[m] for m in ms], "etClock": [[m + off] for m in ms], "isoWall": [[m + off] for m in ms]})
    assert out["utcClock"] == [app.utc_clock(n) for n in utc_ns]
    assert out["etClock"] == [app.et(n) for n in utc_ns]
    # the cursor sits at the ms the Now line prints (utc_clock cuts sub-ms off; xt rounds, so for the few words whose
    # time has a sub-ms part, Python would draw them up to 1 ms later: invisible, a 150 s view is ~600 px wide)
    assert out["isoWall"] == app.xts([n // 10**6 * 10**6 for n in utc_ns], off)
    rounded = app.xts(utc_ns, off)
    assert 0 < sum(a != b for a, b in zip(out["isoWall"], rounded)) < 20


def test_word_at_matches_a_binary_search(real_model):
    shown, _ = page_words(real_model)
    ts = [float(s) for s in shown]
    rng = random.Random(6)
    probes = [-1.0, 0.0, ts[0] - 1e-6, ts[0], ts[-1], ts[-1] + 100]
    probes += [rng.uniform(0, ts[-1] + 5) for _ in range(400)] + [rng.choice(ts) for _ in range(200)]
    calls = []
    for t in probes:
        want = bisect.bisect_right(ts, t) - 1
        for hint in (-1, want - 1, want, want + 1, 0, len(ts) - 1, rng.randrange(len(ts))):
            calls.append(([{"$": "ts"}, t, hint], want))
    out = run({"wordAt": [c for c, _ in calls]}, {"ts": ts})["wordAt"]
    assert out == [w for _, w in calls]
    # the highlight rule Gate 6b-1 checks: data-t <= currentTime < the next word's data-t
    for (args, _), k in zip(calls, out):
        t = args[1]
        assert (k == -1 or ts[k] <= t) and (k + 1 == len(ts) or t < ts[k + 1])


def test_parse_wall_reads_what_plotly_writes():
    cases = {
        "2026-09-16T14:40:05.113": "2026-09-16T14:40:05.113",
        "2026-09-16 14:40:05.1134": "2026-09-16T14:40:05.113",  # Plotly's own range strings: a space, 4 digits
        "2026-09-16 14:40:05.1": "2026-09-16T14:40:05.100",
        "2026-09-16 14:40:05": "2026-09-16T14:40:05.000",
        "2026-09-16 14:40": "2026-09-16T14:40:00.000",
        "2026-09-16": "2026-09-16T00:00:00.000",
    }
    ms = run({"parseWall": [[k] for k in cases]})["parseWall"]
    assert run({"isoWall": [[m] for m in ms]})["isoWall"] == list(cases.values())
    assert run({"parseWall": [["not a date"], [None]]})["parseWall"] == [None, None]  # NaN serialises as null


def test_turn_page():
    r0, r1 = 1_000_000, 1_150_000  # a 150 s answer view
    cases = [
        ((r0, r1, r1 - 200, r1 + 300, True), [r1 + 300 - 15_000, r1 + 300 + 135_000]),  # crossed the edge: turn
        ((r0, r1, r1 - 200, r1 + 300, False), None),  # a seek or a click never turns the page
        ((r0, r1, r1 + 100, r1 + 300, True), None),  # already off-screen (the reader zoomed elsewhere): leave it
        ((r0, r1, r1 - 500, r1 - 200, True), None),  # still inside
        ((r0, r1, None, r1 + 300, True), None),  # no cursor before
        ((r1, r0, r0 - 10, r0 + 10, True), None),  # a backwards range
    ]
    out = run({"turnPage": [list(a) for a, _ in cases]})["turnPage"]
    assert out == [w for _, w in cases]


def test_y_range_after_turning_the_page_matches_python(real_model):
    """The refitted price axis covers every bid and ask over the new view, padded as patch() pads an answer's view:
    computed in the browser from the figure's step lines, checked against the full quote data."""
    for sym, s in real_model["symbols"].items():
        fig, q = s["figure"], app.load_symbol(config.DATE, sym, dict(app.instruments.INSTRUMENTS)[sym])["quotes"]
        ask, bid = (fig["data"][i] for i in app.BAND)
        ts = q.ts_utc_ns.to_numpy()
        lo_air, hi_air = real_model["on_air"]
        rng = random.Random(sym)
        calls, want = [], []
        while len(calls) < 60:
            lo = rng.randrange(lo_air, hi_air) // 10**6 * 10**6
            hi = lo + rng.choice([10, 60, 150, 600]) * app.NS
            near = lambda x: bool(((ts > x - 10**6) & (ts < x + 10**6)).any())  # noqa: E731 (a quote in the edge ms)
            if near(lo) or near(hi):
                continue
            held = app.standing(q, lo, hi)
            y0, y1 = float(held.bid.min()) - app.Y_PAD, float(held.ask.max()) + app.Y_PAD
            if y1 - y0 < app.Y_MIN_SPAN:
                mid = (y0 + y1) / 2
                y0, y1 = mid - app.Y_MIN_SPAN / 2, mid + app.Y_MIN_SPAN / 2
            calls.append([{"$": "ask"}, {"$": "bid"}, app.xt(lo, real_model["offset_ms"]),
                          app.xt(hi, real_model["offset_ms"]), app.Y_PAD, app.Y_MIN_SPAN])
            want.append([round(y0, 4), round(y1, 4)])
        out = run({"yRange": calls}, {"ask": {"x": ask["x"], "y": ask["y"]}, "bid": {"x": bid["x"], "y": bid["y"]}})
        for got, w in zip(out["yRange"], want):
            assert got == pytest.approx(w, abs=1.01e-4), sym


def test_y_range_without_prices_is_none():
    empty = {"x": [], "y": []}
    assert run({"yRange": [[empty, empty, "2026-09-16T14:00:00.000", "2026-09-16T14:01:00.000", 0.015, 0.1]]}) == {
        "yRange": [None]}
