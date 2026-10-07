"""Step 6b: sync.js under node, checked against Python's own formatting and data.

uv run pytest tests/test_sync_js.py
The pure helpers decide what Gate 6b-1 compares: which word is highlighted at a given audio time, the cursor's x value
and the UTC and ET the Now line prints. Each is checked here against app.py (utc_clock, et, xts, patch's price padding)
on every word of the real transcript. The browser half (highlight, cursors, Now line, following, page turns, keys and
scroll events) runs on a fake page, tests/sync_page.js. Skips when node isn't installed; tools/gate6b_check.js is the
live check in a real browser.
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
from conftest import first_token_starts

NODE = shutil.which("node")
SYNC = Path(app.__file__).with_name("sync.js")
PAGE = Path(__file__).with_name("sync_page.js")  # the fake page for sync.js's browser half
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
                       capture_output=True, text=True, encoding="utf-8", check=True, timeout=60)  # a loop that never ends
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
    firsts = [model["air0_ns"] + round(t * app.NS) for t in first_token_starts(model, words)]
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


def test_et_clock_matches_python_at_every_hour():
    """Sep 16 only covers 2:30-3:00 PM, so noon, midnight, AM and one-digit minutes are checked here."""
    off = app.et_offset_ms("2026-09-16")
    base = 1_789_516_800_000  # 2026-09-16T00:00:00Z
    ms = [base + h * 3_600_000 + m * 60_000 + 7_000 for h in range(24) for m in (0, 5, 59)]
    out = run({"etClock": [[x + off] for x in ms], "utcClock": [[x] for x in ms]})
    assert out["etClock"] == [app.et(x * 10**6) for x in ms]
    assert out["utcClock"] == [app.utc_clock(x * 10**6) for x in ms]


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
        ((r0, r1, r1 - 200, r1, True), None),  # exactly on the edge: still in view
        ((r0, r1, r1, r1 + 300, True), [r1 + 300 - 15_000, r1 + 300 + 135_000]),  # from the edge to past it: turn
    ]
    out = run({"turnPage": [list(a) for a, _ in cases]})["turnPage"]
    assert out == [w for _, w in cases]


def test_is_playback():
    """Playback, not a seek: the audio clock moved forward by at most 2 s since the previous tick, with no seek under
    way. A long pause between words is still playback (the clock moves a frame at a time through it)."""
    cases = [
        ((10.0, 10.016, False), True), ((10.0, 12.0, False), True), ((10.0, 12.01, False), False),  # 2 s at most
        ((10.0, 9.9, False), False),  # backwards: a seek
        ((10.0, 10.016, True), False),  # media.seeking is set the moment currentTime is, before the 'seeking' event
        ((None, 10.0, False), False),  # the first tick after load or a seek
        ((10.0, 10.0, False), True),  # paused or stalled
    ]
    assert run({"isPlayback": [list(a) for a, _ in cases]})["isPlayback"] == [w for _, w in cases]


def test_upper_bound_and_y_range_at_exact_quote_times():
    xs = ["2026-09-16T14:00:00.000", "2026-09-16T14:00:01.000", "2026-09-16T14:00:01.000", "2026-09-16T14:00:02.000"]
    probes = ["2026-09-16T13:59:59.999", xs[0], xs[1], xs[3], "2026-09-16T14:00:03.000"]
    assert run({"upperBound": [[xs, p] for p in probes]})["upperBound"] == [0, 1, 3, 4, 4]
    # a view starting exactly at a quote change uses the quote standing then (the last of two in that ms), not the one
    # before; one ending exactly at the last change includes it
    ask = {"x": xs, "y": [81.10, 81.05, 81.06, 81.20]}
    bid = {"x": xs, "y": [80.50, 81.00, 81.01, 81.15]}
    out = run({"yRange": [[ask, bid, xs[1], xs[3], 0.015, 0.1], [ask, bid, xs[1], xs[2], 0.015, 0.1]]})["yRange"]
    assert out == [[80.995, 81.215], [80.985, 81.085]]


def test_page_turn_refits_the_price_axis_exactly_as_an_answer_view_does():
    """yRange over the chart's step lines equals app.patch's y range over the same view, to the last digit."""
    t0, off = 1_789_583_421_913 * 10**6, -14_400_000
    q = app.pd.DataFrame({"ts_utc_ns": [t0 - 20 * app.NS, t0 + 10 * app.NS, t0 + 30 * app.NS, t0 + 140 * app.NS],
                          "bid": [80.90, 81.00, 80.95, 79.0], "ask": [81.00, 81.10, 81.03, 79.5]})
    p = app.patch([], {"t0_ns": t0, "end_ns": t0 + 30 * app.NS}, {"quotes": q}, off, 1.451, [], 0)
    bx, by = app.steps(q.ts_utc_ns, q.bid, off)
    ax, ay = app.steps(q.ts_utc_ns, q.ask, off)
    x0, x1 = p["xaxis.range"]
    got = run({"yRange": [[{"x": ax, "y": ay}, {"x": bx, "y": by}, x0, x1, app.Y_PAD, app.Y_MIN_SPAN]]})["yRange"][0]
    assert got == p["yaxis.range"] == [80.885, 81.115]  # the quote after the view (t0 + 140 s) is left out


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


# ---------------------------------------------------------------- the browser half, on a fake page (sync_page.js)

AIR_MS, OFF, U = 1_789_583_421_913, app.et_offset_ms(config.DATE), 1.451
# 40 words half a second apart, a 3 s pause after word 29, and "1.001", whose float * 1000 is 1000.999..., so a floor
# would print it 1 ms early
TS = ["0.500", "1.001"] + [f"{1.5 + 0.5 * i:.3f}" for i in range(28)] + [f"{18.0 + 0.5 * i:.3f}" for i in range(10)]
LABELS = ["Opening statement"] * 10 + ["Question 1 · JANE DOE"] * 10 + ["Answer 1"] * 20
J, GAP, FAR = 24, 29, 34  # the page turns between words J and J + 1; GAP + 1 follows a 3 s pause; FAR is 7.5 s after J
PAGE_FT = {"air_t0_ms": AIR_MS, "et_offset_ms": OFF, "u_text": f"±{U:.2f} s", "audio": 5, "now": 6,
           "plots": {"TLT": 7, "IEF": 8}, "band": list(app.BAND), "y_pad": app.Y_PAD, "y_min": app.Y_MIN_SPAN,
           "narrow": app.NARROW}


def word_utc_ns(k):
    return (AIR_MS + round(float(TS[k]) * 1000)) * 10**6


def word_wall_ms(k):
    return AIR_MS + round(float(TS[k]) * 1000) + OFF


def iso(wall_ms):
    return app.xts([(wall_ms - OFF) * 10**6], OFF)[0]


RANGE = (word_wall_ms(0) - 1000, word_wall_ms(J) + 250)  # its right edge falls between words J and J + 1
GAP_RANGE = (word_wall_ms(GAP) + 1500 - 150_000, word_wall_ms(GAP) + 1500)  # its right edge falls inside the pause


@pytest.fixture(scope="module")
def page():
    assert float(TS[GAP + 1]) - float(TS[GAP]) == 3.0
    band = [{"x": [iso(word_wall_ms(0) - 5000)], "y": [81.01]}, {"x": [iso(word_wall_ms(0) - 5000)], "y": [81.0]}]
    stdin = {"ft": PAGE_FT, "words": [{"t": t, "label": lab} for t, lab in zip(TS, LABELS)],
             "range": [iso(r) for r in RANGE], "gap_range": [iso(r) for r in GAP_RANGE], "band": band,
             "j": J, "gap": GAP, "far": FAR}
    r = subprocess.run([NODE, str(PAGE), str(SYNC)], input=json.dumps(stdin),
                       capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def turned_page(wall_ms, rng):
    lead = (rng[1] - rng[0]) / 10
    return [iso(wall_ms - lead), iso(wall_ms - lead + (rng[1] - rng[0]))]


def test_page_load_hides_the_cursors_and_empties_the_now_line(page):
    assert page["load"]["now"] == "Now: —"
    assert page["load"]["last"] == [{"shapes[0].visible": False}] * 2  # shapes[0] only: never annotations[0]


def test_page_every_paused_seek_shows_that_word(page):
    """Gate 6b-1 on the fake page: the highlight, the Now line and both cursors for every word, and never a page turn."""
    for k, s in enumerate(page["seeks"]):
        assert s["lit"] == [k], k
        assert s["now"] == (f"Now: {LABELS[k]} · {app.et(word_utc_ns(k))} ET ±1.45 s · "
                            f"{app.utc_clock(word_utc_ns(k))} UTC"), k
        assert s["x"] == [iso(word_wall_ms(k))] * 2 and s["visible"] == [True, True], k
        assert not s["turned"], k


def test_page_a_seek_a_hair_short_of_a_word_still_lights_it(page):
    s = page["slack"]
    assert s["half_ms_short"] == [s["first"]] and s["three_ms_short"] == [s["first"] - 1]


def test_page_playback_turns_the_page_and_the_loop_stops_on_pause(page):
    want = turned_page(word_wall_ms(J + 1), RANGE)
    assert page["turn"]["ranges"] == [want, want]
    assert page["turn"]["y"] == [[80.955, 81.055]] * 2  # refitted from the bid/ask lines, padded as app.patch pads
    assert page["loop_stops"] == 0


def test_page_turns_when_the_edge_falls_in_a_pause_between_words(page):
    """Review finding 2026-10-06: judged by the gap between word starts, a 3 s pause looked like a seek, the page
    didn't turn, and the cursor stayed off the chart for good."""
    want = turned_page(word_wall_ms(GAP + 1), GAP_RANGE)
    assert page["gap_turn"]["ranges"] == [want, want]
    assert page["gap_turn"]["cursor"] == [iso(word_wall_ms(GAP + 1))] * 2


def test_page_seeks_and_jumps_never_turn_the_page(page):
    assert page["no_turn_on_seek"] == {"paused_seek": False, "frame_before_seeking_event": False}
    assert page["no_turn_on_jump"] is False


def test_page_follow_and_the_button(page):
    f = page["follow"]
    third = round(FAR * 20 - 200 / 3)  # the word a third of the way down the column (20 px lines, 200 px tall)
    assert f["scrolled_to"] == [third] and f["following_after_own_scroll"] is True
    assert f["after_wheel"] == {"following": False, "pill_hidden": False, "arrow": "↓ Back to the current word"}
    assert f["arrow_when_above"] == "↑ Back to the current word"  # the reader scrolled past it
    assert f["arrow_after_word_moves"] == "↓ Back to the current word"  # playback carried the word back below
    assert f["scrolled_after_wheel"] == 0 and f["paused_pill_hidden"] is True and f["following_after_seek"] is True
    assert page["seek_aligns_card"] == [20 * 20 - 30]  # Answer 1's card top (30 px above its first word) at the top
    assert page["button"] == {"following": True, "pill_hidden": True, "scrolls": 2}  # it scrolled back to the word


def test_page_only_keys_that_scroll_the_transcript_stop_following(page):
    """Review findings 2026-10-06: arrows after clicking 'Play answer' scroll the transcript (Quasar leaves focus on
    the button) and must stop following; keys that scroll the charts, Space on a button and Ctrl+keys must not."""
    assert page["keys"] == {
        "arrow_on_play_button": False, "pagedown_on_word": False, "space_on_play_button": True,
        "arrow_in_charts": True, "ctrl_arrow_on_word": True, "letter_on_word": True,
        "body_after_press_in_column": False, "body_after_press_in_charts": True,
    }
    assert page["press"] == {"scrollbar": False, "padding": True, "word": True}


def test_page_stacked_layout_never_follows(page):
    assert page["narrow"] == {"scrolls": 0, "following": True, "pill_hidden": True}


def test_page_backstops(page):
    assert page["timeupdate"] == [10]  # no animation frames (a hidden tab): timeupdate still moves the highlight
    assert page["late_chart"] == {"before": 0, "x": iso(word_wall_ms(5))}  # a chart drawn late still gets its cursor


def test_page_any_other_scroll_of_the_transcript_is_the_readers(page):
    """Code review 2026-10-06: Tab to a button further down, find in page or middle-click autoscroll move the column
    with no wheel, touch or scroll key, and following used to pull it straight back. A scroll the page isn't making
    itself now stops following; its own follow scroll, a chip click's scrollIntoView after a seek, and a resize don't."""
    assert page["scroll_events"] == {
        "later_with_no_input": False, "during_own_follow_scroll": True, "own_scroll_landing_late": True,
        "just_after_a_seek": True,
        "well_after_a_seek": False, "just_after_a_resize": True, "button_shown": True,
    }


def test_page_a_word_outside_any_turn_doesnt_stop_the_sync(page):
    k = len(TS) - 1
    assert page["orphan"] == {"lit": [k], "now": f"Now: {app.et(word_utc_ns(k))} ET ±1.45 s · "
                                                 f"{app.utc_clock(word_utc_ns(k))} UTC"}
