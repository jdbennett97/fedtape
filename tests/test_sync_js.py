"""Step 6b: sync.js under node, checked against Python's own formatting and data.

uv run pytest tests/test_sync_js.py
The pure helpers decide what Gate 6b-1 compares: which word is highlighted at a given audio time, and the UTC and ET the
Now line prints. Each is checked here against Python's own (utc_clock, app.et) on every word of the real transcript.
The browser half (highlight, Now line, the word hook the chart listens to, following, keys and scroll events) runs on a
fake page, tests/sync_page.js; tests/test_onechart.py runs it together with the chart's script. Skips when node isn't
installed; tools/gate6b_check.js is the live check in a real browser.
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
from conftest import first_token_starts, utc_clock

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


def test_now_line_prints_each_word_exactly_as_python_does(real_model):
    """Gate 6b-1's 'the displayed cursor UTC equals that word's UTC', for all 4,327 words: sync.js computes
    air_t0_ms + round(data-t * 1000) and prints it; Python prints the word's own time with utc_clock and app.et. The
    same number, in wall-clock ms, is what the hook hands the chart for its cursor."""
    shown, utc_ns = page_words(real_model)
    air_ms, off = real_model["air0_ns"] // 10**6, real_model["offset_ms"]
    ms = [air_ms + round(float(s) * 1000) for s in shown]  # what sync.js does with data-t (Math.round(t * 1000))
    out = run({"utcClock": [[m] for m in ms], "etClock": [[m + off] for m in ms]})
    assert out["utcClock"] == [utc_clock(n) for n in utc_ns]
    assert out["etClock"] == [app.et(n) for n in utc_ns]
    # the cursor sits at the ms the Now line prints (utc_clock cuts sub-ms off; app.wall rounds, so for the few words
    # whose time has a sub-ms part, Python would draw them up to 1 ms later: invisible, a 150 s view is ~600 px wide)
    walls = [m + off for m in ms]
    assert walls == [app.wall(n // 10**6 * 10**6, off) for n in utc_ns]
    assert 0 < sum(a != app.wall(n, off) for a, n in zip(walls, utc_ns)) < 20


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
    assert out["utcClock"] == [utc_clock(x * 10**6) for x in ms]


# ---------------------------------------------------------------- the browser half, on a fake page (sync_page.js)

AIR_MS, OFF, U = 1_789_583_421_913, app.et_offset_ms(config.DATE), 1.451
# 40 words half a second apart, a 3 s pause after word 29, and "1.001", whose float * 1000 is 1000.999..., so a floor
# would print it 1 ms early
TS = ["0.500", "1.001"] + [f"{1.5 + 0.5 * i:.3f}" for i in range(28)] + [f"{18.0 + 0.5 * i:.3f}" for i in range(10)]
LABELS = ["Opening statement"] * 10 + ["Question 1 · JANE DOE"] * 10 + ["Answer 1"] * 20
FAR = 34  # a word far below the column's view (10 lines) from the top
PAGE_FT = {"air_t0_ms": AIR_MS, "et_offset_ms": OFF, "u_text": f"±{U:.2f} s", "audio": 5, "now": 6, "narrow": app.NARROW}


def word_utc_ns(k):
    return (AIR_MS + round(float(TS[k]) * 1000)) * 10**6


def now_line(k):
    return f"Now: {LABELS[k]} · {app.et(word_utc_ns(k))} ET ±1.45 s · {utc_clock(word_utc_ns(k))} UTC"


def announced(k):
    """What the word hook sends for word k: its wall-clock ms, as the chart's axis has it, and its turn's name."""
    return {"wall": app.wall(word_utc_ns(k), OFF), "label": LABELS[k]}


@pytest.fixture(scope="module")
def page():
    stdin = {"ft": PAGE_FT, "words": [{"t": t, "label": lab} for t, lab in zip(TS, LABELS)], "far": FAR}
    r = subprocess.run([NODE, str(PAGE), str(SYNC)], input=json.dumps(stdin),
                       capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_page_load_shows_no_word_and_announces_none(page):
    assert page["load"] == {"now": "Now: —", "lit": [], "events": [], "word": None}


def test_page_every_paused_seek_shows_that_word(page):
    """Gate 6b-1 on the fake page: the highlight, the Now line and what the chart is told, for every word. One event per
    seek, sent once the highlight and the Now line are already there, and FT_sync.word() says the same thing."""
    for k, s in enumerate(page["seeks"]):
        assert s["lit"] == [k] and s["now"] == now_line(k), k
        assert s["events"] == [{"detail": announced(k), "word": announced(k), "lit": [k], "now": now_line(k)}], k


def test_page_a_seek_a_hair_short_of_a_word_still_lights_it(page):
    s = page["slack"]
    assert s["half_ms_short"] == [s["first"]] and s["three_ms_short"] == [s["first"] - 1]


def test_page_the_hook_announces_each_change_of_word_once(page):
    """Step 9: the chart moves on these events alone, so each change is announced once, the change to no word too."""
    h = page["hook"]
    assert h["within"] == 1  # two seeks, a timeupdate, a frame and a pause, all inside one word: its one event
    none = {"detail": None, "word": None, "lit": [], "now": "Now: —"}
    assert h["before"] == {"events": [none], "lit": [], "now": "Now: —"}  # back before the first word
    assert h["still"] == 0  # and still before it
    assert h["played"] == [0, 1, 2, 3]  # three frames in each of four words


def test_page_the_loop_stops_on_pause(page):
    assert page["loop"] == {"playing": 1, "paused": 0}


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
    """Review findings 2026-10-06: arrows after clicking an answer's play button scroll the transcript (the focus
    stays on the button) and must stop following; keys that scroll the chart's column, Space on a button and Ctrl+keys
    must not."""
    assert page["keys"] == {
        "arrow_on_play_button": False, "pagedown_on_word": False, "space_on_play_button": True,
        "arrow_beside_it": True, "ctrl_arrow_on_word": True, "letter_on_word": True,
        "body_after_press_in_column": False, "body_after_press_beside_it": True,
    }
    assert page["press"] == {"scrollbar": False, "padding": True, "word": True}


def test_page_stacked_layout_never_follows(page):
    assert page["narrow"] == {"scrolls": 0, "following": True, "pill_hidden": True}


def test_page_backstop(page):
    assert page["timeupdate"] == [10]  # no animation frames (a hidden tab): timeupdate still moves the highlight


def test_page_any_other_scroll_of_the_transcript_is_the_readers(page):
    """Code review 2026-10-06: Tab to a button further down, find in page or middle-click autoscroll move the column
    with no wheel, touch or scroll key, and following used to pull it straight back. A scroll the page isn't making
    itself now stops following; its own follow scroll, one just after a seek, and a resize don't."""
    assert page["scroll_events"] == {
        "later_with_no_input": False, "during_own_follow_scroll": True, "own_scroll_landing_late": True,
        "just_after_a_seek": True,
        "well_after_a_seek": False, "just_after_a_resize": True, "button_shown": True,
    }


def test_page_a_word_outside_any_turn_doesnt_stop_the_sync(page):
    k = len(TS) - 1
    assert page["orphan"] == {"lit": [k], "now": f"Now: {app.et(word_utc_ns(k))} ET ±1.45 s · "
                                                 f"{utc_clock(word_utc_ns(k))} UTC"}
