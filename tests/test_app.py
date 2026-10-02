"""Step 6a / Gate 6a: the replay page.

uv run pytest tests/test_app.py -s
Pure tests check what the page shows; User-fixture tests (headless NiceGUI, no browser) check the click flow, the
message sizes and that the page only references local assets. The live checks (real playback timing, the browser's
network list) are in tools/gate6a_check.js.
"""
import ast
import asyncio
import html
import json
import re
import shutil
from html.parser import HTMLParser
from pathlib import Path

import pytest

import app
import bars
import config
import instruments

DATE = config.DATE
SRC = Path(app.__file__).read_text(encoding="utf-8")


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def real_model():
    try:
        return app.model(DATE)
    except FileNotFoundError as e:
        pytest.skip(f"derived files not built yet: {e}")


def row(**kw):
    base = dict(h_s=10, move_c=1.0, move_bp=1.2, move_lo_c=0.5, move_hi_c=1.5, base_mid=81.0, end_mid=81.01,
                crosses_next_turn=False, wide=False, stale=False, below_anchor_resolution=False, reason="")
    return base | kw


class Spans(HTMLParser):
    def __init__(self):
        super().__init__()
        self.t = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "span" and "data-t" in a:
            self.t.append(float(a["data-t"]))


# ---------------------------------------------------------------- what the page shows (pure)

def test_word_spans_cover_every_official_token(real_model):
    words = app.pd.read_parquet(config.DERIVED / DATE / "official_words.parquet")
    p = Spans()
    for t in real_model["turns"].itertuples():
        p.feed(real_model["spans"][t.turn])  # word_spans() already raised if any display word mismatched
    assert len(p.t) <= len(words) and p.t == sorted(p.t)  # document order never goes back in time (Step 6b)
    assert p.t[0] == round(words.t_audio_start.iloc[0], 2)


def test_answers_labels_and_first_word(real_model):
    a = real_model["answers"]
    assert [x["label"] for x in a] == ["Opening statement", *[f"Answer {i}" for i in range(1, 17)], "Closing remark"]
    by_turn = {x["turn"]: x for x in a}
    assert by_turn[31]["label"] == "Answer 10" and by_turn[31]["asker"] == "BRIAN CHEUNG"
    words = app.pd.read_parquet(config.DERIVED / DATE / "official_words.parquet")
    for x in a:
        assert x["t_start"] == words.loc[words.turn == x["turn"], "t_audio_start"].iloc[0]  # seek = moves' t0
    assert [x["turn"] for x in a if x["estimated"]] == [3]  # turn 3's first word is interpolated


def test_x_values_are_new_york_wall_clock(real_model):
    first = real_model["answers"][0]["t0_ns"]
    assert app.xt(first, real_model["offset_ms"]) == "2026-09-16T14:30:35.373"  # 18:30:35.373 UTC, EDT
    assert app.et(first) == "2:30:35 PM" and app.utc_clock(first) == "18:30:35.373"
    assert app.et_offset_ms("2026-12-09") == -5 * 3600 * 1000  # EST


@pytest.mark.parametrize("kw, cls, pills, keys", [
    (dict(), "mv-row", [], []),
    (dict(below_anchor_resolution=True), "mv-row mv-grey", ["too short to time"], ["grey"]),
    (dict(crosses_next_turn=True), "mv-row mv-flag", ["runs into Question 5"], ["cross"]),
    (dict(wide=True), "mv-row mv-flag", ["wide quote"], ["wide"]),
    (dict(stale=True), "mv-row mv-flag", ["stale quote"], ["stale"]),
    (dict(move_lo_c=-0.5), "mv-row", ["could be zero"], ["zero"]),
    (dict(below_anchor_resolution=True, stale=True, crosses_next_turn=True), "mv-row mv-grey",
     ["too short to time", "runs into Question 5", "stale quote"], ["grey", "cross", "stale"]),  # grey wins
    (dict(reason="no valid quote at or before t0"), "mv-row mv-grey", ["no valid quote at or before t0"], ["missing"]),
])
def test_move_view(kw, cls, pills, keys):
    c, p, k = app.move_view(row(**kw), "runs into Question 5", 1.451)
    assert (c, [t for _, t in p], k) == (cls, pills, keys)


def test_flags_on_real_answers(real_model):
    for sym, s in real_model["symbols"].items():
        m = app.pd.read_parquet(config.DERIVED / DATE / f"moves_{sym}.parquet")
        allhtml = "".join(s["cards"].values())
        runs = allhtml.count(">runs into ") + allhtml.count(">after the press conference<")
        assert runs == int(m.crosses_next_turn.sum())
        assert allhtml.count(">wide quote<") == int(m.wide.sum())
        assert allhtml.count(">stale quote<") == int(m.stale.sum())
        assert allhtml.count("mv-grey") == int(m.below_anchor_resolution.sum()) + int((m.reason != "").sum())
        zero = 'pill-grey">could be zero<'  # the flag pill (the direction column says it too)
        assert allhtml.count(zero) == int((~((m.move_lo_c > 0) | (m.move_hi_c < 0))).sum())
        assert allhtml.count('class="mv-row') == len(m)
    if "TLT" in real_model["symbols"]:  # the Sep 16 numbers from Gate 5
        tlt = "".join(real_model["symbols"]["TLT"]["cards"].values())
        assert (tlt.count(">wide quote<"), tlt.count('pill-grey">could be zero<')) == (2, 22)


def test_read_it_as():
    rows = [row(h_s=10, move_c=-1.5, move_bp=-1.8, move_lo_c=-3.0, move_hi_c=-1.0),
            row(h_s=60, move_c=-7.0, move_bp=-8.6, move_lo_c=-8.0, move_hi_c=-7.0),
            row(h_s=120, crosses_next_turn=True)]
    s = app.read_it_as(rows, "TLT", 1.451)
    assert s.startswith("Read it as: 1 min after the first word aired, TLT's midpoint was 7.0 cents (8.6 bp) lower.")
    assert "between −8.0 and −7.0 cents" in s
    assert "would be the same" in app.read_it_as([row(move_lo_c=1.0, move_hi_c=1.0)], "TLT", 1.451)
    assert app.read_it_as([row(crosses_next_turn=True)], "TLT", 1.451) == ""


def test_figure_contract(real_model):
    for sym, s in real_model["symbols"].items():
        fig = s["figure"]
        notes, shapes = fig["layout"]["annotations"], fig["layout"]["shapes"]
        assert notes[0]["text"] == app.CHART_LABEL  # Gate 7 label inside the figure, so exports keep it
        assert shapes[0]["visible"] is False and shapes[0]["yref"] == "paper"  # Step 6b's cursor slot
        assert [tr["type"] for tr in fig["data"]] == ["scattergl"] * 4  # cheap Plotly.relayout for the 6b cursor
        for tr in fig["data"]:
            assert all(isinstance(x, str) for x in tr["x"])  # naive ET strings, never numeric dates
        assert "http" not in json.dumps(fig)
        for p in s["patches"].values():
            for k in p:
                assert re.fullmatch(r"(xaxis|yaxis)\.range|(shapes|annotations)\[(\d+)\]\.[a-z0-9.]+", k), k
                idx = re.search(r"\[(\d+)\]", k)
                if idx:
                    assert int(idx.group(1)) < (app.SLOT_SHAPES if k.startswith("shapes") else app.SLOT_NOTES), k


def test_examples_show_every_state(real_model):
    ex = app.explainer(real_model)
    assert "Examples, not real data" in ex
    for pill in ("wide quote", "stale quote", "runs into Question 5", "too short to time", "could be zero"):
        assert f">{pill}<" in ex, pill


def test_source_rules():
    """No symbol is named in app.py, figures are never resent, and nothing reaches the network."""
    for sym in {*instruments.INSTRUMENTS, *instruments.ABOUT, "SPY"}:
        assert f'"{sym}"' not in SRC and f"'{sym}'" not in SRC, sym
    for banned in ("update_figure", "plotly_", "refreshable", ".update()"):
        assert banned not in SRC, banned
    imported = {n.names[0].name.split(".")[0] for n in ast.walk(ast.parse(SRC)) if isinstance(n, ast.Import)}
    imported |= {n.module.split(".")[0] for n in ast.walk(ast.parse(SRC)) if isinstance(n, ast.ImportFrom) and n.module}
    assert not imported & {"urllib", "requests", "httpx", "socket", "aiohttp"}
    assert "ui.audio(AUDIO_URL)" in SRC  # a URL string: ui.audio(Path) makes a route NiceGUI deletes when a tab closes


def test_stale_moves_file_fails_loudly(tmp_path, monkeypatch, real_model):
    src = config.DERIVED / DATE
    dst = tmp_path / DATE
    dst.mkdir()
    for f in ("turns.parquet", "official_words.parquet", "anchor.json", "bars_TLT.parquet", "trades_TLT_iex.parquet",
              "quotes_TLT_iex.parquet"):
        shutil.copy(src / f, dst / f)
    m = app.pd.read_parquet(src / "moves_TLT.parquet")
    m["t0"] = m["t0"] + app.pd.Timedelta(seconds=2)  # as if built from an older anchor
    m.to_parquet(dst / "moves_TLT.parquet", index=False)
    monkeypatch.setattr(config, "DERIVED", tmp_path)
    with pytest.raises(ValueError, match="re-run `uv run python bars.py`"):
        app.build_model(DATE, {"TLT": "iex_hist"})


# ---------------------------------------------------------------- the click flow (headless NiceGUI)

def record(user):
    sent, inner = [], user.client.outbox._emit

    async def rec(message):
        sent.append(message)
        await inner(message)

    user.client.outbox._emit = rec
    return sent


def click_js(element):
    return [listener.to_dict()["js_handler"] for listener in element._event_listeners.values()
            if listener.type == "click"][0]


@pytest.mark.anyio
async def test_every_answer_seeks_then_plays(user, real_model):
    app.setup(DATE)
    await user.open("/")
    sent = record(user)
    audio = user.find(marker="audio").elements.pop()
    plots = {e.id for sym in real_model["symbols"] for e in user.find(marker=f"plot-{sym}").elements}
    for a in real_model["answers"]:
        for marker in (f"answer-{a['turn']}", f"chip-{a['turn']}"):
            # Gate 6a-1: the click seeks to the answer's first word, then plays, in the browser (the User fixture can't
            # run it; tools/gate6a_check.js times it live), then emit()s to the Python handler for the panels
            js = click_js(user.find(marker=marker).elements.pop())
            seek, play = f"getHtmlElement({audio.id}); a.currentTime = {a['t_start']};", "a.play()"
            assert seek in js and play in js and js.index(seek) < js.index(play) < js.index("emit()"), (marker, js)
        sent.clear()
        user.find(marker=f"answer-{a['turn']}").click()  # runs the Python handler only
        await asyncio.sleep(0.12)  # the outbox loop runs every 0.01 s
        codes = [msg[2]["code"] for msg in sent if msg[1] == "run_javascript"]
        assert not any('"seek"' in c or '"play"' in c for c in codes), "a second seek from the server"
        assert sum("relayout" in c for c in codes) == len(real_model["symbols"])
        for msg in sent:
            assert len(json.dumps(msg[2], default=str)) < 10_000, (a["label"], msg[1])  # no figure resent
            if msg[1] == "update":
                updated = {int(k) for k in msg[2] if str(k).isdigit()}  # element ids (the message also has '_id')
                assert not plots & updated, "a plot element was updated (the figure would be resent)"
        for sym in real_model["symbols"]:
            box = user.find(marker=f"moves-{sym}").elements.pop()
            assert box.content == real_model["symbols"][sym]["cards"][a["turn"]]
    await user.should_see(marker="now")


@pytest.mark.anyio
async def test_rail_chip_also_scrolls_to_the_answer(user, real_model):
    app.setup(DATE)
    await user.open("/")
    sent = record(user)
    user.find(marker="chip-31").click()
    await asyncio.sleep(0.12)
    codes = [msg[2]["code"] for msg in sent if msg[1] == "run_javascript"]
    assert any("scrollIntoView" in c for c in codes)


@pytest.mark.anyio
async def test_page_references_only_local_assets(user, real_model):
    app.setup(DATE)
    page = (await user.http_client.get("/")).text
    urls = set(re.findall(r'''(?:src|href)=["']([^"']+)["']''', page))
    urls |= set(re.findall(r'@import url\("([^"]+)"\)', page))
    imports = re.search(r'<script type="importmap">\s*(\{.*?\})\s*</script>', page, re.S).group(1)
    urls |= set(re.findall(r'"(/[^"]+|https?://[^"]+)"', imports))
    links = {app.IEX_TERMS, app.fed_source(DATE)}  # ordinary <a href> links a reader may click, never fetched
    external = sorted(u for u in urls - links if u.startswith(("http://", "https://", "//")))
    assert not external, external
    for u in sorted(urls):
        if u.startswith("/_nicegui/") and not u.endswith("/"):
            assert (await user.http_client.get(u)).status_code == 200, u
    assert html.escape(app.IEX_LINE) in page or app.IEX_LINE in page  # Gate 7 line on the page
    assert "Not investment advice" in page


@pytest.mark.anyio
async def test_audio_is_served_with_range_requests(user):
    app.setup(DATE)
    wav = config.RAW / DATE / "audio.wav"
    if not wav.exists():
        pytest.skip("no audio.wav")
    r = await user.http_client.get(app.AUDIO_URL, headers={"Range": "bytes=1000000-1000099"})
    assert r.status_code == 206 and r.headers["content-range"] == f"bytes 1000000-1000099/{wav.stat().st_size}"
    with open(wav, "rb") as f:
        f.seek(1000000)
        assert f.read(100) == r.content


@pytest.mark.anyio
async def test_another_instrument_adds_a_panel_with_no_code_change(user, tmp_path, monkeypatch, real_model):
    """Gate 6a-4 in miniature: a symbol with no ABOUT entry, served from copies of TLT's files."""
    src, dst = config.DERIVED / DATE, tmp_path / DATE
    dst.mkdir()
    for f in ("turns.parquet", "official_words.parquet", "anchor.json"):
        shutil.copy(src / f, dst / f)
    for kind in ("bars_{}.parquet", "moves_{}.parquet", "trades_{}_iex.parquet", "quotes_{}_iex.parquet"):
        for s in ("TLT", "ZZZ"):
            shutil.copy(src / kind.format("TLT"), dst / kind.format(s))
    monkeypatch.setattr(config, "DERIVED", tmp_path)
    monkeypatch.setattr(instruments, "INSTRUMENTS", {"TLT": "iex_hist", "ZZZ": "iex_hist"})
    app.model.cache_clear()
    try:
        app.setup(DATE)
        await user.open("/")
        assert len(user.find(marker="plot-ZZZ").elements) == 1 and len(user.find(marker="plot-TLT").elements) == 1
        fig = user.find(marker="plot-ZZZ").elements.pop().figure
        assert fig["layout"]["title"]["text"] == "<b>ZZZ</b>"  # no ABOUT entry: the bare ticker
        assert fig["layout"]["annotations"][0]["text"] == app.CHART_LABEL
        sent = record(user)
        user.find(marker="answer-31").click()
        await asyncio.sleep(0.12)
        assert sum("relayout" in m[2]["code"] for m in sent if m[1] == "run_javascript") == 2
    finally:
        app.model.cache_clear()
