"""Step 6a / Gate 6a: the replay page.

uv run pytest tests/test_app.py -s
Pure tests check what the page shows (the chart and its table have their own: tests/test_onechart.py); User-fixture
tests (headless NiceGUI, no browser) check that the page only references local assets and serves the audio in parts.
The live checks (real playback timing, the browser's network list) are in tools/gate6a_check.js.
"""
import ast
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
from conftest import first_token_starts, utc_clock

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
    air0 = real_model["air0_ns"]
    firsts = first_token_starts(real_model, words)
    assert p.t == [app.word_ms(air0, s) / 1000 for s in firsts]
    assert p.t == sorted(p.t)  # document order never goes back in time: sync.js binary-searches it
    assert 'data-t="24.860"' in real_model["spans"][0]  # '3-3/4' (two tokens) starts at its first token


def test_data_t_gives_each_word_its_utc_to_the_ms(real_model):
    """Gate 6b-1: the cursor's UTC is window.FT.air_t0_ms + data-t * 1000, which must print exactly as utc_clock prints
    the word's own time (air_t0 + its first token's audio start), for every word on the page."""
    words = app.pd.read_parquet(config.DERIVED / DATE / "official_words.parquet")
    air0 = real_model["air0_ns"]
    shown = re.findall(r'data-t="([^"]+)"', "".join(real_model["spans"].values()))
    firsts = first_token_starts(real_model, words)
    assert len(shown) == len(firsts) == 4327
    for s, t in zip(shown, firsts):
        assert re.fullmatch(r"\d+\.\d{3}", s), s  # 3 decimals (user decision 2026-10-06)
        utc_ms = air0 // 10**6 + round(float(s) * 1000)
        assert utc_clock(utc_ms * 10**6) == utc_clock(air0 + round(t * app.NS)), (s, t)
        assert float(s) <= t + 1e-9  # never after the word's own start
    first = {a["turn"]: a for a in real_model["answers"]}
    for turn, a in first.items():  # so a click that seeks to an answer's first word highlights that word
        assert float(re.search(r'data-t="([^"]+)"', real_model["spans"][turn]).group(1)) <= a["t_start"]
    off_grid = sum(abs(round(t, 2) - t) > 1e-9 for t in firsts)
    assert off_grid > 0  # why 2 decimals weren't enough: these words printed 1-5 ms off their UTC


def test_and_list():
    assert app.and_list([]) == "" and app.and_list(["TLT"]) == "TLT"
    assert app.and_list(["TLT", "IEF"]) == "TLT and IEF"
    assert app.and_list(["TLT", "IEF", "SHY", "TIP"]) == "TLT, IEF, SHY and TIP"


def test_word_ms_is_the_utc_ms_minus_the_anchor_ms():
    for air0 in (1_789_583_421_913_000_000, 1_789_583_421_913_999_999, 1_789_583_421_913_000_001):
        for t in (0.0, 13.46, 13.4599999, 593.1236, 1749.0005):
            utc = air0 + round(t * app.NS)
            assert air0 // 10**6 + app.word_ms(air0, t) == utc // 10**6
            if air0 % 10**6 == 0:
                assert app.word_ms(air0, t) / 1000 <= t


def test_word_spans_use_the_anchor_sub_ms():
    """Sep 16's anchor is a whole ms, so the real-data tests can't tell whether word_spans uses the anchor's sub-ms
    part. Here it decides the ms: 0.999999 ms of anchor + 0.0005 ms of word cross into the next ms."""
    turns = app.pd.DataFrame({"turn": [0], "speaker": ["X"], "role": ["chair"], "text": ["Hello"]})
    words = app.pd.DataFrame({"turn": [0], "word": ["hello"], "t_audio_start": [1.0000005]})
    assert 'data-t="1.001"' in app.word_spans(turns, words, 10**18 + 999_999)[0]
    assert 'data-t="1.000"' in app.word_spans(turns, words, 10**18)[0]


def test_build_model_spans_use_its_own_anchor(monkeypatch, real_model):
    """build_model hands word_spans the anchor it uses for everything else, sub-ms part included: shifted by 0.999999
    ms, every word still prints its own UTC (the words with sub-ms starts move to the next ms)."""
    shifted = bars.anchor_ns
    monkeypatch.setattr(bars, "anchor_ns", lambda air_t0: shifted(air_t0) + 999_999)
    m = app.build_model(DATE, {})
    words = app.pd.read_parquet(config.DERIVED / DATE / "official_words.parquet")
    shown = re.findall(r'data-t="([^"]+)"', "".join(m["spans"][t] for t in m["turns"].turn))
    firsts = first_token_starts(m, words)
    assert m["air0_ns"] % 10**6 == 999_999 and len(shown) == len(firsts)
    for s, t in zip(shown, firsts):
        assert utc_clock((m["air0_ns"] // 10**6 + round(float(s) * 1000)) * 10**6) == utc_clock(
            m["air0_ns"] + round(t * app.NS)), (s, t)
    moved = sum(s != r for s, r in zip(shown, re.findall(r'data-t="([^"]+)"', "".join(
        real_model["spans"][t] for t in real_model["turns"].turn))))
    assert moved > 0  # the case the shift exercises


def test_a_reporter_who_asks_nothing_gets_just_their_name():
    """Alice thanks the Chair after her answer, before the moderator calls Bob: the Now line must not credit her with
    Bob's question (review finding, 2026-10-06)."""
    turns = app.pd.DataFrame({
        "turn": range(8), "role": ["chair", "reporter", "chair", "reporter", "moderator", "reporter", "chair", "chair"],
        "speaker": ["CHAIR", "ALICE", "CHAIR", "ALICE", "MOD", "BOB", "CHAIR", "CHAIR"],
        "text": ["Good day.", "A question?", "An answer.", "Thank you.", "Bob.", "Another question?",
                 " ".join(["word"] * 30), "Thank you."]})
    rows = [(t.turn, t.role, w, i) for t in turns.itertuples() for i, w in enumerate(t.text.split())]
    words = app.pd.DataFrame({"turn": [r[0] for r in rows], "role": [r[1] for r in rows], "word": [r[2] for r in rows],
                              "t_audio_start": [r[0] * 100.0 + r[3] for r in rows],
                              "t_audio_end": [r[0] * 100.0 + r[3] + 0.5 for r in rows], "method": "matched"})
    answers = app.answer_rows(turns, words, 0.0)
    assert [a["asker"] for a in answers if a["kind"] == "answer"] == ["ALICE", "BOB"]
    labels = app.now_labels(turns, answers)
    assert labels[1] == "Question 1 · ALICE" and labels[5] == "Question 2 · BOB"
    assert labels[3] == "ALICE" and labels[4] == "Moderator"  # not "Question 2 · ALICE"


def test_transcript_text_is_escaped():
    turns = app.pd.DataFrame({"turn": [0], "speaker": ["X"], "role": ["chair"], "text": ["Hello <script>x</script> & co"]})
    words = app.pd.DataFrame({"turn": [0] * 5, "word": ["hello", "script", "x", "script", "co"],
                              "t_audio_start": [1.0, 2.0, 2.1, 2.2, 3.0]})
    out = app.word_spans(turns, words, 0)[0]
    assert "<script>" not in out and "&lt;script&gt;x&lt;/script&gt;" in out and ">&amp;<" in out


def test_now_labels(real_model):
    labels = real_model["now_labels"]
    assert set(labels) == set(real_model["turns"].turn)
    assert labels[0] == "Opening statement" and labels[9] == "Answer 3" and labels[53] == "Closing remark"
    assert labels[8] == "Question 3 · EDWARD LAWRENCE" and labels[7] == "Moderator"
    assert labels[52] == "JENNIFER SCHONBERGER"  # her thank-you after Answer 16 belongs to no question


def test_now_attr_escapes_names():
    p, attr = NowSpans(), app.now_attr('Question 2 · O"BRIEN & <CO>')
    p.feed(f'<div {attr}><span class="w" data-t="1.000">x</span></div>')
    assert p.labels == {'Question 2 · O"BRIEN & <CO>'} and p.inside == 1  # read back exactly, nothing broken out


def test_answers_labels_and_first_word(real_model):
    a = real_model["answers"]
    assert [x["label"] for x in a] == ["Opening statement", *[f"Answer {i}" for i in range(1, 17)], "Closing remark"]
    assert a[-1]["chip"] == "Close"  # Sep 16 turn 53: "Thank you."
    by_turn = {x["turn"]: x for x in a}
    assert by_turn[31]["label"] == "Answer 10" and by_turn[31]["asker"] == "BRIAN CHEUNG"
    words = app.pd.read_parquet(config.DERIVED / DATE / "official_words.parquet")
    for x in a:
        assert x["t_start"] == words.loc[words.turn == x["turn"], "t_audio_start"].iloc[0]  # seek = moves' t0
    assert [x["turn"] for x in a if x["estimated"]] == [3]  # turn 3's first word is interpolated


def test_a_press_conference_can_end_on_an_answer():
    """Only a short last chair turn is a closing remark; a long one is the answer to the last question."""
    def words_for(turns):
        rows = [(t.turn, t.role, w, i) for t in turns.itertuples() for i, w in enumerate(t.text.split())]
        return app.pd.DataFrame({"turn": [r[0] for r in rows], "role": [r[1] for r in rows], "word": [r[2] for r in rows],
                                 "t_audio_start": [r[0] * 100.0 + r[3] for r in rows],
                                 "t_audio_end": [r[0] * 100.0 + r[3] + 0.5 for r in rows], "method": "matched"})

    def turns_ending(last_text):
        return app.pd.DataFrame({"turn": [0, 1, 2, 3, 4], "speaker": ["CHAIR", "R", "CHAIR", "R", "CHAIR"],
                                 "role": ["chair", "reporter", "chair", "reporter", "chair"],
                                 "text": ["Good day.", "A question?", "An answer.", "Another question?", last_text]})

    short, long_ = turns_ending("Thank you."), turns_ending(" ".join(["word"] * (app.CLOSING_MAX_WORDS + 1)))
    assert [a["label"] for a in app.answer_rows(short, words_for(short), 0.0)] == [
        "Opening statement", "Answer 1", "Closing remark"]
    rows = app.answer_rows(long_, words_for(long_), 0.0)
    assert [a["label"] for a in rows] == ["Opening statement", "Answer 1", "Answer 2"] and rows[-1]["asker"] == "R"
    assert app.turn_labels(long_, rows)[3] == "Question 2"


def test_x_values_are_new_york_wall_clock(real_model):
    first = real_model["answers"][0]["t0_ns"]
    assert app.iso(app.wall(first, real_model["offset_ms"])) == "2026-09-16T14:30:35.373"  # 18:30:35.373 UTC, EDT
    assert app.et(first) == "2:30:35 PM" and utc_clock(first) == "18:30:35.373"
    assert app.et_offset_ms("2026-12-09") == -5 * 3600 * 1000  # EST
    # integer rounding: through float64 this instant becomes ...35.374 (it can't hold ns since the epoch exactly)
    ns = [1_789_583_435_373_499_999, 1_789_583_435_373_500_000]
    want = ["2026-09-16T18:30:35.373", "2026-09-16T18:30:35.374"]
    assert [app.iso(app.wall(t, 0)) for t in ns] == want
    assert [app.iso(v) for v in app.wall(app.np.array(ns), 0).tolist()] == want  # a whole column at once, the same


@pytest.mark.parametrize("kw, cls, pills, keys", [
    (dict(), "mv-row", [], []),
    (dict(below_anchor_resolution=True), "mv-row mv-grey", ["too short to time"], ["grey"]),
    (dict(crosses_next_turn=True), "mv-row mv-flag", ["runs into Question 5"], ["cross"]),
    (dict(wide=True), "mv-row mv-flag", ["wide quote"], ["wide"]),
    (dict(stale=True), "mv-row mv-flag", ["stale quote"], ["stale"]),
    (dict(stale=True, quiet=True), "mv-row", ["quote unchanged over 5 s"], ["quiet"]),  # a note: no amber border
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
        quiet = m.stale & m.base_quote_valid & m.end_quote_valid & app.bars.READERS["iex_hist"].gapless(DATE)
        assert allhtml.count(">quote unchanged over 5 s<") == int(quiet.sum())
        assert allhtml.count(">stale quote<") == int((m.stale & ~quiet).sum())
        assert allhtml.count("mv-grey") == int(m.below_anchor_resolution.sum()) + int((m.reason != "").sum())
        zero = 'pill-grey">could be zero<'  # the flag pill (the direction column says it too)
        exact_zero = (m.move_lo_c == 0) & (m.move_hi_c == 0)
        assert allhtml.count(zero) == int(((m.move_lo_c <= 0) & (m.move_hi_c >= 0) & ~exact_zero).sum())
        assert allhtml.count('class="mv-dir">no change<') == int(exact_zero.sum())
        assert allhtml.count('class="mv-row') == len(m)
    if "TLT" in real_model["symbols"]:  # the Sep 16 numbers from Gate 5
        tlt = "".join(real_model["symbols"]["TLT"]["cards"].values())
        assert (tlt.count(">wide quote<"), tlt.count('pill-grey">could be zero<'), tlt.count(">no change<")) == (2, 20, 2)


def test_runs_into_names_the_turn_that_follows(real_model):
    cards = real_model["symbols"]["TLT"]["cards"]
    assert ">runs into Question 8<" in cards[22] and ">runs into Answer 7<" not in cards[22]  # +30 s ends in the pause
    assert ">runs into Answer 11<" in cards[31]  # Answer 10's +2 min window
    assert cards[53].count(">after the press conference<") == 4


def test_answer_10_card(real_model):
    """The real Sep 16 TLT numbers for Answer 10 (turn 31), checked against moves_TLT.parquet by the Step 5 gate."""
    card = html.unescape(real_model["symbols"]["TLT"]["cards"][31])
    assert "price at first word $81.335 (IEX midpoint)" in card
    for piece in ("+10 s", "−1.5¢", "−1.8 bp", "−3.0 to −1.0¢", ">down<", ">wide quote<",
                  "+2 min", "−8.0¢", "−9.0 to −7.5¢"):
        assert piece in card, piece
    assert "1 min after the first word aired, TLT's midpoint was 7.0 cents (8.6 bp) lower" in card
    assert app.iso(app.wall(real_model["answers"][10]["t0_ns"], real_model["offset_ms"])) == "2026-09-16T14:48:16.173"


def test_midpoint_is_every_change_of_the_valid_quotes(real_model):
    """The line's data, straight from each security's quotes: nothing between two steps is left out or smoothed."""
    for sym, src in instruments.INSTRUMENTS.items():
        q, got = app.load_symbol(DATE, sym, src)["quotes"], real_model["symbols"][sym]["midpoint"]
        assert bars.valid_quotes(q).all() and q.ts_utc_ns.is_unique and q.ts_utc_ns.is_monotonic_increasing
        v = ((q.bid + q.ask) / 2).tolist()
        keep = [i for i in range(len(v)) if i == 0 or v[i] != v[i - 1]]
        assert got["mid"] == [round(v[i], 4) for i in keep], sym
        ns = q.ts_utc_ns.tolist()
        assert got["t"].tolist() == [app.wall(ns[i], real_model["offset_ms"]) for i in keep], sym


def test_midpoint_steps():
    q = app.pd.DataFrame({"ts_utc_ns": [1_000_000, 2_000_000, 3_499_999, 3_500_000, 5_000_000],
                          "bid": [81.00, 80.99, 81.00, 81.00, 81.00], "ask": [81.01, 81.02, 81.01, 81.03, 81.03]})
    out = app.midpoint_steps(q, 100)
    # a wider spread about the same middle is no step; the first quote always is; times to the nearest ms
    assert out["t"].tolist() == [101, 104] and out["mid"] == [81.005, 81.015]
    flat = app.midpoint_steps(q.iloc[:3], 0)
    assert flat["t"].tolist() == [1] and flat["mid"] == [81.005]
    none = app.midpoint_steps(q.iloc[:0], 0)
    assert none["t"].tolist() == [] and none["mid"] == []


def test_load_symbol_keeps_the_valid_quotes_one_per_ns(tmp_path, monkeypatch):
    """A one-sided or crossed quote has no midpoint to draw, and of several updates in one ns the last one stands. (Sep
    16's real quotes have neither, so the real-data tests can't tell.)"""
    raw = app.pd.DataFrame({"ts_utc_ns": [10, 20, 30, 40, 40, 50], "bid": [81.00, 0.0, 81.05, 81.00, 81.02, 81.01],
                            "ask": [81.01, 81.02, 81.00, 81.01, 81.03, 0.0]})
    raw = raw.assign(bid_size=100, ask_size=100, quote_flags=0)
    monkeypatch.setattr(bars.READERS["iex_hist"], "quotes", lambda sym, date: raw)
    monkeypatch.setattr(config, "DERIVED", tmp_path)
    (tmp_path / DATE).mkdir()
    app.pd.DataFrame({"turn": [0]}).to_parquet(tmp_path / DATE / "moves_ZZZ.parquet")
    q = app.load_symbol(DATE, "ZZZ", "iex_hist")["quotes"]
    assert list(zip(q.ts_utc_ns, q.bid, q.ask)) == [(10, 81.00, 81.01), (40, 81.02, 81.03)]


def test_a_security_whose_moves_are_not_built_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DERIVED", tmp_path)
    with pytest.raises(FileNotFoundError, match="moves_ZZZ.parquet not built: run"):
        app.load_symbol(DATE, "ZZZ", "iex_hist")


def test_greyed_and_flagged_look():
    """Gate 6a-2 is about looks: the CSS that greys and flags a moves card's rows must exist."""
    assert ".mv-row.mv-grey{opacity:.45}" in app.CSS and ".mv-row.mv-flag{border-left-color:#EF9F27}" in app.CSS


def test_exact_zero_and_missing_moves():
    assert app.direction(row(move_c=0.0, move_lo_c=0.0, move_hi_c=0.0)) == "no change"
    assert app.move_view(row(move_c=0.0, move_lo_c=0.0, move_hi_c=0.0), "", 1.451)[1] == []  # not 'could be zero'
    c, p, k = app.move_view(row(reason="no valid quote at or before t0", wide=True, stale=True), "", 1.451)
    assert (c, p, k) == ("mv-row mv-grey", [("grey", "no valid quote at or before t0")], ["missing"])


def test_gate7_wording_is_exact(real_model):
    """Pinned here as literals: comparing the page with app.py's own constants would pass a reworded constant."""
    assert app.IEX_LINE == ("Data provided for free by IEX. By accessing or using IEX Historical Data, you agree to "
                            "the IEX Historical Data Terms of Use.")
    assert app.IEX_TERMS == "https://www.iex.io/legal/hist-data-terms"
    assert app.CHART_LABEL == "IEX-only prices: IEX quote midpoint (lines)"  # user decision 2026-12-16: no dots here
    foot = app.footer(DATE)
    assert "Not investment advice." in foot
    assert ('<a href="https://www.federalreserve.gov/mediacenter/files/FOMCpresconf20260916.pdf" target="_blank" '
            'rel="noopener">Transcript and audio: Board of Governors of the Federal Reserve System, public domain.</a>') in foot
    assert f'<a href="{app.IEX_TERMS}" target="_blank" rel="noopener">{app.IEX_LINE}</a>' in foot


def test_read_it_as():
    rows = [row(h_s=10, move_c=-1.5, move_bp=-1.8, move_lo_c=-3.0, move_hi_c=-1.0),
            row(h_s=60, move_c=-7.0, move_bp=-8.6, move_lo_c=-8.0, move_hi_c=-7.0),
            row(h_s=120, crosses_next_turn=True)]
    s = app.read_it_as(rows, "TLT", 1.451)
    assert s.startswith("Read it as: 1 min after the first word aired, TLT's midpoint was 7.0 cents (8.6 bp) lower.")
    assert "between −8.0 and −7.0 cents" in s
    assert "would be the same" in app.read_it_as([row(move_lo_c=1.0, move_hi_c=1.0)], "TLT", 1.451)
    assert app.read_it_as([row(crosses_next_turn=True)], "TLT", 1.451) == ""


def test_the_key_explains_the_cursor(real_model):
    assert "Vertical line: the word playing now." in app.side_foot_html(real_model, app.chart_model(real_model), DATE)


def test_the_stacked_layout_hides_the_follow_button():
    """One breakpoint (NARROW) for the CSS, sync.js and onechart.js; under it the transcript never follows, so
    its 'Back to the current word' button never shows."""
    stacked = app.CSS[app.CSS.index("@media " + app.NARROW):]
    assert ".ft-follow-box{display:none}" in stacked
    assert app.NARROW == "(max-width:1000px)"  # the layout break the user reviewed in Step 6a


def test_examples_show_every_state(real_model):
    ex = app.explainer(real_model)
    assert "Examples, not real data" in ex
    for pill in ("wide quote", "stale quote", "quote unchanged over 5 s", "runs into Question 5", "too short to time",
                 "could be zero"):
        assert f">{pill}<" in ex, pill


def test_explainer_without_any_price_drops_the_cent_line(real_model):
    m = {**real_model, "symbols": {s: {**v, "price": float("nan")} for s, v in real_model["symbols"].items()}}
    ex = app.explainer(m)
    assert "<dt>1 cent</dt>" not in ex and "About ." not in ex
    assert "<dt>1 cent</dt><dd>About " in app.explainer(real_model)


def test_quiet_moves():
    m = app.pd.DataFrame({"stale": [True, True, True, False], "base_quote_valid": [True, False, True, True],
                          "end_quote_valid": [True, True, False, True]})
    assert list(app.quiet_moves(m, True)) == [True, False, False, False]
    assert list(app.quiet_moves(m, False)) == [False] * 4
    old = m.drop(columns=["base_quote_valid", "end_quote_valid"])  # a moves file from before the columns existed
    assert list(app.quiet_moves(old, True)) == [False] * 4


def test_quiet_quotes_need_a_gapless_feed(monkeypatch, real_model):
    """SHY's 13 Sep 16 stale moves are quiet quotes only because the decode lost nothing; without that proof they
    are shown as stale."""
    if "SHY" not in real_model["symbols"]:
        pytest.skip("SHY not built")
    cards = "".join(real_model["symbols"]["SHY"]["cards"].values())
    assert cards.count(">quote unchanged over 5 s<") == 13 and cards.count(">stale quote<") == 0
    monkeypatch.setattr(app.bars.READERS["iex_hist"], "gapless", lambda d: False)
    shy = app.build_model(DATE, {"SHY": "iex_hist"})["symbols"]["SHY"]
    cards = "".join(shy["cards"].values())
    assert cards.count(">quote unchanged over 5 s<") == 0 and cards.count(">stale quote<") == 13


def test_source_rules():
    """No symbol is named in app.py, the figure is never resent, and nothing reaches the network."""
    for sym in {*instruments.INSTRUMENTS, *instruments.ABOUT, "SPY"}:
        assert f'"{sym}"' not in SRC and f"'{sym}'" not in SRC, sym
    for banned in ("update_figure", "plotly_", "refreshable", ".update()"):
        assert banned not in SRC, banned
    imported = {n.names[0].name.split(".")[0] for n in ast.walk(ast.parse(SRC)) if isinstance(n, ast.Import)}
    imported |= {n.module.split(".")[0] for n in ast.walk(ast.parse(SRC)) if isinstance(n, ast.ImportFrom) and n.module}
    assert not imported & {"urllib", "requests", "httpx", "socket", "aiohttp"}
    assert "ui.audio(AUDIO_URL)" in SRC  # a URL string: ui.audio(Path) makes a route NiceGUI deletes when a tab closes


def copy_derived(tmp_path, monkeypatch, files=("bars_TLT.parquet", "moves_TLT.parquet", "trades_TLT_iex.parquet",
                                                "quotes_TLT_iex.parquet")):
    src, dst = config.DERIVED / DATE, tmp_path / DATE
    dst.mkdir()
    for f in ("turns.parquet", "official_words.parquet", "anchor.json", "bars_stats.json", *files):
        shutil.copy(src / f, dst / f)
    monkeypatch.setattr(config, "DERIVED", tmp_path)
    return src, dst


def test_copied_files_build(tmp_path, monkeypatch, real_model):
    copy_derived(tmp_path, monkeypatch)  # the control for the stale-file tests below
    assert app.build_model(DATE, {"TLT": "iex_hist"})["symbols"]["TLT"]["cards"]


@pytest.mark.parametrize("shift_ms", [2, 2000])
def test_stale_moves_file_fails_loudly(tmp_path, monkeypatch, real_model, shift_ms):
    src, dst = copy_derived(tmp_path, monkeypatch)
    m = app.pd.read_parquet(src / "moves_TLT.parquet")
    m["t0"] = m["t0"] + app.pd.Timedelta(milliseconds=shift_ms)  # a moves file that isn't the one build wrote
    m.to_parquet(dst / "moves_TLT.parquet", index=False)
    with pytest.raises(ValueError, match="re-run `uv run python bars.py`"):
        app.build_model(DATE, {"TLT": "iex_hist"})


@pytest.mark.parametrize("changed", ["anchor", "quotes_TLT"])
def test_inputs_changed_since_the_build_fail_loudly(tmp_path, monkeypatch, real_model, changed):
    """A new anchor that keeps air_t0 (so every t0 still matches) but changes uncertainty_s, or a re-decoded quote file:
    the moves would be computed from the old inputs, so the page refuses to start."""
    _, dst = copy_derived(tmp_path, monkeypatch)
    if changed == "anchor":
        anchor = json.loads((dst / "anchor.json").read_text())
        anchor["uncertainty_s"] = 1.2
        (dst / "anchor.json").write_text(json.dumps(anchor))
    else:
        q = app.pd.read_parquet(dst / "quotes_TLT_iex.parquet")
        q.iloc[:-1].to_parquet(dst / "quotes_TLT_iex.parquet", index=False)
    with pytest.raises(ValueError, match=rf"\({changed} changed since\): re-run `uv run python bars.py`"):
        app.build_model(DATE, {"TLT": "iex_hist"})


def test_turns_out_of_airing_order_fail_loudly(tmp_path, monkeypatch, real_model):
    _, dst = copy_derived(tmp_path, monkeypatch)
    words = app.pd.read_parquet(dst / "official_words.parquet")
    words.loc[words.turn == 2, "t_audio_start"] -= 10_000  # turn 2 now starts before turn 1
    words.to_parquet(dst / "official_words.parquet", index=False)
    monkeypatch.setattr(app, "check_built", lambda *a: None)  # (the words changed, so the hash check would stop it first)
    with pytest.raises(ValueError, match="turn 2 starts before turn 1"):
        app.build_model(DATE, {"TLT": "iex_hist"})


# ---------------------------------------------------------------- the page (headless NiceGUI)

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
    stray = set(re.findall(r"https?://[^\s\"'<>)\\]+", page)) - links  # anywhere: scripts, styles, figure JSON
    assert not stray, stray
    hooks = json.loads(re.search(r"window\.FT = (\{.*?\});</script>", page).group(1))  # what sync.js reads
    assert hooks["et_offset_ms"] == real_model["offset_ms"] and hooks["u_text"] == f"±{real_model['u']:.2f} s"
    assert hooks["air_t0_ms"] == real_model["air0_ns"] // 10**6 and isinstance(hooks["air_t0_ms"], int)  # exact ms
    assert hooks["narrow"] == app.NARROW and app.NARROW in app.CSS
    assert page.index("window.FT = ") < page.index(app.SYNC_JS) and "</script" not in app.SYNC_JS  # inline, after FT
    for u in sorted(urls):
        if u.startswith("/_nicegui/") and not u.endswith("/"):
            assert (await user.http_client.get(u)).status_code == 200, u
    assert html.escape(app.IEX_LINE) in page or app.IEX_LINE in page  # Gate 7 line on the page
    assert "Not investment advice" in page


class NowSpans(HTMLParser):
    """Counts the word spans inside and outside an element carrying data-now (the Now line's label)."""
    VOID = {"br", "hr", "img", "input", "meta", "link", "wbr", "source"}

    def __init__(self):
        super().__init__()
        self.stack, self.inside, self.outside, self.labels = [], 0, 0, set()

    def handle_starttag(self, tag, attrs):
        if tag in self.VOID:
            return
        a = dict(attrs)
        self.stack.append("data-now" in a)
        if "data-now" in a:
            self.labels.add(a["data-now"])
        if tag == "span" and "data-t" in a:
            if any(self.stack[:-1]):
                self.inside += 1
            else:
                self.outside += 1

    def handle_endtag(self, tag):
        if tag not in self.VOID:
            self.stack.pop()


@pytest.mark.anyio
async def test_sync_hooks_and_every_word_has_a_now_label(user, real_model):
    """Step 6b: window.FT names the elements sync.js drives; every word sits inside a turn that names it for the Now
    line; the 'Back to the current word' button waits, hidden, at the end of the transcript column."""
    app.setup(DATE)
    await user.open("/")
    hooks = json.loads(re.search(r"window\.FT = (\{.*?\});</script>", user.client.head_html).group(1))
    assert hooks["now"] == user.find(marker="now").elements.pop().id
    assert hooks["audio"] == user.find(marker="audio").elements.pop().id
    assert set(hooks) == {"air_t0_ms", "et_offset_ms", "u_text", "audio", "now", "narrow"}  # all sync.js asks for
    assert f"<script>{app.SYNC_JS}</script>" in user.client.head_html
    p = NowSpans()
    for el in user.find(kind=ui_html()).elements:
        p.feed(el.content)
        assert not p.stack, "unbalanced tags"
    assert (p.inside, p.outside) == (4327, 0) and p.labels == set(real_model["now_labels"].values())
    transcript = user.find(marker="transcript").elements.pop()
    assert transcript.content.endswith('<div class="ft-follow-box"><button type="button" class="ft-follow" hidden>'
                                       '↓ Back to the current word</button></div>')
    column = transcript.parent_slot.parent
    assert "ft-col" in column.classes and column.default_slot.children[-1] is transcript  # sticky at the column's foot


def ui_html():
    from nicegui import ui
    return ui.html


def test_sync_js_leaves_the_chart_alone_and_sends_nothing():
    """sync.js only announces the word: the chart is onechart.js's. And it has no way to talk to the server: Gate 6b-2
    wants playback to send nothing."""
    js = app.SYNC_JS
    assert not re.search(r"plotly\.|getElement\(|relayout|shapes\[|[xy]axis", js, re.I)
    assert re.findall(r"dispatchEvent\(new CustomEvent\('([^']+)'", js) == ["fedtape:word"]  # one place sends it
    assert "addEventListener('fedtape:word'" in app.ONECHART_JS  # and the chart listens for that very name
    assert not re.search(r"\bemit|socket|fetch\(|XMLHttpRequest|WebSocket|sendBeacon|http", js)
    for sym in {*instruments.INSTRUMENTS, *instruments.ABOUT, "SPY"}:
        assert sym not in js, sym


@pytest.mark.anyio
async def test_audio_is_served_with_range_requests(user):
    wav = config.RAW / DATE / "audio.wav"
    if not wav.exists():
        pytest.skip("no audio.wav")  # before setup(), which needs the file
    app.setup(DATE)
    r = await user.http_client.get(app.AUDIO_URL, headers={"Range": "bytes=1000000-1000099"})
    assert r.status_code == 206 and r.headers["content-range"] == f"bytes 1000000-1000099/{wav.stat().st_size}"
    with open(wav, "rb") as f:
        f.seek(1000000)
        assert f.read(100) == r.content


@pytest.mark.anyio
async def test_another_instrument_adds_a_row_and_a_line_with_no_code_change(user, tmp_path, monkeypatch, real_model):
    """Gate 6a-4 in miniature: a symbol with no ABOUT entry, served from copies of TLT's files."""
    src, dst = copy_derived(tmp_path, monkeypatch, files=())
    for kind in ("bars_{}.parquet", "moves_{}.parquet", "trades_{}_iex.parquet", "quotes_{}_iex.parquet"):
        for s in ("TLT", "ZZZ"):
            shutil.copy(src / kind.format("TLT"), dst / kind.format(s))
    stats = json.loads((dst / "bars_stats.json").read_text())  # as if bars.py had built ZZZ from those copies
    stats["inputs"] |= {f"{kind}_ZZZ": stats["inputs"][f"{kind}_TLT"] for kind in ("trades", "quotes")}
    (dst / "bars_stats.json").write_text(json.dumps(stats))
    monkeypatch.setattr(instruments, "INSTRUMENTS", {"TLT": "iex_hist", "ZZZ": "iex_hist"})
    app.model.cache_clear()
    try:
        app.setup(DATE)
        await user.open("/")
        table = user.find(marker="table").elements.pop().content
        assert re.findall(r'<div class="ft1-row" data-sym="(\w+)"', table) == ["TLT", "ZZZ"]
        assert "<b>ZZZ</b><span></span>" in table  # no ABOUT entry: the bare ticker
        ft1 = json.loads(re.search(r"window\.FT1 = (\{.*?\});</script>", user.client.head_html, re.S).group(1))
        assert ft1["symbols"] == ["TLT", "ZZZ"] and ft1["series"]["ZZZ"] == ft1["series"]["TLT"]
        assert "<b>ZZZ</b> · price at first word" in ft1["cards"]["ZZZ"][10]
        assert len(user.find(marker="plot").elements) == 1  # still one chart
    finally:
        app.model.cache_clear()
