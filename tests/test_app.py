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
from conftest import first_token_starts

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
        assert app.utc_clock(utc_ms * 10**6) == app.utc_clock(air0 + round(t * app.NS)), (s, t)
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
        assert app.utc_clock((m["air0_ns"] // 10**6 + round(float(s) * 1000)) * 10**6) == app.utc_clock(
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
    assert app.xt(first, real_model["offset_ms"]) == "2026-09-16T14:30:35.373"  # 18:30:35.373 UTC, EDT
    assert app.et(first) == "2:30:35 PM" and app.utc_clock(first) == "18:30:35.373"
    assert app.et_offset_ms("2026-12-09") == -5 * 3600 * 1000  # EST
    # integer rounding: through float64 this instant becomes ...35.374 (it can't hold ns since the epoch exactly)
    assert app.xts([1_789_583_435_373_499_999, 1_789_583_435_373_500_000], 0) == [
        "2026-09-16T18:30:35.373", "2026-09-16T18:30:35.374"]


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


def test_answer_10_card_and_chart(real_model):
    """The real Sep 16 TLT numbers for Answer 10 (turn 31), checked against moves_TLT.parquet by the Step 5 gate."""
    s = real_model["symbols"]["TLT"]
    card, p = html.unescape(s["cards"][31]), s["patches"][31]
    assert "price at first word $81.335 (IEX midpoint)" in card
    for piece in ("+10 s", "−1.5¢", "−1.8 bp", "−3.0 to −1.0¢", ">down<", ">wide quote<",
                  "+2 min", "−8.0¢", "−9.0 to −7.5¢"):
        assert piece in card, piece
    assert "1 min after the first word aired, TLT's midpoint was 7.0 cents (8.6 bp) lower" in card
    t0, off = real_model["answers"][10]["t0_ns"], real_model["offset_ms"]
    assert p["xaxis.range"] == [app.xt(t0 - 15 * app.NS, off), app.xt(t0 + 135 * app.NS, off)]
    assert p["shapes[1].x0"] == app.xt(t0, off) == "2026-09-16T14:48:16.173"
    assert (p["shapes[4].y0"], p["shapes[4].y1"]) == pytest.approx((81.335 - 0.030, 81.335 - 0.010))  # +10 s range
    assert (p["annotations[1].ay"], p["annotations[1].y"]) == pytest.approx((81.335, 81.320))  # arrow base -> end
    assert p["annotations[1].yanchor"] == "bottom" and p["shapes[4].line.color"] == app.AMBER  # down move; flagged
    assert p["shapes[5].line.color"] == app.INK  # +30 s: nothing flagged


def test_chart_series_are_the_exact_quotes_and_eligible_trades(real_model):
    for sym, src in instruments.INSTRUMENTS.items():
        data = app.load_symbol(DATE, sym, src)
        q, fig = data["quotes"], real_model["symbols"][sym]["figure"]
        ask, bid, mid, trades = fig["data"]
        for trace, values in ((mid, (q.bid + q.ask) / 2), (bid, q.bid), (ask, q.ask)):
            v = values.round(4).tolist()  # expected steps: every change point of the valid quotes, plus the last
            keep = [i for i in range(len(v)) if i == 0 or v[i] != v[i - 1] or i == len(v) - 1]
            assert trace["y"] == [v[i] for i in keep], (sym, trace["name"])
            assert trace["x"] == app.xts(q.ts_utc_ns.to_numpy()[keep], real_model["offset_ms"]), (sym, trace["name"])
        raw = bars.READERS[src].trades(sym, DATE)
        assert len(trades["x"]) == int(bars.price_eligible(raw).sum())  # odd lots left out


def test_greyed_and_flagged_look():
    """Gate 6a-2 is about looks: the CSS that greys and flags rows, and the chart colours, must exist."""
    assert ".mv-row.mv-grey{opacity:.45}" in app.CSS and ".mv-row.mv-flag{border-left-color:#EF9F27}" in app.CSS
    rows = [row(h_s=2, below_anchor_resolution=True), row(h_s=10, wide=True), row(h_s=30, stale=True),
            row(h_s=60, stale=True, quiet=True)]
    data = {"quotes": app.pd.DataFrame({"ts_utc_ns": [0], "bid": [80.99], "ask": [81.0]})}
    a = {"t0_ns": 10**18, "end_ns": 10**18 + 5 * app.NS}
    p = app.patch(rows, a, data, 0, 1.451, ["", "", "", ""], 0)
    # a quote that only went quiet is a note, not a flag (user decision 2026-11-25), so its range is drawn in ink
    assert [p[f"shapes[{4 + k}].line.color"] for k in range(4)] == [app.GREY, app.AMBER, app.AMBER, app.INK]
    assert p["annotations[1].text"].endswith("(too short)")


def test_zero_moves_get_a_label_but_no_arrow():
    rows = [row(h_s=10, move_c=0.0, move_lo_c=-0.5, move_hi_c=0.5, end_mid=81.0), row(h_s=30, move_c=-1.0, end_mid=80.99)]
    data = {"quotes": app.pd.DataFrame({"ts_utc_ns": [0], "bid": [80.99], "ask": [81.0]})}
    p = app.patch(rows, {"t0_ns": 10**18, "end_ns": 10**18}, data, 0, 1.451, ["", ""], 0)
    assert (p["annotations[1].showarrow"], p["annotations[2].showarrow"]) == (False, True)
    assert p["annotations[1].text"] == "0.0¢" and p["annotations[1].visible"] is True


def test_charts_show_all_the_prices_in_view(real_model):
    """Every quote state inside a view's x range, including the one standing at its left edge, is inside its y range:
    the opening view (TLT's dip just after the broadcast was cut off) and each answer's zoom, with its first-word price."""
    off = real_model["offset_ms"]
    to_ns = lambda x: (int(app.np.datetime64(x, "ms").astype(app.np.int64)) - off) * 10**6  # noqa: E731
    for sym, src in instruments.INSTRUMENTS.items():
        q, s = app.load_symbol(DATE, sym, src)["quotes"], real_model["symbols"][sym]
        views = [(s["figure"]["layout"]["xaxis"]["range"], s["figure"]["layout"]["yaxis"]["range"], None)]
        views += [(p["xaxis.range"], p["yaxis.range"], p.get("shapes[3].y0")) for p in s["patches"].values()]
        for (x0, x1), (y0, y1), base in views:
            held = app.standing(q, to_ns(x0), to_ns(x1))
            assert len(held) and held.ts_utc_ns.iloc[0] <= to_ns(x0)
            assert y0 <= held.bid.min() and held.ask.max() <= y1, (sym, x0)
            assert base is None or y0 <= base <= y1


def test_answer_zoom_keeps_the_first_word_price():
    """A quiet quote (one update, 20 s before the zoom's left edge) and moves that are all up: the zoom still shows
    the standing quote and the dashed price-at-first-word line."""
    t0 = 10**18
    data = {"quotes": app.pd.DataFrame({"ts_utc_ns": [t0 - 35 * app.NS], "bid": [80.995], "ask": [81.005]})}
    rows = [row(h_s=h, move_c=6.0, move_lo_c=5.0, move_hi_c=8.0, base_mid=81.0, end_mid=81.06) for h in (10, 30)]
    lo, hi = app.patch(rows, {"t0_ns": t0, "end_ns": t0}, data, 0, 1.451, ["", ""], 0)["yaxis.range"]
    assert lo <= 80.995 and 81.08 <= hi


def test_statement_label_follows_its_time():
    q = app.pd.DataFrame({"ts_utc_ns": [10**18], "bid": [80.99], "ask": [81.0]})
    t = app.pd.DataFrame({"ts_utc_ns": [10**18], "price": [81.0], "size": [100]})
    a = [{"t0_ns": 10**18, "end_ns": 10**18 + app.NS, "kind": "answer", "chip": "1"}]
    two_thirty = config.on_date(DATE, config.PRESSER_ET)
    fig = app.figure("X", "", {"quotes": q, "trades": t}, a, 0, (10**18, 10**18 + app.NS), 1.451, two_thirty,
                     (10**18 - app.NS, 10**18 + 2 * app.NS))
    assert fig["layout"]["annotations"][app.SLOT_NOTES]["text"] == "FOMC statement, 2:30 PM"


def test_standing_quote():
    q = app.pd.DataFrame({"ts_utc_ns": [10, 20, 30, 40], "bid": [1, 2, 3, 4], "ask": [2, 3, 4, 5]})
    assert app.standing(q, 25, 30).ts_utc_ns.tolist() == [20, 30]  # the quote standing at 25, then the update at 30
    assert app.standing(q, 20, 20).ts_utc_ns.tolist() == [20]
    assert app.standing(q, 5, 15).ts_utc_ns.tolist() == [10]  # nothing stands before the first quote
    assert app.standing(q, 1, 5).empty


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
    assert app.CHART_LABEL == "IEX-only prices: IEX quote midpoint (line), IEX trades (dots)"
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


def test_figure_contract(real_model):
    for sym, s in real_model["symbols"].items():
        fig = s["figure"]
        notes, shapes = fig["layout"]["annotations"], fig["layout"]["shapes"]
        assert notes[0]["text"] == app.CHART_LABEL  # Gate 7 label inside the figure, so exports keep it
        assert notes[app.SLOT_NOTES]["text"] == "FOMC statement, 2:00 PM"  # from config.STATEMENT_ET, not typed in
        assert shapes[0]["visible"] is False and shapes[0]["yref"] == "paper"  # Step 6b's cursor slot
        assert shapes[0]["type"] == "line" and shapes[0]["xref"] == "x" and shapes[0]["line"]["color"] == app.CURSOR
        assert (shapes[0]["y0"], shapes[0]["y1"]) == (0, 1) and shapes[0]["line"]["width"] >= 1  # full height, seen
        assert [tr["type"] for tr in fig["data"]] == ["scattergl"] * 4  # cheap Plotly.relayout for the 6b cursor
        ask, bid = (fig["data"][i] for i in app.BAND)  # sync.js refits the price axis from these when it turns a page
        assert (ask["name"], bid["name"]) == ("IEX ask", "IEX bid–ask")
        for tr in fig["data"]:
            assert all(isinstance(x, str) for x in tr["x"])  # naive ET strings, never numeric dates
        assert "http" not in json.dumps(fig)
        for p in s["patches"].values():
            for k in p:
                assert re.fullmatch(r"(xaxis|yaxis)\.range|(shapes|annotations)\[(\d+)\]\.[a-z0-9.]+", k), k
                idx = re.search(r"\[(\d+)\]", k)
                if idx:
                    i = int(idx.group(1))
                    assert i > 0, f"{k}: shapes[0] is Step 6b's cursor and annotations[0] the Gate 7 label"
                    tag = k.startswith("annotations") and k.endswith(".visible") and i > app.SLOT_NOTES  # answer tags
                    assert tag or i < (app.SLOT_SHAPES if k.startswith("shapes") else app.SLOT_NOTES), k
        for button in fig["layout"]["updatemenus"][0]["buttons"]:  # zooming out clears the answer's own marks
            args = button["args"][0]
            assert all(args[f"shapes[{k}].visible"] is False for k in range(1, app.SLOT_SHAPES))
            assert all(args[f"annotations[{k}].visible"] is False for k in range(1, app.SLOT_NOTES))


def test_the_legend_explains_the_cursor():
    assert f"background:{app.CURSOR}" in app.legend(1.451) and "the word playing now" in app.legend(1.451)


def test_the_stacked_layout_hides_the_follow_button():
    """One breakpoint (NARROW) for the CSS, sync.js and select()'s scroll; under it the transcript never follows, so
    its 'Back to the current word' button never shows."""
    stacked = app.CSS[app.CSS.index("@media " + app.NARROW):]
    assert ".ft-follow-box{display:none}" in stacked
    assert app.NARROW == "(max-width:1000px)"  # the layout break the user reviewed in Step 6a


def quotes(*rows):
    return app.pd.DataFrame(rows, columns=["ts_utc_ns", "bid", "ask"])


T0 = 1_789_583_421_913 * 10**6


@pytest.mark.parametrize("q, want", [
    (quotes((T0 - 20 * app.NS, 80.90, 81.00), (T0 + 10 * app.NS, 81.00, 81.10)), [80.885, 81.115]),  # padded 1.5 cents
    (quotes((T0 - 20 * app.NS, 81.00, 81.01)), [80.955, 81.055]),  # a narrow view widened to 10 cents about its middle
    (quotes((T0 - 20 * app.NS, 81.00, 81.04)), [80.97, 81.07]),  # 7 cents once padded: still widened to 10
])
def test_answer_view_pads_prices_by_a_cent_and_a_half_with_a_ten_cent_floor(q, want):
    """The price axis of an answer's view, which sync.js's page turn repeats (tests/test_sync_js.py checks the two
    agree): every bid and ask in view, 1.5 cents either side, at least 10 cents tall."""
    p = app.patch([], {"t0_ns": T0, "end_ns": T0 + 30 * app.NS}, {"quotes": q}, -14_400_000, 1.451, [], 0)
    assert p["yaxis.range"] == want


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
    assert "0 a stale quote, 13 a quote unchanged for over 5 s" in real_model["symbols"]["SHY"]["counts"]
    monkeypatch.setattr(app.bars.READERS["iex_hist"], "gapless", lambda d: False)
    shy = app.build_model(DATE, {"SHY": "iex_hist"})["symbols"]["SHY"]
    cards = "".join(shy["cards"].values())
    assert cards.count(">quote unchanged over 5 s<") == 0 and cards.count(">stale quote<") == 13
    assert "13 a stale quote, 0 a quote unchanged for over 5 s" in shy["counts"]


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


def scripts(sent):
    return [msg[2]["code"] for msg in sent if msg[1] == "run_javascript"]


async def until(sent, done, timeout_s=10.0):
    """Wait until the click's messages are out (the outbox loop runs every 0.01 s, but a loaded machine is slower), then
    a little longer, so an extra message would be caught too."""
    for _ in range(int(timeout_s / 0.01)):
        if done(scripts(sent)):
            break
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.05)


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
            # a failed play() is reported, except AbortError (the next click cut it short)
            assert "err.name !== 'AbortError'" in js and "emitEvent('ft_audio_failed', err.name)" in js
        sent.clear()
        user.find(marker=f"answer-{a['turn']}").click()  # runs the Python handler only
        await until(sent, lambda c: sum("relayout" in x for x in c) >= len(real_model["symbols"])
                    and any("matchMedia" in x for x in c))
        codes = scripts(sent)
        # the stacked layout's scroll uses the same breakpoint as the CSS and sync.js
        assert any(f"window.matchMedia({json.dumps(app.NARROW)}).matches" in c for c in codes)
        assert not any('"seek"' in c or '"play"' in c for c in codes), "a second seek from the server"
        assert sum("relayout" in c for c in codes) == len(real_model["symbols"])
        # no figure resent: every message must be smaller than the smallest figure (a click carries one moves card
        # per fund, ~20 kB for six; SHY's figure is ~67 kB). A fixed 10 kB limit stopped fitting at six funds.
        limit = min(len(json.dumps(s["figure"], default=str)) for s in real_model["symbols"].values())
        assert limit > 40_000, limit  # still far above what a click sends
        for msg in sent:
            assert len(json.dumps(msg[2], default=str)) < limit, (a["label"], msg[1])
            if msg[1] == "update":
                updated = {int(k) for k in msg[2] if str(k).isdigit()}  # element ids (the message also has '_id')
                assert not plots & updated, "a plot element was updated (the figure would be resent)"
        for sym, s in real_model["symbols"].items():
            box = user.find(marker=f"moves-{sym}").elements.pop()
            assert box.content == s["cards"][a["turn"]]
            plot = user.find(marker=f"plot-{sym}").elements.pop()
            relayout = [c for c in codes if f"({plot.id}," in c and "relayout" in c]
            assert len(relayout) == 1 and all(x in relayout[0] for x in s["patches"][a["turn"]]["xaxis.range"])
        now = user.find(marker="now").elements.pop()
        assert now.content == '<span class="ft-now">Now: —</span>'  # sync.js's alone: Python never writes it
        assert not any(msg[1] == "update" and now.id in {int(k) for k in msg[2] if str(k).isdigit()} for msg in sent)
        head = user.find(marker="selected").elements.pop().content
        assert a["label"] in head and f"{app.clock(a['t_start'])} into the recording" in head
        assert app.utc_clock(a["t0_ns"]) in head and app.et(a["t0_ns"]) in head
        selected = [e for e in user.find(marker=f"card-{a['turn']}").elements][0]
        assert "selected" in selected.classes


@pytest.mark.anyio
async def test_rail_chip_also_scrolls_to_the_answer(user, real_model):
    app.setup(DATE)
    await user.open("/")
    sent = record(user)
    user.find(marker="chip-31").click()
    await until(sent, lambda c: any("scrollIntoView" in x for x in c))
    assert any("scrollIntoView" in c for c in scripts(sent))


@pytest.mark.anyio
async def test_a_failed_play_is_reported(user, real_model):
    app.setup(DATE)
    await user.open("/")
    layout = user.client.layout  # what the browser's emitEvent('ft_audio_failed', err.name) sends
    listener = next(k for k, v in layout._event_listeners.items() if v.type == "ft_audio_failed")
    user.client.handle_event({"id": layout.id, "listener_id": listener, "args": [json.dumps("NotAllowedError")]})
    await user.should_see("The audio didn't start (NotAllowedError)")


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
    assert set(hooks["plots"]) == set(real_model["symbols"]) and "u" not in hooks  # u_text is what sync.js prints
    assert hooks["et_offset_ms"] == real_model["offset_ms"] and hooks["u_text"] == f"±{real_model['u']:.2f} s"
    assert hooks["air_t0_ms"] == real_model["air0_ns"] // 10**6 and isinstance(hooks["air_t0_ms"], int)  # exact ms
    assert hooks["band"] == list(app.BAND) and hooks["narrow"] == app.NARROW and app.NARROW in app.CSS
    assert (hooks["y_pad"], hooks["y_min"]) == (app.Y_PAD, app.Y_MIN_SPAN)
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
    assert hooks["plots"] == {s: user.find(marker=f"plot-{s}").elements.pop().id for s in real_model["symbols"]}
    assert f"<script>{app.SYNC_JS}</script>" in user.client.head_html
    p = NowSpans()
    for el in user.find(kind=ui_html()).elements:
        p.feed(el.content)
        assert not p.stack, "unbalanced tags"
    assert (p.inside, p.outside) == (4327, 0) and p.labels == set(real_model["now_labels"].values())
    follow = user.find(marker="follow").elements.pop()
    assert '<button type="button" class="ft-follow" hidden>' in follow.content and "ft-follow-box" in follow.classes
    column = follow.parent_slot.parent
    assert "ft-col" in column.classes and column.default_slot.children[-1] is follow  # sticky at the column's foot


def ui_html():
    from nicegui import ui
    return ui.html


def test_sync_js_only_moves_the_cursor_and_sends_nothing():
    """sync.js touches only shapes[0] (the cursor) and the axis ranges (turning the page), through Plotly.relayout
    alone, and has no way to talk to the server: Gate 6b-2 wants playback to send nothing."""
    js = app.SYNC_JS
    assert set(re.findall(r"Plotly\.(\w+)", js)) == {"relayout"}
    assert set(re.findall(r"'((?:shapes|annotations)\[\d+\][^']*)'", js)) == {
        "shapes[0].x0", "shapes[0].x1", "shapes[0].visible"}
    assert set(re.findall(r"'([xy]axis\.[^']*)'", js)) == {"xaxis.range", "yaxis.range"}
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
async def test_another_instrument_adds_a_panel_with_no_code_change(user, tmp_path, monkeypatch, real_model):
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
        assert len(user.find(marker="plot-ZZZ").elements) == 1 and len(user.find(marker="plot-TLT").elements) == 1
        fig = user.find(marker="plot-ZZZ").elements.pop().figure
        assert fig["layout"]["title"]["text"] == "<b>ZZZ</b>"  # no ABOUT entry: the bare ticker
        assert fig["layout"]["annotations"][0]["text"] == app.CHART_LABEL
        await user.should_see("see what TLT and ZZZ did in the seconds after")  # the header names what's charted
        sent = record(user)
        user.find(marker="answer-31").click()
        await until(sent, lambda c: sum("relayout" in x for x in c) >= 2)
        assert sum("relayout" in c for c in scripts(sent)) == 2
    finally:
        app.model.cache_clear()
