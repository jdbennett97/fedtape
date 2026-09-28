"""Gate 1a: the transcript parser. Runs on the real (public-domain, git-tracked) PDF."""
import pytest

import config
import transcript

PDF = config.RAW / config.DATE / f"FOMCpresconf{config.DATE.replace('-', '')}.pdf"
ALLOWED = {chr(c) for c in range(32, 127)} | {"—"}  # printable ASCII plus the em dash
# Copied by hand from the PDF (then normalized: ¼ -> 1/4, 3¾ -> 3-3/4, curly -> straight quotes).
HAND_COPIED = [
    "raise the target range for the federal funds rate by a 1/4 percentage point to 3-3/4 to 4 percent",
    'whether it was retail sales this morning or a CPI "print" last week.',
    "a 1/4 point rate hike does not reopen the Strait of Hormuz.",
    "Myriam Lemetayer from Agence France-Presse, AFP. Are you looking at the other central banks",
]


@pytest.fixture(scope="module")
def parsed():
    if not PDF.exists():
        pytest.skip("transcript not fetched (uv run python fetch.py transcript 2026-09-16)")
    return transcript.parse(PDF)


def test_chair_turns(parsed):
    df, _ = parsed
    chair = df[df.role == "chair"]
    assert len(chair) == 18
    assert chair.text.iloc[0].startswith("Good day.")


def test_every_block_is_in_a_labeled_turn(parsed):
    df, preamble = parsed
    assert preamble == ["Transcript of Chairman Warsh’s Press Conference", "September 16, 2026"]
    assert df.role.value_counts().to_dict() == {"chair": 18, "moderator": 18, "reporter": 18}  # a false label adds a turn


def test_only_allowed_characters(parsed):
    df, _ = parsed
    bad = {c for t in df.text for c in t} - ALLOWED
    assert not bad, bad


def test_hand_copied_phrases_appear_exactly(parsed):
    text = " ".join(parsed[0].text)
    for phrase in HAND_COPIED:
        assert phrase in text, phrase


def test_word_count_matches_pdf(parsed):
    df, preamble = parsed
    lines = transcript.pdf_text(PDF).splitlines()
    header_words = sum(len(l.split()) for l in lines if transcript.HEADER.match(l))
    pdf_words = sum(len(l.split()) for l in lines) - header_words
    ours = df.text.str.split().str.len().sum() + df.speaker.str.split().str.len().sum() + sum(len(l.split()) for l in preamble)
    ours += 2  # each of the two hyphenated line breaks ("cherry-" + "pick") merges two PDF tokens into one
    assert ours == pdf_words, (ours, pdf_words)  # exact today; the plan's gate allows ±1%


def test_label_alone_on_its_line_and_accented_names():
    df, preamble = transcript.parse_text(
        "Title line\nMICHELLE SMITH.\nAndrés, go ahead.\nANDRÉS PÉREZ.  Thanks.  One question\nfrom AFP.\n"
        "CHAIRMAN WARSH.  Good day.\n")
    assert preamble == ["Title line"]
    assert df[["speaker", "text"]].values.tolist() == [
        ["MICHELLE SMITH", "Andrés, go ahead."], ["ANDRÉS PÉREZ", "Thanks. One question from AFP."],
        ["CHAIRMAN WARSH", "Good day."]]


def test_normalize_chars():
    assert transcript.normalize_chars("by a ¼ point to 3¾ to 4, “print”, Fed’s") == \
        'by a 1/4 point to 3-3/4 to 4, "print", Fed\'s'
    assert transcript.join_lines(["get to cherry-", "pick the", "wide-", "ranging  data"]) == "get to cherry-pick the wide-ranging data"
