"""tools/reader.html copies a few of anchor.py's definitions into JavaScript; these tests keep the copies equal."""
import json
import re
from pathlib import Path

import pandas as pd
import pytest

import anchor
import config

HTML = (Path(config.ROOT) / "tools" / "reader.html").read_text(encoding="utf-8")


def js(name):
    """The right-hand side of `const NAME = ...;` in the reader's script."""
    m = re.search(rf"^const {name} = (.+?);\s*(?://.*)?$", HTML, re.M)
    assert m, name
    return m.group(1)


def test_landmarks_match_anchor():
    landmarks = json.loads(js("LANDMARKS"))
    assert list(landmarks) == list(anchor.SOURCES[config.DATE]["landmarks"])
    path = config.DERIVED / config.DATE / "official_words.parquet"
    if path.exists():  # the reader's search windows start from each landmark's audio time
        words = pd.read_parquet(path)
        for name, t in landmarks.items():
            assert anchor.phrase_start(words, name)[0] == pytest.approx(t, abs=0.01), name


def test_clock_text_rules_match_anchor():
    assert js("SHOWS").strip("/") == anchor.SHOWS.pattern
    zones = json.loads(re.search(r"new Set\((\[.*\])\)", js("ZONES")).group(1))
    assert set(zones) == set(anchor.ZONES) | set(anchor.ZONE_WORDS)


def test_archive_items_and_frame_rate_match_anchor():
    assert eval(js("ARCHIVE_FPS")) == anchor.ARCHIVE_FPS  # a plain "60000 / 1001"
    items = set(re.findall(r'item: "([^"]+)"', HTML))
    archive = {net["recording"].removeprefix("archive:") for net in anchor.SOURCES[config.DATE]["networks"].values()
               if net["recording"].startswith("archive:")}
    assert items == archive
    for name in re.findall(r'^\s*"([^"]+)": \{ item:', HTML, re.M):
        assert name in anchor.SOURCES[config.DATE]["networks"], name  # reader output is keyed by these names
