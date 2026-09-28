"""Step 2 / Gate 2."""
import json
from types import SimpleNamespace as NS

import pandas as pd
import pytest

import config
import transcribe

OUT = config.DERIVED / config.DATE


def test_words_frame_flattens_segments_and_strips_spaces():
    segs = [NS(words=[NS(start=0.0, end=0.4, word=" Good", probability=0.9), NS(start=0.4, end=0.7, word=" day.", probability=0.8)]),
            NS(words=[NS(start=1.2, end=1.5, word=" In", probability=0.95)])]
    df = transcribe.words_frame(iter(segs))  # a lazy generator, as faster-whisper returns
    assert df.values.tolist() == [[0, 0.0, 0.4, "Good", 0.9], [0, 0.4, 0.7, "day.", 0.8], [1, 1.2, 1.5, "In", 0.95]]


def test_spot_sample_is_fixed_and_redraws_replace_excluded_words():
    words = list(range(500))
    first = transcribe.spot_sample(words)
    assert first == transcribe.spot_sample(words) and len(set(first)) == 20
    redrawn = transcribe.spot_sample(words, exclude=first[:3])
    assert redrawn[:17] == first[3:] and not set(first[:3]) & set(redrawn)  # same order, 3 fresh words at the end


def load_words():
    try:
        return pd.read_parquet(OUT / "words.parquet")
    except FileNotFoundError:
        pytest.skip("not transcribed yet (uv run python transcribe.py)")


def test_gate2_ran_end_to_end():
    words = load_words()
    run = json.loads((OUT / "run.json").read_text())
    assert len(words) > 0 and run["words"] == len(words)
    assert run["model"] == transcribe.MODEL and run["model_revision"] and run["runtime_s"] > 0
    manifest = json.loads((config.RAW / config.DATE / "MANIFEST.json").read_text())
    assert run["audio"]["sha256"] == manifest["audio.wav"]["sha256"]  # transcribed the logged capture


def test_gate2_word_times_never_decrease():
    words = load_words()
    assert words.start.is_monotonic_increasing and (words.end >= words.start).all()


def test_gate2_spot_check():
    path = OUT / "spotcheck.json"
    if not path.exists():
        pytest.skip("spot check not done yet (uv run python transcribe.py spotcheck)")
    results = json.loads(path.read_text())["results"]
    assert len(results) == transcribe.SPOT_N and sum(r["pass"] for r in results.values()) >= 18
