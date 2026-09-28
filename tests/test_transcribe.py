"""Step 2 / Gate 2."""
import builtins
import json
from types import SimpleNamespace as NS

import pandas as pd
import pytest

import config
import fetch
import record
import transcribe

OUT = config.DERIVED / config.DATE
# Gate 2 spot check accepted below the bar (user, 2026-09-28): the 4 misses are correct words cut badly (see the plan).
# Tied to this transcript, so a re-transcription has to pass on its own.
ACCEPTED_SPOT_CHECK = {"words_sha256": "283d6623f18c6c61ccebf2f50ef31126d0072bf33a97a78765692d8a8d95a9b0", "passed": 16}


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


def test_progress_prints_once_per_mark_even_after_a_long_segment(capsys):
    segs = [NS(end=e) for e in (1, 500, 505, 510, 700)]  # 500 s jumps past the 120/240/360/480 marks at once
    assert [s.end for s in transcribe._progress(iter(segs), 800)] == [1, 500, 505, 510, 700]
    assert len(capsys.readouterr().err.strip().splitlines()) == 2  # at 500 (next mark 600) and at 700


@pytest.fixture
def tmp_data(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DERIVED", tmp_path / "derived")
    monkeypatch.setattr(config, "RAW", tmp_path / "raw")
    return tmp_path


def test_spotcheck_belongs_to_one_transcript(tmp_data, monkeypatch):
    monkeypatch.setattr(record, "play", lambda *a, **k: None)
    # "not the chair" typed out is re-asked, not read as n; the first word is then redrawn; answers are normalized
    answers = iter(["not the chair", "s", "yes"] + ["Y "] * 40)
    monkeypatch.setattr(builtins, "input", lambda _: next(answers))
    out = config.derived_dir("d")
    words = pd.DataFrame({"segment": 0, "start": [i * 1.0 for i in range(30)], "end": [i + 0.5 for i in range(30)],
                          "word": [f"w{i}" for i in range(30)], "probability": 0.9})
    words.to_parquet(out / "words.parquet", index=False)
    transcribe.spotcheck("d")
    state = json.loads((out / "spotcheck.json").read_text())
    assert len(state["results"]) == 20 and len(state["redrawn"]) == 1 and all(r["pass"] for r in state["results"].values())
    assert state["words_sha256"] == fetch.sha256(out / "words.parquet")

    for n, suffix in enumerate(["x", "xx"], 1):  # two re-transcriptions in a row: each sets the old answers aside
        words.assign(word=words.word + suffix).to_parquet(out / "words.parquet", index=False)
        answers = iter(["n"] * 40)
        transcribe.spotcheck("d")
        assert len(list(out.glob("spotcheck.stale.*.json"))) == n
        fresh = json.loads((out / "spotcheck.json").read_text())
        assert len(fresh["results"]) == 20 and not any(r["pass"] for r in fresh["results"].values())


def test_transcribe_refuses_to_replace_words_without_force(tmp_data):
    (config.derived_dir("d") / "words.parquet").write_bytes(b"spot-checked")
    with pytest.raises(FileExistsError, match="--force"):
        transcribe.transcribe("d")


def test_cli_runs_the_model_only_when_asked(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(transcribe, "transcribe", lambda *a: calls.append(a) or {})
    for argv in (["--help"], ["spot"], ["Spotcheck"], ["spotcheck", "2026-10-28"]):
        with pytest.raises(SystemExit):
            transcribe.main(argv)
    assert calls == []
    transcribe.main(["--date", "2026-10-28", "--force"])
    assert calls == [("2026-10-28", True)]


def test_checked_audio_requires_the_logged_capture_and_reports_partial(tmp_data):
    raw = tmp_data / "raw" / "d"
    raw.mkdir(parents=True)
    (raw / "audio.wav").write_bytes(b"RIFF")
    manifest = raw / "MANIFEST.json"
    manifest.write_text("{}")
    with pytest.raises(ValueError, match="not logged"):
        transcribe.checked_audio("d")
    manifest.write_text(json.dumps({"audio.wav": {"sha256": "0" * 64}}))
    with pytest.raises(ValueError, match="does not match"):
        transcribe.checked_audio("d")
    entry = {"sha256": fetch.sha256(raw / "audio.wav"), "partial": "recording stopped by an error"}
    manifest.write_text(json.dumps({"audio.wav": entry}))
    assert transcribe.checked_audio("d") == (raw / "audio.wav", entry["sha256"], entry)


def load_words():
    try:
        return pd.read_parquet(OUT / "words.parquet")
    except FileNotFoundError:
        pytest.skip("not transcribed yet (uv run python transcribe.py)")


def test_gate2_ran_end_to_end():
    words = load_words()
    run = json.loads((OUT / "run.json").read_text())
    assert len(words) > 0 and run["words"] == len(words) and run["words_sha256"] == fetch.sha256(OUT / "words.parquet")
    assert run["model"] == transcribe.MODEL and run["model_revision"] == transcribe.MODEL_REVISION and run["runtime_s"] > 0
    manifest = json.loads((config.RAW / config.DATE / "MANIFEST.json").read_text())
    assert run["audio"]["sha256"] == manifest["audio.wav"]["sha256"]  # measured at transcription time, not copied
    assert "partial" not in manifest["audio.wav"]


def test_gate2_word_times_never_decrease():
    words = load_words()
    assert words.start.is_monotonic_increasing and (words.end >= words.start).all()


def test_gate2_spot_check():
    path = OUT / "spotcheck.json"
    if not path.exists():
        pytest.skip("spot check not done yet (uv run python transcribe.py spotcheck)")
    state = json.loads(path.read_text())
    assert state["words_sha256"] == fetch.sha256(OUT / "words.parquet"), "spot check is for another transcript"
    words = load_words()
    assert state["seed"] == transcribe.SPOT_SEED
    sample = transcribe.spot_sample(words, exclude=state["redrawn"])
    assert set(state["results"]) == {str(i) for i in sample}, "results are not the fixed-seed sample"
    for i, r in state["results"].items():
        assert (words.word[int(i)], words.start[int(i)]) == (r["word"], r["start"])
    passed = sum(r["pass"] for r in state["results"].values())
    assert len(state["results"]) == transcribe.SPOT_N
    assert passed >= transcribe.SPOT_PASS or {"words_sha256": state["words_sha256"], "passed": passed} == ACCEPTED_SPOT_CHECK
