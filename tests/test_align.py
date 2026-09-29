"""Step 3 / Gate 3."""
import builtins
import json
import random
import shutil

import numpy as np
import pandas as pd
import pytest

import align
import config
import fetch
import record

OUT = config.DERIVED / config.DATE


def frames(ref, hyp, times=None, roles=None):
    """Official tokens (one turn per role change) and Whisper words; word k defaults to [k, k + 1] s."""
    ref, hyp = ref.split(), hyp.split()
    roles = roles or ["chair"] * len(ref)
    turn = np.cumsum([0] + [a != b for a, b in zip(roles, roles[1:])])
    official = pd.DataFrame({"turn": turn, "speaker": "X", "role": roles, "word": ref})
    times = times or [(k, k + 1) for k in range(len(hyp))]
    whisper = pd.DataFrame({"start": [a for a, _ in times], "end": [b for _, b in times], "word": hyp})
    return official, whisper


def test_normalize():
    assert align.normalize("4-1/4 Percent,") == ["4", "1/4", "percent"]
    assert align.normalize("growth—that is") == ["growth", "that", "is"]
    assert align.normalize("The U.S. [inaudible] rate, 4.1%, two") == ["the", "us", "rate", "4", "1", "percent", "2"]
    assert align.normalize("It’s") == align.normalize("it's") == ["it's"]
    assert align.normalize("4.") + align.normalize(".1%") == align.normalize("4.1%")  # Whisper splits it into two words
    assert align.normalize("Myriam Lemétayer, José") == ["myriam", "lemetayer", "jose"]
    assert align.normalize("4½ percent, inflation¹") == ["4", "percent", "inflation"]  # only accents are decomposed


def test_wer_counts_one_substitution_insertion_and_deletion():
    official, whisper = frames("a b c d e f g h i j", "a x c d e f g h j y")  # b->x, i deleted, y inserted
    df, ops = align.align(official, whisper)
    assert align.token_errors(ops, len(df)).sum() / len(df) == pytest.approx(0.3)
    assert align.stats(df, ops)["wer_chair"] == 0.3


def test_an_insertion_between_turns_is_charged_to_the_turn_before():
    official, whisper = frames("a b c d e f", "a b c x d e f", roles=["reporter"] * 3 + ["chair"] * 3)
    s = align.stats(*align.align(official, whisper))
    assert (s["wer_chair"], s["wer_all"]) == (0.0, round(1 / 6, 4))


def test_unmatched_words_at_the_start_and_end_are_clamped():
    official, whisper = frames("x a b c y", "a b c", times=[(1, 2), (2, 3), (3, 4)])
    df, _ = align.align(official, whisper)
    assert df.method.tolist() == ["clamped", "matched", "matched", "matched", "clamped"]
    assert df.matched.tolist() == [False, True, True, True, False]
    assert (df.t_audio_start[0], df.t_audio_end[0], df.t_audio_start[4], df.t_audio_end[4]) == (1, 1, 4, 4)


@pytest.mark.parametrize("gap_s, flagged", [(6, 1), (4, 0)])
def test_a_long_interpolated_run_is_flagged(gap_s, flagged):
    official, whisper = frames("a b c d", "a d", times=[(0, 1), (1 + gap_s, 2 + gap_s)])
    df, ops = align.align(official, whisper)
    assert df.method.tolist() == ["matched", "interpolated", "interpolated", "matched"]
    assert df.t_audio_start.tolist()[1:3] == [1, 1 + gap_s / 2]  # spread evenly over the gap
    s = align.stats(df, ops)
    assert (s["longest_chair_run_s"], s["chair_runs_over_max"]) == (gap_s, flagged)


def test_times_never_go_backwards_when_whisper_words_overlap():
    official, whisper = frames("a b c d", "a d", times=[(0, 3), (2, 3)])  # a ends after d starts
    df, ops = align.align(official, whisper)
    assert align.stats(df, ops)["times_never_decrease"]


def test_matched_words_keep_their_whisper_times_and_dropped_words_sit_at_the_boundary():
    # "let them do i want to let them tell": Whisper dropped the repeat and gave its audio to "them" (1.6 s long);
    # leading context so the first "them" matches, as in the real transcript
    official, whisper = frames("x y let them do i want to let them tell", "x y let them tell",
                               times=[(8, 8.8), (8.8, 9.6), (9.6, 10), (10, 11.6), (11.6, 11.6)])
    df, _ = align.align(official, whisper)
    assert df.method.tolist() == ["matched"] * 4 + ["interpolated"] * 6 + ["matched"]
    m = df[df.matched]
    assert list(zip(m.t_audio_start, m.t_audio_end)) == list(zip(whisper.start, whisper.end))
    assert (df.t_audio_start[4:10] == 11.6).all() and (df.t_audio_end[4:10] == 11.6).all()


def test_a_failed_build_writes_neither_file(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DERIVED", tmp_path)
    out = config.derived_dir("d")
    pd.DataFrame({"turn": [0], "speaker": ["X"], "role": ["reporter"], "text": ["a b"]}).to_parquet(
        out / "turns.parquet", index=False)
    pd.DataFrame({"segment": 0, "start": [0.0, 1.0], "end": [1.0, 2.0], "word": ["a", "b"], "probability": 0.9}).to_parquet(
        out / "words.parquet", index=False)
    with pytest.raises(ValueError, match="config.CHAIR"):  # no chair words: an error, not NaN in align_stats.json
        align.build("d")
    assert not (out / "official_words.parquet").exists() and not (out / "align_stats.json").exists()


def test_spot_picks_are_fixed_and_start_with_the_longest_chair_runs():
    words = "w0 u1 u2 u3 w4 u5 w6 u7 u8 w9 " + " ".join(f"u{k} w{k}" for k in range(10, 20))
    hyp = [w for w in words.split() if w.startswith("w")]
    times = [(0, 1), (3, 4), (10, 11), (12, 13)] + [(13 + k, 14 + k) for k in range(10)]
    df, _ = align.align(*frames(words, " ".join(hyp), times))
    picks = align.spot_picks(df)
    assert picks == align.spot_picks(df) and len(set(picks)) == len(picks) == 10
    assert picks[:3] == [5, 2, 7]  # middles of the 6 s run u5, the 2 s run u1-u3 and the 1 s run u7-u8
    assert not df.matched[picks].any() and (df.role[picks] == "chair").all()


def test_spot_picks_are_a_plain_sample_even_when_words_share_an_instant():
    # "a b c" were dropped by Whisper and share one instant: they stay in the pool (skipping them would drop the
    # riskiest words from the sample), so the 7 random picks are just the first 7 of one fixed shuffle
    ref = "w0 a b c w1 " + " ".join(f"u{k} v{k}" for k in range(12))
    times = [(0, 1), (1, 2)] + [(3 + 2 * k, 4 + 2 * k) for k in range(12)]
    df, _ = align.align(*frames(ref, "w0 w1 " + " ".join(f"v{k}" for k in range(12)), times))
    picks = align.spot_picks(df)
    pool = [i for i in np.flatnonzero(~df.matched.to_numpy()) if i not in picks[:3]]
    random.Random(align.SPOT_SEED).shuffle(pool)
    assert picks[3:] == pool[:7]


def test_spotcheck_needs_enough_unmatched_chair_words(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DERIVED", tmp_path)
    out = config.derived_dir("d")
    pd.DataFrame({"turn": [0], "speaker": ["X"], "role": ["chair"], "text": ["w0 u0 w1 u1 w2"]}).to_parquet(
        out / "turns.parquet", index=False)
    pd.DataFrame({"segment": 0, "start": [0.0, 1.0, 2.0], "end": [1.0, 2.0, 3.0], "word": ["w0", "w1", "w2"],
                  "probability": 0.9}).to_parquet(out / "words.parquet", index=False)
    align.build("d")
    with pytest.raises(ValueError, match="only 2 unmatched chair words"):
        align.spotcheck("d")


def test_a_nan_time_fails_the_build_before_either_file_is_written(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DERIVED", tmp_path)
    out = config.derived_dir("d")
    pd.DataFrame({"turn": [0], "speaker": ["X"], "role": ["chair"], "text": ["a x b"]}).to_parquet(
        out / "turns.parquet", index=False)
    pd.DataFrame({"segment": 0, "start": [0.0, 2.0], "end": [float("nan"), 3.0], "word": ["a", "b"],
                  "probability": 0.9}).to_parquet(out / "words.parquet", index=False)
    with pytest.raises(ValueError, match="JSON compliant"):
        align.build("d")
    assert not (out / "official_words.parquet").exists() and not (out / "align_stats.json").exists()


def test_spotcheck_saves_answers_for_the_picks_and_refuses_a_stale_alignment(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DERIVED", tmp_path / "derived")
    monkeypatch.setattr(config, "RAW", tmp_path / "raw")
    monkeypatch.setattr(record, "play", lambda *a, **k: None)
    answers = iter(["s", "y"] + ["y", "n"] * 10)  # "s" isn't an answer here: asked again
    monkeypatch.setattr(builtins, "input", lambda _: next(answers))
    out = config.derived_dir("d")
    pd.DataFrame({"turn": [0], "speaker": ["X"], "role": ["chair"],
                  "text": [" ".join(f"w{k} u{k}" for k in range(15))]}).to_parquet(out / "turns.parquet", index=False)
    words = pd.DataFrame({"segment": 0, "start": [float(k) for k in range(15)], "end": [k + 1.0 for k in range(15)],
                          "word": [f"w{k}" for k in range(15)], "probability": 0.9})
    words.to_parquet(out / "words.parquet", index=False)
    align.build("d")
    align.spotcheck("d")
    df = pd.read_parquet(out / "official_words.parquet")
    state = json.loads((out / "align_spotcheck.json").read_text())
    assert list(state["results"]) == [str(i) for i in align.spot_picks(df)]
    assert sum(r["pass"] for r in state["results"].values()) == 6
    assert state["official_words_sha256"] == fetch.sha256(out / "official_words.parquet")

    (out / "align_spotcheck.json").unlink()  # nothing answered yet, so a late check would have played a clip first
    monkeypatch.setattr(record, "play", lambda *a, **k: pytest.fail("played a clip from a stale alignment"))
    turns = pd.read_parquet(out / "turns.parquet")
    turns.assign(text=turns.text + " w15").to_parquet(out / "turns.parquet", index=False)  # transcript re-parsed
    with pytest.raises(ValueError, match="turns.parquet changed"):
        align.spotcheck("d")
    turns.to_parquet(out / "turns.parquet", index=False)
    align.check_current("d")  # back to the aligned inputs
    words.assign(end=words.end - 0.1).to_parquet(out / "words.parquet", index=False)  # re-transcribed, not re-aligned
    with pytest.raises(ValueError, match="words.parquet changed"):
        align.spotcheck("d")
    (out / "align_stats.json").unlink()
    with pytest.raises(ValueError, match="align_stats.json is missing"):
        align.check_current("d")


def load():
    if not (OUT / "official_words.parquet").exists():
        pytest.skip("not aligned yet (uv run python align.py)")
    align.check_current()  # a missing or stale align_stats.json fails here instead of skipping
    return pd.read_parquet(OUT / "official_words.parquet"), json.loads((OUT / "align_stats.json").read_text())


def fresh():
    """The alignment the current code gives for the current inputs."""
    return align.align(align.official_tokens(pd.read_parquet(OUT / "turns.parquet")),
                       align.whisper_tokens(pd.read_parquet(OUT / "words.parquet")))


def test_gate3_built_by_the_current_code_from_the_current_inputs(tmp_path, monkeypatch):
    _, s = load()
    (tmp_path / config.DATE).mkdir()
    for name in ("turns", "words"):
        shutil.copy(OUT / f"{name}.parquet", tmp_path / config.DATE)
    monkeypatch.setattr(config, "DERIVED", tmp_path)
    # same stats and the same hash of official_words.parquet: the file Steps 4-5 read is exactly what build() writes now
    assert align.build() == s


def test_gate3_chair_wer_and_matched_share():
    load()
    s = align.stats(*fresh())
    print(f"\nchair WER {s['wer_chair']:.1%}, all-turn WER {s['wer_all']:.1%} (not gated); "
          f"chair matched {s['matched_chair']:.1%}")
    assert s["wer_chair"] <= 0.10 and s["matched_chair"] >= 0.90


def test_gate3_times_never_go_backwards_and_chair_runs_are_short():
    df, _ = load()
    assert df.t_audio_start.is_monotonic_increasing and (df.t_audio_end >= df.t_audio_start).all()
    r = align.runs(df)
    other = r[r.role != "chair"].span_s
    print(f"\nlongest chair run {r[r.role == 'chair'].span_s.max():.2f} s; longest other run {other.max():.2f} s (not gated)")
    assert (r[r.role == "chair"].span_s <= align.MAX_RUN_S).all()


def test_gate3_spot_check():
    path = OUT / "align_spotcheck.json"
    if not path.exists():
        pytest.skip("spot check not done yet (uv run python align.py spotcheck)")
    df, _ = load()
    state = json.loads(path.read_text())
    assert state["official_words_sha256"] == fetch.sha256(OUT / "official_words.parquet"), "spot check is for another alignment"
    assert state["seed"] == align.SPOT_SEED and list(state["results"]) == [str(i) for i in align.spot_picks(df)]
    assert len(state["results"]) == align.SPOT_N and sum(r["pass"] for r in state["results"].values()) >= align.SPOT_PASS
