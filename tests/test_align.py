"""Step 3 / Gate 3."""
import builtins
import json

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


def test_spot_picks_are_fixed_and_start_with_the_longest_chair_runs():
    words = "w0 u1 u2 u3 w4 u5 w6 u7 u8 w9 " + " ".join(f"u{k} w{k}" for k in range(10, 20))
    hyp = [w for w in words.split() if w.startswith("w")]
    times = [(0, 1), (3, 4), (10, 11), (12, 13)] + [(13 + k, 14 + k) for k in range(10)]
    df, _ = align.align(*frames(words, " ".join(hyp), times))
    picks = align.spot_picks(df)
    assert picks == align.spot_picks(df) and len(set(picks)) == len(picks) == 10
    assert picks[:3] == [5, 2, 7]  # middles of the 6 s run u5, the 2 s run u1-u3 and the 1 s run u7-u8
    assert not df.matched[picks].any() and (df.role[picks] == "chair").all()


def test_spotcheck_saves_answers_for_the_picks(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DERIVED", tmp_path / "derived")
    monkeypatch.setattr(config, "RAW", tmp_path / "raw")
    monkeypatch.setattr(record, "play", lambda *a, **k: None)
    answers = iter(["s", "y"] + ["y", "n"] * 10)  # "s" isn't an answer here: asked again
    monkeypatch.setattr(builtins, "input", lambda _: next(answers))
    words = " ".join(f"w{k} u{k}" for k in range(15))
    df, _ = align.align(*frames(words, " ".join(f"w{k}" for k in range(15))))
    out = config.derived_dir("d")
    df.to_parquet(out / "official_words.parquet", index=False)
    align.spotcheck("d")
    state = json.loads((out / "align_spotcheck.json").read_text())
    assert list(state["results"]) == [str(i) for i in align.spot_picks(df)]
    assert sum(r["pass"] for r in state["results"].values()) == 6
    assert state["official_words_sha256"] == fetch.sha256(out / "official_words.parquet")


def load():
    try:
        return pd.read_parquet(OUT / "official_words.parquet"), json.loads((OUT / "align_stats.json").read_text())
    except FileNotFoundError:
        pytest.skip("not aligned yet (uv run python align.py)")


def test_gate3_built_from_the_current_inputs():
    _, s = load()
    for name in ("turns", "words", "official_words"):
        assert s[f"{name}_sha256"] == fetch.sha256(OUT / f"{name}.parquet"), name


def test_gate3_chair_wer_and_matched_share():
    load()
    df, ops = align.align(align.official_tokens(pd.read_parquet(OUT / "turns.parquet")),
                          align.whisper_tokens(pd.read_parquet(OUT / "words.parquet")))  # recomputed, not read back
    s = align.stats(df, ops)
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
    assert sum(r["pass"] for r in state["results"].values()) >= align.SPOT_PASS
