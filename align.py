"""Step 3: pin the official transcript's words to Whisper's timings -> official_words.parquet + align_stats.json.

    uv run python align.py              # align (a few seconds) and print the Gate 3 numbers
    uv run python align.py spotcheck    # Gate 3 spot check: are 10 unmatched chair words heard within ±1 s?

Both sides go through normalize(), then difflib.SequenceMatcher pairs the tokens. A matched official token takes its
Whisper word's times. A run of unmatched tokens is spread evenly between its matched neighbors ("interpolated").
Tokens before the first match or after the last are pinned to it ("clamped"). matched=False for both.

When Whisper drops words (usually a repeat or false start), it gives their audio to a neighboring word, so the dropped
tokens sit in a ~0 s gap at the boundary; they were said somewhere between the previous matched word's start and the
next one's end. (Sharing the longer neighbor's time instead was tried and dropped: of the 20 Sep 16 chair runs it
changed, 10 got better, 3 worse and 7 unclear, and it moved matched words up to 1.4 s off Whisper's times.)
"""
import argparse
import difflib
import json
import random
import re
import unicodedata

import numpy as np
import pandas as pd

import config
import fetch

NUMBERS = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten".split())}
TOKEN = re.compile(r"[a-z0-9]+(?:['/][a-z0-9]+)*")  # keeps "it's" and "1/4" whole
MAX_RUN_S = 5.0  # Gate 3: no interpolated run within a chair turn spans more than this
SPOT_N, SPOT_PASS, SPOT_SEED, SPOT_RUNS = 10, 9, 2026, 3  # Gate 3: the middles of the 3 longest runs + 7 random
INPUTS = ("turns", "words", "official_words")  # the files whose hashes align_stats.json records


def normalize(text):
    """Lowercase tokens without punctuation, the same rules for both sides: "4-1/4 Percent," -> ["4", "1/4", "percent"].
    Hyphens, dashes and decimal points split ("4.1" -> "4", "1", as Whisper writes it as two words); "U.S." -> "us";
    "%" -> "percent"; zero to ten -> digits; accent marks are dropped ("José" -> "jose"; NFD, so "½" or "¹" are not
    turned into digits); bracketed notes such as "[inaudible]" are dropped."""
    s = "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c))
    s = re.sub(r"\[[^\]]*\]", " ", s.lower().replace("’", "'").replace("%", " percent "))
    s = re.sub(r"(?<=[a-z])\.(?=[a-z])", "", s)
    s = re.sub(r"[—–-]|(?<=\d)\.(?=\d)", " ", s)
    return [NUMBERS.get(t, t) for t in TOKEN.findall(s)]


def official_tokens(turns):
    rows = [(t.turn, t.speaker, t.role, tok) for t in turns.itertuples() for tok in normalize(t.text)]
    return pd.DataFrame(rows, columns=["turn", "speaker", "role", "word"])


def whisper_tokens(words):
    """One row per token; a word that splits (e.g. "4-1/4") gives each of its tokens the word's times."""
    rows = [(w.start, w.end, tok) for w in words.itertuples() for tok in normalize(w.word)]
    return pd.DataFrame(rows, columns=["start", "end", "word"])


def align(official, whisper):
    """-> (official plus t_audio_start, t_audio_end, matched, method; the SequenceMatcher opcodes)."""
    ops = difflib.SequenceMatcher(None, official.word.tolist(), whisper.word.tolist(), autojunk=False).get_opcodes()
    n = len(official)
    start, end = np.full(n, np.nan), np.full(n, np.nan)
    for tag, i1, i2, j1, j2 in ops:
        if tag == "equal":
            start[i1:i2], end[i1:i2] = whisper.start.values[j1:j2], whisper.end.values[j1:j2]
    matched = ~np.isnan(start)
    hits = np.flatnonzero(matched)
    if len(hits) == 0:
        raise ValueError("no official word matches the transcription")
    method = np.where(matched, "matched", "interpolated").astype(object)
    first, last = hits[0], hits[-1]
    start[:first] = end[:first] = start[first]
    start[last + 1:] = end[last + 1:] = end[last]
    method[:first] = method[last + 1:] = "clamped"
    for a, b in zip(hits[:-1], hits[1:]):
        if b - a > 1:  # tokens a+1 .. b-1 are unmatched: spread them evenly from a's end to b's start
            t1 = start[b]
            edges = np.linspace(min(end[a], t1), t1, b - a)  # min: times can't go backwards if Whisper words overlap
            start[a + 1:b], end[a + 1:b] = edges[:-1], edges[1:]
    return official.assign(t_audio_start=start, t_audio_end=end, matched=matched, method=method), ops


def token_errors(ops, n):
    """Edits charged to each official token: a substitution or deletion to its own token, an insertion to the token
    before it. Summed over any set of tokens and divided by its size, this is that set's WER."""
    err = np.zeros(n, dtype=int)
    for tag, i1, i2, j1, j2 in ops:
        if tag in ("replace", "delete"):
            err[i1:i2] += 1
        extra = (j2 - j1) - (i2 - i1) if tag in ("replace", "insert") else 0
        if extra > 0:
            err[max(i2 - 1, 0)] += extra
    return err


def runs(df):
    """Runs of consecutive interpolated tokens, split at turn boundaries: turn, role, first, last, tokens, span_s."""
    interp, turn = (df.method == "interpolated").to_numpy(), df.turn.to_numpy()
    new = np.r_[True, (interp[1:] != interp[:-1]) | (turn[1:] != turn[:-1])]
    g = pd.DataFrame({"run": np.cumsum(new), "row": np.arange(len(df))})[interp].groupby("run").row
    first, last = g.min().to_numpy(), g.max().to_numpy()
    return pd.DataFrame({"turn": turn[first], "role": df.role.to_numpy()[first], "first": first, "last": last,
                         "tokens": last - first + 1,
                         "span_s": df.t_audio_end.to_numpy()[last] - df.t_audio_start.to_numpy()[first]})


def stats(df, ops):
    err, chair = token_errors(ops, len(df)), (df.role == "chair").to_numpy()
    if not chair.any():
        raise ValueError(f"no chair words: is config.CHAIR ({config.CHAIR!r}) the label this transcript uses?")
    r = runs(df)
    chair_runs, other_runs = r[r.role == "chair"].span_s, r[r.role != "chair"].span_s
    return {"tokens": len(df), "chair_tokens": int(chair.sum()),
            "wer_chair": round(float(err[chair].sum() / chair.sum()), 4),
            "wer_all": round(float(err.sum() / len(df)), 4),
            "matched_chair": round(float(df.matched[chair].mean()), 4),
            "matched_all": round(float(df.matched.mean()), 4),
            "clamped": int((df.method == "clamped").sum()),
            "longest_chair_run_s": round(float(chair_runs.max()), 2) if len(chair_runs) else 0.0,
            "chair_runs_over_max": int((chair_runs > MAX_RUN_S).sum()),
            "longest_other_run_s": round(float(other_runs.max()), 2) if len(other_runs) else 0.0,
            "times_never_decrease": bool(df.t_audio_start.is_monotonic_increasing
                                         and (df.t_audio_end >= df.t_audio_start).all())}


def build(date=config.DATE):
    out = config.derived_dir(date)
    df, ops = align(official_tokens(pd.read_parquet(out / "turns.parquet")),
                    whisper_tokens(pd.read_parquet(out / "words.parquet")))
    s = stats(df, ops)
    json.dumps(s, allow_nan=False)  # bad stats (no chair words, NaN) fail here, before either file is written;
    df.to_parquet(out / "official_words.parquet", index=False)  # a crash between the two writes is caught by check_current
    s |= {f"{name}_sha256": fetch.sha256(out / f"{name}.parquet") for name in INPUTS}
    fetch.write_atomic(out / "align_stats.json", json.dumps(s, indent=2, allow_nan=False) + "\n")
    return s


def check_current(date=config.DATE):
    """Raise unless official_words.parquet is the one align.py last built, from the current turns and words."""
    out = config.DERIVED / date
    path = out / "align_stats.json"
    s = json.loads(path.read_text()) if path.exists() else {}
    changed = [name for name in INPUTS if not (out / f"{name}.parquet").exists()
               or s.get(f"{name}_sha256") != fetch.sha256(out / f"{name}.parquet")]
    if changed:
        raise ValueError(f"{', '.join(changed)}.parquet changed (or align_stats.json is missing) since align.py last "
                         "ran: re-run `uv run python align.py`")


def spot_picks(df, n=SPOT_N, seed=SPOT_SEED, longest=SPOT_RUNS):
    """Row numbers to hear: the middle token of each of the `longest` longest chair runs, then random unmatched chair
    tokens from one fixed shuffle. Two picks can be pinned at one instant (a dropped repeat's tokens share it); each is
    still its own word, and skipping them would take the riskiest words out of the sample."""
    r = runs(df)
    top = r[r.role == "chair"].nlargest(longest, "span_s")
    picks = [int(m) for m in (top["first"] + top["last"]) // 2]
    pool = [int(i) for i in np.flatnonzero((df.role == "chair").to_numpy() & ~df.matched.to_numpy()) if i not in picks]
    random.Random(seed).shuffle(pool)
    return picks + pool[:n - len(picks)]


def spotcheck(date=config.DATE):
    """Gate 3: for each pick, hear 1 s either side of its pinned time; y = the word is in the clip. Saved as you go."""
    import spot

    check_current(date)  # never play an alignment built from an older transcript
    out = config.derived_dir(date)
    df = pd.read_parquet(out / "official_words.parquet")
    wav = config.RAW / date / "audio.wav"
    path = out / "align_spotcheck.json"
    state = spot.load(path, official_words_sha256=fetch.sha256(out / "official_words.parquet"), seed=SPOT_SEED)
    picks = spot_picks(df)
    if len(picks) < SPOT_N:
        raise ValueError(f"only {len(picks)} unmatched chair words: the Gate 3 spot check needs {SPOT_N}")
    for i in picks:
        if str(i) in state["results"]:
            continue
        w = df.iloc[i]
        t = (w.t_audio_start + w.t_audio_end) / 2
        lo = max(0, i - 5)
        context = " ".join(f"[{x}]" if k == i else x for k, x in enumerate(df.word.iloc[lo:i + 6], lo))
        ans = spot.ask(wav, t - 1, t + 1, f"{w.method} word {i} at {t:.1f}s: ...{context}...\n"
                                          "  is the [word] in this clip? [y]es / [n]o / [r]eplay: ", "yn")
        state["results"][str(i)] = {"word": w.word, "t": float(t), "method": w.method, "pass": ans == "y"}
        spot.save(path, state)
    passed = sum(r["pass"] for r in state["results"].values())
    print(f"{passed}/{len(state['results'])} heard within ±1 s (gate: at least {SPOT_PASS}/{SPOT_N})")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", choices=["spotcheck"], help="run the Gate 3 spot check instead of aligning")
    ap.add_argument("--date", default=config.DATE, help="event date YYYY-MM-DD (default %(default)s)")
    args = ap.parse_args(argv)
    if args.command == "spotcheck":
        spotcheck(args.date)
    else:
        print(json.dumps(build(args.date), indent=2))


if __name__ == "__main__":
    main()
