"""Step 2: transcribe audio.wav with word timings (faster-whisper) -> words.parquet + run.json.

    uv run python transcribe.py              # transcribe (downloads the model on first run, ~1.5 GB)
    uv run python transcribe.py spotcheck    # Gate 2 spot check: listen to 20 random words and mark each one
    uv run python transcribe.py --force      # re-transcribe over an existing words.parquet (its spot check goes stale)
"""
import argparse
import json
import random
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone

import pandas as pd

import config
import fetch

MODEL, DEVICE, COMPUTE_TYPE = "medium.en", "cpu", "int8"  # plan: CPU by default; GPU only if Gate 3's WER fails
MODEL_REVISION = "a29b04bd15381511a9af671baec01072039215e3"  # pinned: a new Hub revision can't silently change results
PROMPT = ("FOMC press conference. Chairman Warsh, Michelle Smith. The Committee, the federal funds rate, "
          "basis points, the SEP, the dot plot, the balance sheet, r-star, PCE inflation, the dual mandate.")
SPOT_N, SPOT_PASS, SPOT_SEED = 20, 18, 2026  # Gate 2: at least SPOT_PASS of SPOT_N words recognizable
ANSWERS = {"y": "y", "yes": "y", "n": "n", "no": "n", "s": "s", "r": "r", "replay": "r"}


def words_frame(segments):
    """Flatten faster-whisper segments into one row per word. `segments` may be lazy: iterating runs the model."""
    rows = [(i, w.start, w.end, w.word.strip(), w.probability) for i, s in enumerate(segments) for w in s.words]
    return pd.DataFrame(rows, columns=["segment", "start", "end", "word", "probability"])


def json_safe(d):
    """Strict JSON has no Infinity: write unlimited settings (e.g. max_speech_duration_s) as the string "inf"."""
    return {k: "inf" if v == float("inf") else v for k, v in d.items()}


def _progress(segments, total_s, every_s=120):
    """Pass segments through, printing how far into the audio the model is every ~2 minutes of audio."""
    started, next_at = time.monotonic(), every_s
    for s in segments:
        if s.end >= next_at:
            print(f"{s.end / 60:.1f} of {total_s / 60:.1f} min of audio after {(time.monotonic() - started) / 60:.1f} min",
                  file=sys.stderr, flush=True)
            next_at = (s.end // every_s + 1) * every_s
        yield s


def checked_audio(date):
    """(audio.wav path, its sha256, its MANIFEST entry). Refuses a file that isn't the logged capture."""
    wav = config.RAW / date / "audio.wav"
    manifest = json.loads((config.RAW / date / "MANIFEST.json").read_text())
    if "audio.wav" not in manifest:
        raise ValueError(f"{wav} is not logged in MANIFEST.json")
    sha = fetch.sha256(wav)
    if sha != manifest["audio.wav"]["sha256"]:
        raise ValueError(f"{wav} does not match its MANIFEST sha256; it changed after it was captured")
    return wav, sha, manifest["audio.wav"]


def transcribe(date=config.DATE, force=False):
    # Checks come before the model runs (a transcription takes ~17 min).
    out = config.derived_dir(date)
    if (out / "words.parquet").exists() and not force:
        raise FileExistsError(f"{out / 'words.parquet'} exists and its spot check is tied to it; use --force to replace it")
    wav, audio_sha, entry = checked_audio(date)
    if "partial" in entry:
        print(f"warning: {wav.name} is a partial capture ({entry['partial']}); run.json records this", file=sys.stderr)

    import ctranslate2
    import faster_whisper
    from faster_whisper.utils import download_model
    from faster_whisper.vad import VadOptions

    model_path = download_model(MODEL, revision=MODEL_REVISION)
    model = faster_whisper.WhisperModel(model_path, device=DEVICE, compute_type=COMPUTE_TYPE)
    vad = VadOptions()  # passed explicitly, so run.json records exactly what was used
    started = time.monotonic()
    segments, info = model.transcribe(str(wav), language="en", word_timestamps=True, vad_filter=True,
                                      vad_parameters=vad, initial_prompt=PROMPT)
    words = words_frame(_progress(segments, info.duration))  # the model actually runs here, so this is what's timed
    runtime = time.monotonic() - started
    words.to_parquet(out / "words.parquet", index=False)
    run = {"faster_whisper": faster_whisper.__version__, "ctranslate2": ctranslate2.__version__,
           "model": MODEL, "model_revision": MODEL_REVISION,
           "device": DEVICE, "compute_type": COMPUTE_TYPE, "language": "en", "word_timestamps": True,
           "initial_prompt": PROMPT, "vad_filter": True, "vad_parameters": json_safe(asdict(vad)),
           "audio": {"file": "audio.wav", "sha256": audio_sha, "seconds": round(info.duration, 3),
                     **({"partial": entry["partial"]} if "partial" in entry else {})},
           "speech_seconds_after_vad": round(info.duration_after_vad, 3),
           "words": len(words), "words_sha256": fetch.sha256(out / "words.parquet"), "runtime_s": round(runtime, 1),
           "audio_seconds_per_compute_second": round(info.duration / runtime, 2),
           "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    fetch.write_atomic(out / "run.json", json.dumps(run, indent=2, allow_nan=False) + "\n")
    return run


def spot_sample(words, n=SPOT_N, seed=SPOT_SEED, exclude=()):
    """The next n word indices from one fixed shuffle, skipping `exclude` (words redrawn as not the chair's)."""
    order = list(range(len(words)))
    random.Random(seed).shuffle(order)
    excluded = set(exclude)
    return [i for i in order if i not in excluded][:n]


def spotcheck(date=config.DATE):
    """Gate 2: play each sampled word; y = recognizable, n = not, s = not the chair speaking (redraw). Saved as you go.
    Results belong to one transcript and one seed: if either changes, the old answers are set aside and it starts over."""
    from record import play

    out = config.derived_dir(date)
    words = pd.read_parquet(out / "words.parquet")
    words_sha = fetch.sha256(out / "words.parquet")
    wav = config.RAW / date / "audio.wav"
    path = out / "spotcheck.json"
    state = json.loads(path.read_text()) if path.exists() else None
    if state is not None and (state.get("words_sha256"), state.get("seed")) != (words_sha, SPOT_SEED):
        stale = path.with_name(f"spotcheck.stale.{str(state.get('words_sha256'))[:12]}.json")  # one per old transcript
        path.replace(stale)
        print(f"words.parquet or the seed changed since the last spot check: starting over (old answers in {stale.name})")
        state = None
    state = state or {"seed": SPOT_SEED, "words_sha256": words_sha, "results": {}, "redrawn": []}
    while todo := [i for i in spot_sample(words, exclude=state["redrawn"]) if str(i) not in state["results"]]:
        i = todo[0]
        w = words.iloc[i]
        while True:
            play(wav, w.start, w.end)
            ans = ANSWERS.get(input(f"word {i}: {w.word!r} at {w.start:.2f}-{w.end:.2f}s  "
                                    "[y]es / [n]o / [s] not the chair / [r]eplay: ").strip().lower())
            if ans in ("y", "n", "s"):
                break
            if ans != "r":
                print("  type y, n, s or r")
        if ans == "s":
            state["redrawn"].append(i)
        else:
            state["results"][str(i)] = {"word": w.word, "start": float(w.start), "end": float(w.end), "pass": ans == "y"}
        fetch.write_atomic(path, json.dumps(state, indent=2) + "\n")
    passed = sum(r["pass"] for r in state["results"].values())
    print(f"{passed}/{len(state['results'])} recognizable (gate: at least {SPOT_PASS}/{SPOT_N}); "
          f"redrawn {len(state['redrawn'])}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", choices=["spotcheck"], help="run the Gate 2 spot check instead of transcribing")
    ap.add_argument("--date", default=config.DATE, help="event date YYYY-MM-DD (default %(default)s)")
    ap.add_argument("--force", action="store_true", help="replace an existing words.parquet; its spot check goes stale")
    args = ap.parse_args(argv)
    if args.command == "spotcheck":
        spotcheck(args.date)
    else:
        print(json.dumps(transcribe(args.date, args.force), indent=2))


if __name__ == "__main__":
    main()
