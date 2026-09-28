"""Step 2: transcribe audio.wav with word timings (faster-whisper) -> words.parquet + run.json.

    uv run python transcribe.py              # transcribe (downloads the model on first run, ~1.5 GB)
    uv run python transcribe.py spotcheck    # Gate 2 spot check: listen to 20 random words and mark each one
"""
import hashlib
import json
import random
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone

import pandas as pd

import config

MODEL, DEVICE, COMPUTE_TYPE = "medium.en", "cpu", "int8"  # plan: CPU by default; GPU only if Gate 3's WER fails
MODEL_REVISION = "a29b04bd15381511a9af671baec01072039215e3"  # pinned: a new Hub revision can't silently change results
PROMPT = ("FOMC press conference. Chairman Warsh, Michelle Smith. The Committee, the federal funds rate, "
          "basis points, the SEP, the dot plot, the balance sheet, r-star, PCE inflation, the dual mandate.")
SPOT_N, SPOT_SEED = 20, 2026


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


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


def transcribe(date=config.DATE):
    import ctranslate2
    import faster_whisper
    from faster_whisper.utils import download_model
    from faster_whisper.vad import VadOptions

    # Check the input before the model runs (a transcription takes ~17 min): the file must be the logged capture.
    wav = config.RAW / date / "audio.wav"
    manifest = json.loads((config.RAW / date / "MANIFEST.json").read_text())
    if "audio.wav" not in manifest:
        raise ValueError(f"{wav} is not logged in MANIFEST.json")
    audio_sha = sha256(wav)
    if audio_sha != manifest["audio.wav"]["sha256"]:
        raise ValueError(f"{wav} does not match its MANIFEST sha256; it changed after it was captured")

    model_path = download_model(MODEL, revision=MODEL_REVISION)
    model = faster_whisper.WhisperModel(model_path, device=DEVICE, compute_type=COMPUTE_TYPE)
    vad = VadOptions()  # passed explicitly, so run.json records exactly what was used
    started = time.monotonic()
    segments, info = model.transcribe(str(wav), language="en", word_timestamps=True, vad_filter=True,
                                      vad_parameters=vad, initial_prompt=PROMPT)
    words = words_frame(_progress(segments, info.duration))  # the model actually runs here, so this is what's timed
    runtime = time.monotonic() - started
    out = config.derived_dir(date)
    words.to_parquet(out / "words.parquet", index=False)
    run = {"faster_whisper": faster_whisper.__version__, "ctranslate2": ctranslate2.__version__,
           "model": MODEL, "model_revision": MODEL_REVISION,
           "device": DEVICE, "compute_type": COMPUTE_TYPE, "language": "en", "word_timestamps": True,
           "initial_prompt": PROMPT, "vad_filter": True, "vad_parameters": json_safe(asdict(vad)),
           "audio": {"file": "audio.wav", "sha256": audio_sha, "seconds": round(info.duration, 3)},
           "speech_seconds_after_vad": round(info.duration_after_vad, 3),
           "words": len(words), "words_sha256": sha256(out / "words.parquet"), "runtime_s": round(runtime, 1),
           "audio_seconds_per_compute_second": round(info.duration / runtime, 2),
           "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (out / "run.json").write_text(json.dumps(run, indent=2, allow_nan=False) + "\n")
    return run


def spot_sample(words, n=SPOT_N, seed=SPOT_SEED, exclude=()):
    """The next n word indices from one fixed shuffle, skipping `exclude` (words redrawn as not the chair's)."""
    order = list(range(len(words)))
    random.Random(seed).shuffle(order)
    excluded = set(exclude)
    return [i for i in order if i not in excluded][:n]


def spotcheck(date=config.DATE):
    """Gate 2: play each sampled word; y = recognizable, n = not, s = not the chair speaking (redraw). Saved as you go.
    Results belong to one transcript: if words.parquet changes, the old answers are set aside and it starts over."""
    from record import play

    out = config.derived_dir(date)
    words = pd.read_parquet(out / "words.parquet")
    words_sha = sha256(out / "words.parquet")
    wav = config.RAW / date / "audio.wav"
    path = out / "spotcheck.json"
    state = json.loads(path.read_text()) if path.exists() else None
    if state is not None and state.get("words_sha256") != words_sha:
        path.rename(path.with_name("spotcheck.stale.json"))
        print("words.parquet changed since the last spot check: starting over (old answers in spotcheck.stale.json)")
        state = None
    state = state or {"seed": SPOT_SEED, "words_sha256": words_sha, "results": {}, "redrawn": []}
    while todo := [i for i in spot_sample(words, exclude=state["redrawn"]) if str(i) not in state["results"]]:
        i = todo[0]
        w = words.iloc[i]
        while True:
            play(wav, w.start, w.end)
            ans = input(f"word {i}: {w.word!r} at {w.start:.2f}-{w.end:.2f}s  [y]es / [n]o / [s] not the chair / [r]eplay: ")
            ans = ans.strip().lower()[:1]
            if ans in ("y", "n", "s"):
                break
            if ans != "r":
                print("  type y, n, s or r")
        if ans == "s":
            state["redrawn"].append(i)
        else:
            state["results"][str(i)] = {"word": w.word, "start": float(w.start), "end": float(w.end), "pass": ans == "y"}
        path.write_text(json.dumps(state, indent=2) + "\n")
    passed = sum(r["pass"] for r in state["results"].values())
    print(f"{passed}/{len(state['results'])} recognizable (gate: at least 18/20); redrawn {len(state['redrawn'])}")


if __name__ == "__main__":
    if sys.argv[1:] == ["spotcheck"]:
        spotcheck()
    else:
        print(json.dumps(transcribe(), indent=2))
