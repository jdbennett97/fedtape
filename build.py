"""Step 7: one command from the raw files to the replay page.

    uv run python build.py                  # check data/raw/<date>/, rebuild data/derived/<date>/, compare, serve
    uv run python build.py --no-app         # the same, without starting the page
    uv run python build.py check            # only check the raw files against MANIFEST.json
    uv run python build.py summary          # print the summary of what's in data/derived/<date>/ now
    uv run python build.py summary --save-reference   # write it to data/summary/<date>.json (refuses to overwrite)
    uv run python build.py cache            # once per event: log Step 2's outputs in the raw folder

The build:
1. checks every file in data/raw/<date>/ against MANIFEST.json (size and sha256; about 15 s, the 13.4 GB IEX file
   included) and stops on any mismatch, missing file or file the manifest doesn't list;
2. copies the cached transcription (words.parquet with its run.json and the Gate 2 spot check) from the raw folder
   into data/derived/<date>/: Whisper isn't bit-for-bit reproducible across machines and takes ~17 min, so its words
   are a logged input, like the hand readings;
3. runs each step's build in order: transcript.py, align.py, anchor.py, iex.py (the decode: 15-20 minutes for six funds), bars.py;
4. writes build_summary.json (row counts, chair match, the anchor, every move to 4 decimals) and compares it with the
   committed reference, data/summary/<date>.json, listing every difference;
5. starts the replay page (app.py) if everything matched.
"""
import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

import pandas as pd

import align
import anchor
import app
import bars
import config
import fetch
import iex
import transcript
from instruments import INSTRUMENTS

SUMMARY_DIR = config.ROOT / "data/summary"
CACHED = ("words.parquet", "run.json", "spotcheck.json")  # Step 2's outputs, kept in the raw folder
TRANSIENT = (".part", ".lock", ".tmp")  # an unfinished download or a MANIFEST write in progress
DIGITS = 4
TOLERANCE = 1.5 * 10**-DIGITS  # one unit in the last kept digit: a rounding-boundary flip between machines


# ---------------------------------------------------------------- 1. raw files against MANIFEST.json

def check_raw(date, log=print):
    """Every problem with data/raw/<date>/ as a line of text; an empty list means every file is the logged one."""
    raw = config.RAW / date
    if not (raw / "MANIFEST.json").exists():
        return [f"{raw / 'MANIFEST.json'} is missing"]
    manifest = json.loads((raw / "MANIFEST.json").read_text())
    disk = {p.name for p in raw.iterdir()
            if p.is_file() and p.name != "MANIFEST.json" and not p.name.endswith(TRANSIENT)}
    problems = [f"{name}: missing (listed in MANIFEST.json)" for name in sorted(set(manifest) - disk)]
    problems += [f"{name}: not listed in MANIFEST.json" for name in sorted(disk - set(manifest))]
    for name in sorted(set(manifest) & disk, key=lambda n: (raw / n).stat().st_size):  # small files first
        entry, size = manifest[name], (raw / name).stat().st_size
        if "bytes" in entry and size != entry["bytes"]:
            problems.append(f"{name}: {size:,} bytes, MANIFEST.json says {entry['bytes']:,}")
            continue
        if size > 1 << 30:
            log(f"  hashing {name} ({size / 1e9:.1f} GB)...")
        if fetch.sha256(raw / name) != entry["sha256"]:
            problems.append(f"{name}: sha256 differs from MANIFEST.json")
    return problems


# ---------------------------------------------------------------- 2-3. the rebuild

def place_cached(date):
    """Copy Step 2's cached outputs into data/derived/<date>/. An existing copy must be identical: the Gate 2 spot
    check is tied to that exact words.parquet, so a different one is never overwritten."""
    raw, out = config.RAW / date, config.derived_dir(date)
    if not (raw / "words.parquet").exists():
        raise FileNotFoundError(f"{raw / 'words.parquet'} is missing: the build uses the logged transcription")
    for name in CACHED:
        src, dst = raw / name, out / name
        if not src.exists():
            continue
        if dst.exists():
            if fetch.sha256(dst) != fetch.sha256(src):
                raise FileExistsError(f"{dst} differs from the cached {src}; move it aside to rebuild from the cache")
            continue
        shutil.copyfile(src, dst)


def cache_transcription(date):
    """Once per event, after transcribe.py (and its spot check): copy Step 2's outputs into the raw folder and log
    each in MANIFEST.json, so later builds use these exact words. Write-once, like every raw file."""
    raw, out = fetch.raw_dir(date), config.DERIVED / date
    if not (out / "words.parquet").exists():
        raise FileNotFoundError(f"{out / 'words.parquet'} is missing: run transcribe.py first")
    todo = [name for name in CACHED if (out / name).exists()]
    for name in todo:  # all checks before any copy
        if (raw / name).exists():
            raise FileExistsError(f"{raw / name} exists; raw files are write-once")
    copied = []
    for name in todo:
        shutil.copyfile(out / name, raw / name)
        fetch.record(date, name, sha256=fetch.sha256(raw / name), bytes=(raw / name).stat().st_size,
                     source=f"cached from data/derived/{date}/ (transcribe.py, Step 2); see run.json",
                     fetched_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        copied.append(raw / name)
    return copied


STEPS = [
    ("transcript.py: turns from the Fed's PDF", lambda d: transcript.build(d)),
    ("cached transcription (words.parquet)", lambda d: place_cached(d)),
    ("align.py: official words pinned to Whisper's times", lambda d: align.build(d)),
    ("anchor.py: audio time to UTC from the networks' clocks", lambda d: anchor.build(d)),
    ("iex.py: decode the IEX TOPS file (15-20 minutes for six funds)", lambda d: iex.build(d)),
    ("bars.py: 1-second bars and moves", lambda d: bars.build(d)),
]


def rebuild(date, log=print):
    for name, step in STEPS:
        started = time.monotonic()
        log(f"- {name}")
        step(date)
        log(f"  done in {time.monotonic() - started:.1f} s")


# ---------------------------------------------------------------- 4. the summary and the comparison

def num(x):
    """A float rounded to DIGITS decimals, or None for NaN (JSON has no NaN)."""
    x = float(x)
    return None if math.isnan(x) else round(x, DIGITS) + 0.0  # + 0.0: -0.0 prints as 0.0


def iso_ms(t):
    return pd.Timestamp(t).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


MOVE_NUMBERS = ("move_c", "move_bp", "move_lo_c", "move_hi_c", "trade_move_c")
MOVE_FLAGS = ("stale", "wide", "below_anchor_resolution", "crosses_next_turn", "trade_stale")


def move_records(m):
    return [{"turn": int(r["turn"]), "h_s": int(r["h_s"]), "t0_utc": iso_ms(r["t0"]),
             **{k: num(r[k]) for k in MOVE_NUMBERS}, **{k: bool(r[k]) for k in MOVE_FLAGS}, "reason": r["reason"]}
            for r in m.sort_values(["turn", "h_s"]).to_dict("records")]


def parquet_names(date):
    names = ["turns.parquet", "words.parquet", "official_words.parquet"]
    for sym, src in INSTRUMENTS.items():
        names += [p.name for p in bars.READERS[src].paths(sym, date).values()]
        names += [f"bars_{sym}.parquet", f"moves_{sym}.parquet"]
    return names


def check_current(date):
    """Raise unless every derived file the summary reads was built from the current inputs: official words from the
    current turns and words, anchor.json from the current readings and words, and bars and moves from the current
    anchor, words and decoded quotes and trades (the page's own check)."""
    align.check_current(date)
    a = json.loads((config.DERIVED / date / "anchor.json").read_text())
    current = {name: fetch.sha256(p) if p.exists() else None for name, p in anchor.input_paths(date).items()}
    changed = sorted(name for name in current if (a.get("inputs") or {}).get(name) != current[name])
    if changed:
        raise ValueError(f"anchor.json was built from older inputs ({', '.join(changed)} changed since): "
                         "re-run `uv run python anchor.py`, then bars.py")
    app.check_built(date, INSTRUMENTS)


def summary(date):
    """What a build produced, in a form two builds can be compared by: row counts, the alignment, the anchor and
    every move to DIGITS decimals. Shows price moves, so it carries the IEX citation (Gate 7). Refuses derived files
    that are out of date with each other (check_current)."""
    check_current(date)
    out = config.DERIVED / date
    words = pd.read_parquet(out / "official_words.parquet")
    chair = words[words.role == "chair"]
    a = json.loads((out / "anchor.json").read_text())
    return {
        "date": date,
        "prices": {"source": "IEX HIST (IEX-only: IEX's own quotes and trades, not the NBBO)",
                   "citation": app.IEX_LINE, "terms": app.IEX_TERMS},
        "rows": {name: len(pd.read_parquet(out / name)) for name in parquet_names(date)},
        "align": {"chair_tokens": len(chair), "chair_matched_pct": num(100 * chair.matched.mean()),
                  "all_matched_pct": num(100 * words.matched.mean())},
        "anchor": {"air_t0_utc": a["air_t0_utc"], "uncertainty_s": num(a["uncertainty_s"]),
                   "room_t0_window_utc": a["room_t0_window_utc"], "good_day_air_et": a["good_day_air_et"],
                   "gate_passes": bool(a.get("gate")) and all(a["gate"].values())},
        "moves": {sym: move_records(pd.read_parquet(out / f"moves_{sym}.parquet")) for sym in INSTRUMENTS},
    }


def as_json(s):
    return json.dumps(s, indent=2, sort_keys=True, allow_nan=False) + "\n"


def compare(got, want, path=""):
    """Every difference between two summaries, as 'path: this build, reference' lines. Floats may differ by one unit
    in the last kept digit (TOLERANCE); every real change here is far bigger (moves come in half cents)."""
    if isinstance(got, dict) and isinstance(want, dict):
        out = []
        for k in sorted(set(got) | set(want)):
            p = f"{path}.{k}" if path else k
            if k not in got:
                out.append(f"{p}: missing from this build")
            elif k not in want:
                out.append(f"{p}: not in the reference")
            else:
                out += compare(got[k], want[k], p)
        return out
    if isinstance(got, list) and isinstance(want, list):
        if len(got) != len(want):
            return [f"{path}: {len(got)} items, the reference has {len(want)}"]
        return [d for i, (g, w) in enumerate(zip(got, want)) for d in compare(g, w, f"{path}[{i}]")]
    if type(got) is float and type(want) is float and abs(got - want) <= TOLERANCE:
        return []
    return [] if got == want and type(got) is type(want) else [f"{path}: {got!r}, reference {want!r}"]


def reference_path(date):
    return SUMMARY_DIR / f"{date}.json"


def save_reference(date):
    path = reference_path(date)
    if path.exists():
        raise FileExistsError(f"{path} exists; delete it first if the reference build really changed")
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    fetch.write_atomic(path, as_json(summary(date)))
    return path


def check_against_reference(date):
    """(differences, reference path). Writes this build's summary next to its files first."""
    got = json.loads(as_json(summary(date)))  # through JSON, as the reference was
    fetch.write_atomic(config.derived_dir(date) / "build_summary.json", as_json(got))
    path = reference_path(date)
    if not path.exists():
        return None, path
    return compare(got, json.loads(path.read_text())), path


# ---------------------------------------------------------------- the command

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", choices=["check", "summary", "cache"],
                    help="only check the raw files; only summarize; or cache a new transcription in the raw folder")
    ap.add_argument("--date", default=config.DATE, help="event date YYYY-MM-DD (default %(default)s)")
    ap.add_argument("--no-app", action="store_true", help="don't start the replay page after the build")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--save-reference", action="store_true", help="with summary: write data/summary/<date>.json")
    args = ap.parse_args(argv)
    if args.save_reference and args.command != "summary":
        ap.error("--save-reference goes with the summary command")

    if args.command == "summary":
        print(save_reference(args.date) if args.save_reference else as_json(summary(args.date)).rstrip())
        return 0
    if args.command == "cache":
        for path in cache_transcription(args.date):
            print(f"cached and logged {path}")
        return 0

    print(f"Checking data/raw/{args.date}/ against MANIFEST.json")
    problems = check_raw(args.date)
    for p in problems:
        print(f"  MISMATCH {p}")
    if problems:
        print(f"{len(problems)} problem(s): the raw files aren't the logged ones, so nothing was built.")
        return 1
    print("  every file matches its sha256")
    if args.command == "check":
        return 0

    started = time.monotonic()
    print(f"Rebuilding data/derived/{args.date}/")
    rebuild(args.date)
    print(f"Rebuilt in {(time.monotonic() - started) / 60:.1f} min")

    diffs, ref = check_against_reference(args.date)
    if diffs is None:
        print(f"No reference summary at {ref}; this build's is in data/derived/{args.date}/build_summary.json")
    elif diffs:
        for d in diffs:
            print(f"  DIFFERS {d}")
        print(f"{len(diffs)} difference(s) from {ref.relative_to(config.ROOT).as_posix()}; the page was not started.")
        return 1
    else:
        print(f"The summary equals the reference ({ref.relative_to(config.ROOT).as_posix()}).")

    if args.no_app:
        return 0
    print(f"Starting the replay page: http://127.0.0.1:{args.port} (Ctrl+C stops it)")
    return subprocess.run([sys.executable, str(config.ROOT / "app.py"), "--date", args.date,
                           "--port", str(args.port)]).returncode


if __name__ == "__main__":
    sys.exit(main())
