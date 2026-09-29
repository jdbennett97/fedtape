"""Listening spot checks (Gates 2 and 3): play a clip, ask, and keep the answers tied to one input and seed."""
import json

import fetch
import record

ANSWERS = {"y": "y", "yes": "y", "n": "n", "no": "n", "s": "s", "r": "r", "replay": "r"}


def load(path, **identity):
    """The answers saved at `path` if they were made for this identity (the input's sha256 and the seed), else a
    fresh state. Answers made for anything else are moved to <name>.stale.<first identity value>.json, not lost."""
    state = json.loads(path.read_text()) if path.exists() else None
    if state is not None and any(state.get(k) != v for k, v in identity.items()):
        stale = path.with_name(f"{path.stem}.stale.{str(state.get(next(iter(identity))))[:12]}.json")
        path.replace(stale)  # replace, not rename: rename onto an existing file fails on Windows
        print(f"{path.name} was made for another input or seed: starting over (old answers in {stale.name})")
        state = None
    return state or {**identity, "results": {}}


def save(path, state):
    fetch.write_atomic(path, json.dumps(state, indent=2) + "\n")


def ask(wav, t0, t1, prompt, choices):
    """Play seconds [t0, t1] of `wav`, then ask until the answer is one of `choices` (letters); r replays."""
    while True:
        record.play(wav, t0, t1)
        ans = ANSWERS.get(input(prompt).strip().lower())
        if ans is not None and ans in choices:
            return ans
        if ans != "r":
            print(f"  type {', '.join(choices)} or r")
