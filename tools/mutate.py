"""Mutation testing: does each one-line breakage of the code fail a test?

    uv run python tools/mutate.py              # every mutant in tools/mutants.py, 4 at a time (about 5 minutes)
    uv run python tools/mutate.py A06 N04      # just these
    uv run python tools/mutate.py --jobs 8

Passing tests only mean something if they fail when the code is wrong. Each mutant (tools/mutants.py) is a copy of the
files the mutants touch, in a temporary folder outside the repo, with one change; the tests run with that folder first
on pythonpath, so they import the copy (app.py finds sync.js next to itself). The repo is never written. A caught
mutant failed some test; one that survived marks a bug the tests would miss. An unchanged copy runs first and must
pass: if it failed, every mutant would look caught (seen in Step 6b, when a test looked for a file next to the copy).
Run it on new code as you write its tests, not only at review (user decision 2026-10-06).

Exit status 1 if the control fails, a mutant no longer matches its file, or one survives that isn't in EQUIVALENT.
"""
import argparse
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from mutants import EQUIVALENT, MUTANTS, TESTS  # noqa: E402

TIMEOUT_S = 900  # a mutant that hangs the tests counts as caught: CI would fail it on its own timeout


def apply(src, old, new):
    """The source with `old` replaced by `new`, which must match exactly once; and the line it starts on."""
    n = src.count(old)
    if n != 1:
        raise ValueError(f"matches {n} places, not 1")
    return src.replace(old, new), src[:src.index(old)].count("\n") + 1


def suites(file=None):
    """The test files a mutant of `file` runs (TESTS), or for the control (None) every one of them, once each."""
    return TESTS[file] if file else list(dict.fromkeys(t for ts in TESTS.values() for t in ts))


def flat_clashes(files):
    """Names that two of `files` share: the flat copy below would silently overwrite one with the other."""
    names = [Path(f).name for f in files]
    return sorted({f for f in files if names.count(Path(f).name) > 1})


def run(mutant, work, files):
    """Copy `files` into a fresh folder under `work`, apply the mutant (None: the unchanged control), run the suites
    that use its file."""
    mid, file, old, new, what = mutant or ("control", None, None, None, "no change: must pass")
    d = work / mid
    d.mkdir()
    for f in files:
        shutil.copy(ROOT / f, d / Path(f).name)  # flat: tools/x.py is imported as x, like the rest
    line = None
    if mutant:
        try:
            out, line = apply((d / Path(file).name).read_text(encoding="utf-8"), old, new)
        except ValueError as e:
            return {"id": mid, "file": file, "what": what, "stale": str(e)}
        (d / Path(file).name).write_text(out, encoding="utf-8", newline="")
    t = time.time()
    try:
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider",
                            "-o", f"pythonpath={d.as_posix()} .", *suites(file)], cwd=ROOT, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:  # one hung mutant must not take the whole run's results with it
        return {"id": mid, "file": file, "line": line, "what": what, "caught": True,
                "by": f"timed out after {TIMEOUT_S} s", "secs": TIMEOUT_S}
    failed = re.findall(r"^(?:FAILED|ERROR) (\S+)", r.stdout + r.stderr, re.M)
    return {"id": mid, "file": file, "line": line, "what": what, "caught": r.returncode != 0,
            "by": failed[0] if failed else "", "secs": round(time.time() - t, 1)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="*", help="mutant ids to run (default: all)")
    ap.add_argument("--jobs", type=int, default=4, help="mutants run at once (default %(default)s)")
    args = ap.parse_args(argv)
    known = {m[0] for m in MUTANTS}
    unknown = set(args.ids) - known
    if unknown:
        sys.exit(f"no such mutant: {', '.join(sorted(unknown))}")
    todo = [m for m in MUTANTS if not args.ids or m[0] in args.ids]
    files = sorted({m[1] for m in MUTANTS})
    clash = flat_clashes(files)
    if clash:
        sys.exit(f"files share a name, so the flat copy would overwrite one with another: {', '.join(clash)}")
    untested = sorted(set(files) - set(TESTS))
    if untested:
        sys.exit(f"no test files listed in tools/mutants.py's TESTS for: {', '.join(untested)}")
    # Windows can't delete a file a straggling process still holds: leave it in the temp folder rather than lose the run
    with tempfile.TemporaryDirectory(prefix="fedtape-mutate-", ignore_cleanup_errors=True) as tmp:
        work = Path(tmp)
        control = run(None, work, files)
        if control["caught"]:
            sys.exit(f"control failed ({control['by']}): the unchanged copy must pass before any mutant means anything")
        print(f"control passes ({control['secs']} s); {len(todo)} mutants, {args.jobs} at a time", flush=True)
        with ThreadPoolExecutor(args.jobs) as pool:
            results = list(pool.map(lambda m: run(m, work, files), todo))
    stale = [r for r in results if "stale" in r]
    alive = [r for r in results if "stale" not in r and not r["caught"]]
    for r in results:
        if "stale" not in r:
            print(f"{r['id']:4} {'caught' if r['caught'] else 'SURVIVED':8} {r['file']}:{r['line']}  {r['by'] or r['what']}")
    print(f"\n{len(results)} mutants: {len(results) - len(stale) - len(alive)} caught, {len(alive)} survived "
          f"({sum(r['id'] in EQUIVALENT for r in alive)} equivalent), {len(stale)} stale")
    for r in alive:
        why = EQUIVALENT.get(r["id"])
        print(f"  survived {r['id']} {r['file']}:{r['line']} - {r['what']}" + (f" [equivalent: {why}]" if why else ""))
    for r in stale:
        print(f"  stale {r['id']} {r['file']} - {r['stale']}: update it in tools/mutants.py")
    bad = stale or [r for r in alive if r["id"] not in EQUIVALENT]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
