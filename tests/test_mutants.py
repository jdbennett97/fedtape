"""tools/mutants.py stays current: every mutant still matches exactly one place in its file, so tools/mutate.py tests
what it says it tests. (Running the mutants themselves takes minutes: that's tools/mutate.py, not this suite.)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import mutants  # noqa: E402
import mutate  # noqa: E402


def test_every_mutant_matches_its_file_once():
    stale = []
    for mid, file, old, new, what in mutants.MUTANTS:
        src = (ROOT / file).read_text(encoding="utf-8")
        if src.count(old) != 1:
            stale.append(f"{mid} ({file}): matches {src.count(old)} places - update it in tools/mutants.py")
        assert old != new and what, mid
    assert not stale, stale


def test_mutant_ids_and_equivalents():
    ids = [m[0] for m in mutants.MUTANTS]
    assert len(ids) == len(set(ids))
    assert set(mutants.EQUIVALENT) <= set(ids)
    files = {m[1] for m in mutants.MUTANTS}
    assert set(mutants.TESTS) == files  # every mutated file names its suites, and only those files do
    assert all((ROOT / t).exists() for ts in mutants.TESTS.values() for t in ts)
    assert mutate.flat_clashes(sorted(files)) == []


def test_the_suites_each_mutant_runs():
    """Review 2026-10-18: every mutant ran every suite. The control still runs them all, once each."""
    assert mutate.suites("tap.py") == ["tests/test_tap.py"]
    assert "tests/test_record.py" in mutate.suites("clock.py")  # record.py runs on clock.py
    control = mutate.suites()
    assert len(control) == len(set(control)) and set(control) == {t for ts in mutants.TESTS.values() for t in ts}
    assert mutate.flat_clashes(["clock.py", "tools/clock.py", "app.py"]) == ["clock.py", "tools/clock.py"]


def test_a_mutant_that_hangs_counts_as_caught(tmp_path, monkeypatch):
    """Code review 2026-10-06: a timeout used to escape run() and end the whole run with no results."""
    def hang(*a, **kw):
        raise mutate.subprocess.TimeoutExpired(a[0], mutate.TIMEOUT_S)

    monkeypatch.setattr(mutate.subprocess, "run", hang)
    mid, file, old, new, what = mutants.MUTANTS[0]
    r = mutate.run((mid, file, old, new, what), tmp_path, sorted({m[1] for m in mutants.MUTANTS}))
    assert r["caught"] is True and r["by"].startswith("timed out")


def test_apply_changes_exactly_one_place():
    out, line = mutate.apply("a\nb = 1\nc\n", "b = 1", "b = 2")
    assert (out, line) == ("a\nb = 2\nc\n", 2)
    for old in ("x", "\n"):  # missing, or ambiguous
        try:
            mutate.apply("a\nb\n", old, "y")
        except ValueError:
            continue
        raise AssertionError(old)
