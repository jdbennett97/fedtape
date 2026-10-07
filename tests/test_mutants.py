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
    assert all((ROOT / t).exists() for t in mutants.TESTS)


def test_apply_changes_exactly_one_place():
    out, line = mutate.apply("a\nb = 1\nc\n", "b = 1", "b = 2")
    assert (out, line) == ("a\nb = 2\nc\n", 2)
    for old in ("x", "\n"):  # missing, or ambiguous
        try:
            mutate.apply("a\nb\n", old, "y")
        except ValueError:
            continue
        raise AssertionError(old)
