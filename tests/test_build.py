"""Step 7 (build.py): the raw check against MANIFEST.json, the cached transcription, the step order, the summary and
its comparison, and the command's exits. Synthetic folders, except the last tests, which check the real Sep 16 build
against the committed reference summary."""
import json
import math

import pandas as pd
import pytest

import build
import config
import fetch

DATE = "2026-01-02"


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    """Empty raw and derived roots, and the summary folder, under tmp_path."""
    raw, derived = tmp_path / "raw", tmp_path / "derived"
    monkeypatch.setattr(config, "RAW", raw)
    monkeypatch.setattr(fetch, "RAW", raw)
    monkeypatch.setattr(config, "DERIVED", derived)
    monkeypatch.setattr(build, "SUMMARY_DIR", tmp_path / "summary")
    (raw / DATE).mkdir(parents=True)
    return raw / DATE, derived / DATE


def logged(raw, files, **extra):
    """Write files into the raw folder and a MANIFEST.json that lists each as it is now."""
    for name, data in files.items():
        (raw / name).write_bytes(data)
    m = {name: {"sha256": fetch.sha256(raw / name), "bytes": len(data), **extra} for name, data in files.items()}
    (raw / "MANIFEST.json").write_text(json.dumps(m))
    return m


# ---------------------------------------------------------------- check_raw

def test_check_raw_passes_when_every_file_is_the_logged_one(dirs):
    raw, _ = dirs
    logged(raw, {"a.json": b"{}", "b.bin": b"12345"})
    assert build.check_raw(DATE, log=lambda s: None) == []


def test_check_raw_reports_a_changed_file_of_the_same_size(dirs):
    raw, _ = dirs
    logged(raw, {"a.json": b"{}", "b.bin": b"12345"})
    (raw / "b.bin").write_bytes(b"12346")
    assert build.check_raw(DATE) == ["b.bin: sha256 differs from MANIFEST.json"]


def test_check_raw_reports_a_size_change_once_without_hashing(dirs, monkeypatch):
    raw, _ = dirs
    logged(raw, {"b.bin": b"12345"})
    (raw / "b.bin").write_bytes(b"123456")
    hashed = []
    monkeypatch.setattr(fetch, "sha256", lambda p: hashed.append(p.name) or "x")
    assert build.check_raw(DATE) == ["b.bin: 6 bytes, MANIFEST.json says 5"]
    assert hashed == []


def test_check_raw_hashes_an_entry_with_no_size(dirs):
    raw, _ = dirs
    (raw / "a.json").write_bytes(b"{}")
    (raw / "MANIFEST.json").write_text(json.dumps({"a.json": {"sha256": "0" * 64}}))
    assert build.check_raw(DATE) == ["a.json: sha256 differs from MANIFEST.json"]


def test_check_raw_reports_missing_and_unlisted_files(dirs):
    raw, _ = dirs
    logged(raw, {"a.json": b"{}", "gone.bin": b"1"})
    (raw / "gone.bin").unlink()
    (raw / "stray.csv").write_bytes(b"x")
    assert build.check_raw(DATE) == ["gone.bin: missing (listed in MANIFEST.json)", "stray.csv: not listed in MANIFEST.json"]


def test_check_raw_ignores_transient_files_and_folders(dirs):
    raw, _ = dirs
    logged(raw, {"a.json": b"{}"})
    for name in ("x.pcap.gz.part", "MANIFEST.json.lock", "MANIFEST.json.tmp"):
        (raw / name).write_bytes(b"")
    (raw / "sub").mkdir()
    assert build.check_raw(DATE) == []


def test_check_raw_without_a_manifest(dirs):
    raw, _ = dirs
    assert build.check_raw(DATE) == [f"{raw / 'MANIFEST.json'} is missing"]


def test_check_raw_says_when_it_hashes_a_big_file(dirs, monkeypatch):
    raw, _ = dirs
    logged(raw, {"small": b"1", "big": b"22"})
    sizes = {"small": 1, "big": (1 << 30) + 1}
    real_stat = type(raw).stat

    def stat(p, *a, **kw):
        st = real_stat(p, *a, **kw)
        return type("S", (), {"st_size": sizes.get(p.name, st.st_size), "st_mode": st.st_mode})()

    monkeypatch.setattr(type(raw), "stat", stat)
    monkeypatch.setattr(fetch, "sha256", lambda p: json.loads((raw / "MANIFEST.json").read_text())[p.name]["sha256"])
    m = json.loads((raw / "MANIFEST.json").read_text())
    m["big"]["bytes"] = sizes["big"]
    (raw / "MANIFEST.json").write_text(json.dumps(m))
    lines = []
    assert build.check_raw(DATE, log=lines.append) == []
    assert lines == ["  hashing big (1.1 GB)..."]


# ---------------------------------------------------------------- the cached transcription

def test_place_cached_copies_what_exists(dirs):
    raw, out = dirs
    (raw / "words.parquet").write_bytes(b"words")
    (raw / "run.json").write_bytes(b"run")
    build.place_cached(DATE)
    assert (out / "words.parquet").read_bytes() == b"words" and (out / "run.json").read_bytes() == b"run"
    assert not (out / "spotcheck.json").exists()


def test_place_cached_needs_the_words(dirs):
    raw, _ = dirs
    (raw / "run.json").write_bytes(b"run")
    with pytest.raises(FileNotFoundError, match="words.parquet"):
        build.place_cached(DATE)


def test_place_cached_keeps_an_identical_copy_and_refuses_a_different_one(dirs):
    raw, out = dirs
    (raw / "words.parquet").write_bytes(b"words")
    out.mkdir(parents=True)
    (out / "words.parquet").write_bytes(b"words")
    build.place_cached(DATE)
    (out / "words.parquet").write_bytes(b"other words")
    with pytest.raises(FileExistsError, match="differs"):
        build.place_cached(DATE)
    assert (out / "words.parquet").read_bytes() == b"other words"


def test_cache_transcription_copies_and_logs_each_file(dirs):
    raw, out = dirs
    out.mkdir(parents=True)
    (out / "words.parquet").write_bytes(b"words")
    (out / "run.json").write_bytes(b"run")
    assert build.cache_transcription(DATE) == [raw / "words.parquet", raw / "run.json"]
    m = json.loads((raw / "MANIFEST.json").read_text())
    assert set(m) == {"words.parquet", "run.json"}
    assert m["words.parquet"]["sha256"] == fetch.sha256(out / "words.parquet") and m["words.parquet"]["bytes"] == 5
    assert build.check_raw(DATE) == []


def test_cache_transcription_is_write_once_and_checks_before_copying(dirs):
    raw, out = dirs
    out.mkdir(parents=True)
    (out / "words.parquet").write_bytes(b"words")
    (out / "run.json").write_bytes(b"run")
    (raw / "run.json").write_bytes(b"old run")
    with pytest.raises(FileExistsError, match="write-once"):
        build.cache_transcription(DATE)
    assert not (raw / "words.parquet").exists() and (raw / "run.json").read_bytes() == b"old run"


def test_cache_transcription_needs_the_words(dirs):
    _, out = dirs
    out.mkdir(parents=True)
    (out / "run.json").write_bytes(b"run")
    with pytest.raises(FileNotFoundError, match="transcribe"):
        build.cache_transcription(DATE)


# ---------------------------------------------------------------- the rebuild

def test_rebuild_runs_the_steps_in_order(monkeypatch):
    calls = []
    for mod in (build.transcript, build.align, build.anchor, build.iex, build.bars):
        monkeypatch.setattr(mod, "build", lambda d, name=mod.__name__: calls.append((name, d)))
    monkeypatch.setattr(build, "place_cached", lambda d: calls.append(("cache", d)))
    build.rebuild(DATE, log=lambda s: None)
    assert calls == [(n, DATE) for n in ("transcript", "cache", "align", "anchor", "iex", "bars")]


def test_rebuild_stops_at_a_failing_step(monkeypatch):
    calls = []
    for mod in (build.transcript, build.anchor, build.iex, build.bars):
        monkeypatch.setattr(mod, "build", lambda d, name=mod.__name__: calls.append(name))
    monkeypatch.setattr(build, "place_cached", lambda d: calls.append("cache"))
    monkeypatch.setattr(build.align, "build", lambda d: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        build.rebuild(DATE, log=lambda s: None)
    assert calls == ["transcript", "cache"]


# ---------------------------------------------------------------- the summary

def test_num_rounds_to_four_places_and_maps_nan_and_negative_zero():
    assert build.num(1.23456) == 1.2346 and build.num(-2.00004) == -2.0
    assert build.num(float("nan")) is None
    assert math.copysign(1, build.num(-0.00001)) == 1.0  # -0.0 would print as -0.0 in one build and 0.0 in another


def test_move_records_are_sorted_typed_and_rounded():
    t0 = pd.Timestamp("2026-09-16 18:30:35.3734", tz="UTC")
    row = dict(t0=t0, move_c=-2.0, move_bp=-2.4574551, move_lo_c=-2.5, move_hi_c=float("nan"), trade_move_c=1.0,
               stale=False, wide=True, below_anchor_resolution=False, crosses_next_turn=True, trade_stale=False,
               reason="", extra=99)
    m = pd.DataFrame([dict(row, turn=3, h_s=30), dict(row, turn=3, h_s=10), dict(row, turn=1, h_s=120)])
    r = build.move_records(m)
    assert [(x["turn"], x["h_s"]) for x in r] == [(1, 120), (3, 10), (3, 30)]
    assert r[0] == {"turn": 1, "h_s": 120, "t0_utc": "2026-09-16T18:30:35.373Z", "move_c": -2.0, "move_bp": -2.4575,
                    "move_lo_c": -2.5, "move_hi_c": None, "trade_move_c": 1.0, "stale": False, "wide": True,
                    "below_anchor_resolution": False, "crosses_next_turn": True, "trade_stale": False, "reason": ""}
    assert type(r[0]["turn"]) is int and type(r[0]["wide"]) is bool


def test_iso_ms_is_utc_with_milliseconds():
    assert build.iso_ms(pd.Timestamp("2026-09-16 14:30:35.7559", tz="America/New_York")) == "2026-09-16T18:30:35.755Z"


def test_parquet_names_cover_every_instrument(monkeypatch):
    monkeypatch.setattr(build, "INSTRUMENTS", {"TLT": "iex_hist", "IEF": "iex_hist"})
    assert build.parquet_names(DATE) == [
        "turns.parquet", "words.parquet", "official_words.parquet",
        "trades_TLT_iex.parquet", "quotes_TLT_iex.parquet", "bars_TLT.parquet", "moves_TLT.parquet",
        "trades_IEF_iex.parquet", "quotes_IEF_iex.parquet", "bars_IEF.parquet", "moves_IEF.parquet"]


# ---------------------------------------------------------------- compare

def test_compare_equal():
    s = {"a": 1, "b": [{"c": 1.5, "d": None}], "e": "x"}
    assert build.compare(s, json.loads(json.dumps(s))) == []


def test_compare_lists_each_difference_with_its_path():
    want = {"a": 1, "b": [{"c": 1.5}, {"c": 2.0}], "gone": 1}
    got = {"a": 2, "b": [{"c": 1.5}, {"c": 2.5}], "new": 1}
    assert build.compare(got, want) == ["a: 2, reference 1", "b[1].c: 2.5, reference 2.0",
                                        "gone: missing from this build", "new: not in the reference"]


def test_compare_allows_one_unit_in_the_last_digit_for_floats():
    assert build.compare({"x": -4.3901}, {"x": -4.39}) == []  # a rounding-boundary flip between machines
    assert build.compare({"x": -4.3902}, {"x": -4.39}) == ["x: -4.3902, reference -4.39"]
    assert build.compare({"n": 8101}, {"n": 8100}) == ["n: 8101, reference 8100"]  # counts stay exact
    assert build.compare({"x": 1.0}, {"x": 1}) == ["x: 1.0, reference 1"]


def test_compare_lengths_and_types():
    assert build.compare({"m": [1, 2]}, {"m": [1]}) == ["m: 2 items, the reference has 1"]
    assert build.compare([True], [1]) == ["[0]: True, reference 1"]  # equal in Python, not the same summary
    assert build.compare({"m": {}}, {"m": []}) == ["m: {}, reference []"]


def test_check_against_reference(dirs, monkeypatch):
    _, out = dirs
    s = {"rows": {"x.parquet": 3}, "moves": {"TLT": [{"move_c": -2.0}]}}
    monkeypatch.setattr(build, "summary", lambda d: s)
    assert build.check_against_reference(DATE) == (None, build.reference_path(DATE))
    assert json.loads((out / "build_summary.json").read_text()) == s
    path = build.save_reference(DATE)
    assert path == build.SUMMARY_DIR / f"{DATE}.json"
    assert build.check_against_reference(DATE) == ([], path)
    s["moves"]["TLT"][0]["move_c"] = -2.5
    assert build.check_against_reference(DATE) == (["moves.TLT[0].move_c: -2.5, reference -2.0"], path)
    with pytest.raises(FileExistsError):
        build.save_reference(DATE)
    assert json.loads(path.read_text())["moves"]["TLT"][0]["move_c"] == -2.0


# ---------------------------------------------------------------- freshness

def test_summary_checks_freshness_before_reading(dirs, monkeypatch):
    monkeypatch.setattr(build, "check_current", lambda d: (_ for _ in ()).throw(ValueError("stale: " + d)))
    with pytest.raises(ValueError, match=f"stale: {DATE}"):
        build.summary(DATE)  # raises before reading any file (none exist here)


def test_check_current(dirs, monkeypatch):
    raw, out = dirs
    calls = []
    monkeypatch.setattr(build.align, "check_current", lambda d: calls.append(("align", d)))
    monkeypatch.setattr(build.app, "check_built", lambda d, syms: calls.append(("built", d, dict(syms))))
    out.mkdir(parents=True)
    for p in build.anchor.input_paths(DATE).values():
        p.write_bytes(p.name.encode())
    inputs = {name: fetch.sha256(p) for name, p in build.anchor.input_paths(DATE).items()}
    (out / "anchor.json").write_text(json.dumps({"inputs": inputs}))
    build.check_current(DATE)
    assert calls == [("align", DATE), ("built", DATE, dict(build.INSTRUMENTS))]
    (raw / "anchor_readings.json").write_bytes(b"re-read")
    with pytest.raises(ValueError, match=r"anchor.json was built from older inputs \(anchor_readings changed"):
        build.check_current(DATE)
    (raw / "anchor_readings.json").write_bytes(b"anchor_readings.json")
    (raw / "headline_bounds.json").unlink()  # a missing input counts as changed too
    with pytest.raises(ValueError, match="headline_bounds"):
        build.check_current(DATE)


# ---------------------------------------------------------------- the command

@pytest.fixture
def stubs(monkeypatch):
    """main()'s steps, recorded instead of run."""
    calls = {"rebuild": 0, "run": []}
    state = {"problems": [], "diffs": []}
    monkeypatch.setattr(build, "check_raw", lambda d: state["problems"])
    monkeypatch.setattr(build, "rebuild", lambda d: calls.__setitem__("rebuild", calls["rebuild"] + 1))
    monkeypatch.setattr(build, "check_against_reference", lambda d: (state["diffs"], build.reference_path(d)))

    class Done:
        returncode = 0

    monkeypatch.setattr(build.subprocess, "run", lambda cmd: calls["run"].append(cmd) or Done())
    return calls, state


def test_main_stops_before_building_on_a_raw_mismatch(stubs, capsys):
    calls, state = stubs
    state["problems"] = ["b.bin: sha256 differs from MANIFEST.json"]
    assert build.main([]) == 1
    assert calls == {"rebuild": 0, "run": []}
    assert "MISMATCH b.bin" in capsys.readouterr().out


def test_main_check_only(stubs):
    calls, _ = stubs
    assert build.main(["check"]) == 0
    assert calls == {"rebuild": 0, "run": []}


def test_main_does_not_start_the_page_when_the_summary_differs(stubs, capsys):
    calls, state = stubs
    state["diffs"] = ["rows.x: 2, reference 3"]
    assert build.main([]) == 1
    assert calls == {"rebuild": 1, "run": []}
    assert "DIFFERS rows.x" in capsys.readouterr().out


def test_main_builds_and_starts_the_page(stubs):
    calls, _ = stubs
    assert build.main(["--port", "8099"]) == 0
    assert calls["rebuild"] == 1 and len(calls["run"]) == 1
    cmd = calls["run"][0]
    assert cmd[1:] == [str(config.ROOT / "app.py"), "--date", config.DATE, "--port", "8099"]


def test_main_no_app(stubs):
    calls, _ = stubs
    assert build.main(["--no-app"]) == 0
    assert calls == {"rebuild": 1, "run": []}


def test_main_without_a_reference_still_starts_the_page(stubs, capsys):
    calls, state = stubs
    state["diffs"] = None
    assert build.main([]) == 0
    assert len(calls["run"]) == 1 and "No reference summary" in capsys.readouterr().out


def test_save_reference_only_with_summary(stubs):
    with pytest.raises(SystemExit):
        build.main(["--save-reference"])


# ---------------------------------------------------------------- the real Sep 16 build

REF = build.reference_path(config.DATE)


def real_summary():
    """The real build's summary, or a skip where it isn't built (CI: data/derived is git-ignored). Skips only on
    missing files: a build that exists but is out of date must still fail (summary's check_current)."""
    out = config.DERIVED / config.DATE
    missing = [n for n in [*build.parquet_names(config.DATE), "anchor.json", "align_stats.json", "bars_stats.json"]
               if not (out / n).exists()]
    if missing:
        pytest.skip(f"derived files not built yet: {', '.join(missing[:3])}")
    return build.summary(config.DATE)


def test_real_summary_skips_only_when_unbuilt(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DERIVED", tmp_path)
    with pytest.raises(pytest.skip.Exception, match="not built yet"):
        real_summary()
    out = tmp_path / config.DATE
    out.mkdir()
    for n in [*build.parquet_names(config.DATE), "anchor.json", "align_stats.json", "bars_stats.json"]:
        (out / n).write_bytes(b"")
    monkeypatch.setattr(build, "check_current", lambda d: (_ for _ in ()).throw(ValueError("out of date")))
    with pytest.raises(ValueError, match="out of date"):  # built but stale: a failure, not a skip
        real_summary()


def test_the_current_build_equals_the_reference_summary():
    assert build.compare(json.loads(build.as_json(real_summary())), json.loads(REF.read_text())) == []


def test_the_reference_summary_has_every_move_and_the_iex_citation():
    ref = json.loads(REF.read_text())
    assert ref["prices"]["citation"] == ("Data provided for free by IEX. By accessing or using IEX Historical Data, you "
                                         "agree to the IEX Historical Data Terms of Use.")
    assert ref["prices"]["terms"] == "https://www.iex.io/legal/hist-data-terms"
    assert {sym: len(m) for sym, m in ref["moves"].items()} == {s: 72 for s in ("TLT", "IEF", "SHY", "TIP", "LQD", "HYG")}
    assert ref["anchor"]["air_t0_utc"] == "2026-09-16T18:30:21.913Z" and ref["anchor"]["uncertainty_s"] == 1.451
    assert ref["rows"]["bars_TLT.parquet"] == 8100 and ref["align"]["chair_matched_pct"] == 98.0653
