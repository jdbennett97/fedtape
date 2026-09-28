import hashlib
import json

import pytest

import fetch


def test_download_records_hash_and_refuses_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "RAW", tmp_path / "raw")
    src = tmp_path / "src.bin"
    src.write_bytes(b"x" * 3_000_000)  # spans several chunks
    dest = fetch.raw_dir("2026-09-16") / "f.bin"

    sha, n = fetch.download(src.as_uri(), dest, expected_size=3_000_000)
    assert (sha, n) == (hashlib.sha256(src.read_bytes()).hexdigest(), 3_000_000)
    assert dest.read_bytes() == src.read_bytes() and not dest.with_name("f.bin.part").exists()

    fetch.record("2026-09-16", "f.bin", sha256=sha, bytes=n)
    assert json.loads((dest.parent / "MANIFEST.json").read_text())["f.bin"]["sha256"] == sha

    with pytest.raises(FileExistsError):
        fetch.download(src.as_uri(), dest)


def test_size_mismatch_keeps_part_for_resume(tmp_path):
    src = tmp_path / "src.bin"
    src.write_bytes(b"abc")
    dest = tmp_path / "f.bin"
    with pytest.raises(IOError, match="expected 4"):
        fetch.download(src.as_uri(), dest, expected_size=4)
    assert not dest.exists() and dest.with_name("f.bin.part").read_bytes() == b"abc"


def test_wrong_content_is_rejected_not_saved(tmp_path):
    src = tmp_path / "challenge.html"
    src.write_bytes(b"<!DOCTYPE html><title>Just a moment...</title>")
    dest = tmp_path / "t.pdf"
    with pytest.raises(IOError, match="expected file"):
        fetch.download(src.as_uri(), dest, magic=b"%PDF-")
    assert not dest.exists() and not dest.with_name("t.pdf.part").exists()


def test_complete_part_is_finished_without_a_request(tmp_path):
    dest = tmp_path / "f.bin"
    dest.with_name("f.bin.part").write_bytes(b"abcdef")  # crash between the last write and the rename
    missing = (tmp_path / "gone.bin").as_uri()  # any request would fail
    assert fetch.download(missing, dest, expected_size=6) == (hashlib.sha256(b"abcdef").hexdigest(), 6)
    assert dest.read_bytes() == b"abcdef"


def test_manifest_write_is_atomic_and_locked(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "RAW", tmp_path / "raw")
    fetch.record("d", "a.bin", sha256="1")
    fetch.record("d", "b.bin", sha256="2")
    folder = tmp_path / "raw" / "d"
    assert json.loads((folder / "MANIFEST.json").read_text()) == {"a.bin": {"sha256": "1"}, "b.bin": {"sha256": "2"}}
    assert sorted(p.name for p in folder.iterdir()) == ["MANIFEST.json"]  # no .tmp or .lock left behind
    (folder / "MANIFEST.json.lock").touch()  # another process holds the lock
    with pytest.raises(TimeoutError):
        with fetch._locked(folder / "MANIFEST.json", timeout_s=0.2):
            pass


def test_resume_refuses_when_server_ignores_range(tmp_path):
    src = tmp_path / "src.bin"
    src.write_bytes(b"abcdef")
    dest = tmp_path / "f.bin"
    dest.with_name("f.bin.part").write_bytes(b"abc")
    with pytest.raises(IOError, match="ignored the resume"):  # file:// can't do Range, like a server that doesn't
        fetch.download(src.as_uri(), dest)
