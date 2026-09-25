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


def test_resume_refuses_when_server_ignores_range(tmp_path):
    src = tmp_path / "src.bin"
    src.write_bytes(b"abcdef")
    dest = tmp_path / "f.bin"
    dest.with_name("f.bin.part").write_bytes(b"abc")
    with pytest.raises(IOError, match="ignored the resume"):  # file:// can't do Range, like a server that doesn't
        fetch.download(src.as_uri(), dest)
