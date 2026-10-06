"""Gate 1: MANIFEST.json lists every raw file, and each small file's sha256 matches what's on disk.
The 13.4 GB IEX file is hashed at download time and re-checked in Gate 7."""
import json
import os

import pytest

import config
import fetch

RAW = config.RAW / config.DATE
TRANSIENT = (".part", ".lock", ".tmp")  # an unfinished download, or a MANIFEST write in progress


def manifest_and_disk():
    m = json.loads((RAW / "MANIFEST.json").read_text())
    disk = {p.name for p in RAW.iterdir() if p.name != "MANIFEST.json" and not p.name.endswith(TRANSIENT)}
    return m, disk


def test_manifest_lists_and_hashes_every_raw_file_on_disk():
    m, disk = manifest_and_disk()
    assert disk <= set(m), disk - set(m)
    for name in disk:
        if (RAW / name).stat().st_size < 1 << 30:
            assert fetch.sha256(RAW / name) == m[name]["sha256"], name


@pytest.mark.skipif(bool(os.environ.get("CI")), reason="raw files are git-ignored (licensing and size), so a CI "
                    "checkout has only the manifest and the transcript")
def test_every_manifest_file_is_on_disk():
    m, disk = manifest_and_disk()
    assert set(m) <= disk, set(m) - disk
