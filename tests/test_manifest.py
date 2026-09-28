"""Gate 1: MANIFEST.json lists every raw file, and each small file's sha256 matches what's on disk.
The 13.4 GB IEX file is hashed at download time and re-checked in Gate 7."""
import hashlib
import json

import config

RAW = config.RAW / config.DATE


def test_manifest_lists_and_hashes_every_raw_file():
    m = json.loads((RAW / "MANIFEST.json").read_text())
    transient = (".part", ".lock", ".tmp")  # an unfinished download, or a MANIFEST write in progress
    disk = {p.name for p in RAW.iterdir() if p.name != "MANIFEST.json" and not p.name.endswith(transient)}
    assert disk == set(m), disk ^ set(m)
    for name in disk:
        if (RAW / name).stat().st_size < 1 << 30:
            with open(RAW / name, "rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == m[name]["sha256"], name
