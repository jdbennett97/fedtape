"""Raw-data fetchers. Every raw file is write-once and logged in data/raw/<date>/MANIFEST.json."""
import hashlib
import json
import os
import time
import urllib.request
from contextlib import contextmanager
from datetime import datetime, timezone

import config

RAW = config.RAW
HIST_API = "https://iextrading.com/api/1.0/hist?date={ymd}"
FED_TRANSCRIPT = "https://www.federalreserve.gov/mediacenter/files/FOMCpresconf{ymd}.pdf"
CHUNK = 1 << 20
USER_AGENT = "fedtape/0.1 (student research project)"  # federalreserve.gov returns 403 to urllib's default agent


def urlopen(url, headers=None):
    # timeout: a stalled server raises instead of hanging; re-running resumes the .part file
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})}),
                                  timeout=60)


def raw_dir(date):
    d = RAW / date
    d.mkdir(parents=True, exist_ok=True)
    return d


@contextmanager
def _locked(path, timeout_s=10):
    """Exclusive lock via a lock file, so two processes can't both rewrite MANIFEST.json and drop an entry."""
    lock, deadline = path.with_name(path.name + ".lock"), time.monotonic() + timeout_s
    while True:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            if time.monotonic() > deadline:
                raise TimeoutError(f"{lock} is held; delete it if no fetch/record is running") from None
            time.sleep(0.05)
    try:
        yield
    finally:
        os.close(fd)
        os.remove(lock)


def sha256(path):
    """Hex sha256 of a file: the provenance hash in MANIFEST.json and run.json."""
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_atomic(path, text):
    """Write to a temp file, then rename it over `path`, so a crash can't leave `path` truncated."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def record(date, name, **meta):
    """Add or replace one MANIFEST entry, written atomically under a lock."""
    path = raw_dir(date) / "MANIFEST.json"
    with _locked(path):
        manifest = json.loads(path.read_text()) if path.exists() else {}
        manifest[name] = meta
        write_atomic(path, json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def download(url, dest, expected_size=None, magic=None):
    """Stream url to dest and return (sha256, bytes). Writes to <dest>.part and resumes it if present.
    `magic`: required first bytes (e.g. b"%PDF-"), so an HTML error page is never saved as data."""
    if dest.exists():
        raise FileExistsError(f"{dest} exists; raw files are write-once")
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    h = hashlib.sha256()
    if have:
        with open(part, "rb") as f:
            while b := f.read(CHUNK):
                h.update(b)
    n = have
    if expected_size is None or have < expected_size:  # a .part that is already complete needs no request
        with urlopen(url, {"Range": f"bytes={have}-"} if have else {}) as r, open(part, "ab") as f:
            if have and getattr(r, "status", None) != 206:
                raise IOError(f"server ignored the resume request; delete {part} and retry")
            while b := r.read(CHUNK):
                f.write(b)
                h.update(b)
                n += len(b)
    if expected_size is not None and n != expected_size:
        raise IOError(f"got {n} bytes, expected {expected_size}; re-run to resume {part}")
    if magic is not None:
        with open(part, "rb") as f:
            head = f.read(len(magic))
        if head != magic:
            part.unlink()  # not the file we asked for (e.g. a CDN challenge page); resuming it would be wrong
            raise IOError(f"{url} did not return the expected file (starts with {head!r}, wanted {magic!r})")
    part.rename(dest)
    return h.hexdigest(), n


def fetch_iex_hist(date, feed="TOPS", version="1.6"):
    """Download IEX's free historical pcap for `date` (YYYY-MM-DD). Data provided for free by IEX."""
    ymd = date.replace("-", "")
    with urlopen(HIST_API.format(ymd=ymd)) as r:
        listing = json.load(r)
    entry = next((e for e in listing if e["feed"] == feed and e["version"] == version), None)
    if entry is None:
        raise ValueError(f"IEX lists no {feed} {version} file for {date}")
    dest = raw_dir(date) / f"{ymd}_IEXTP1_{feed}{version}.pcap.gz"
    sha, size = download(entry["link"], dest, int(entry["size"]), magic=b"\x1f\x8b")  # gzip
    record(date, dest.name, sha256=sha, bytes=size, source=entry["link"],
           fetched_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    return dest


def fetch_transcript(date):
    """Download the Fed's public-domain press-conference transcript PDF for `date` (YYYY-MM-DD)."""
    ymd = date.replace("-", "")
    url = FED_TRANSCRIPT.format(ymd=ymd)
    dest = raw_dir(date) / f"FOMCpresconf{ymd}.pdf"
    sha, size = download(url, dest, magic=b"%PDF-")
    record(date, dest.name, sha256=sha, bytes=size, source=url,
           fetched_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    return dest


if __name__ == "__main__":
    import sys
    what, date = sys.argv[1], sys.argv[2]  # e.g. `python fetch.py transcript 2026-09-16`
    print({"iex": fetch_iex_hist, "transcript": fetch_transcript}[what](date))
