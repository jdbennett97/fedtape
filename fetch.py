"""Raw-data fetchers. Every raw file is write-once and logged in data/raw/<date>/MANIFEST.json."""
import hashlib
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

RAW = Path("data/raw")
HIST_API = "https://iextrading.com/api/1.0/hist?date={ymd}"
CHUNK = 1 << 20


def raw_dir(date):
    d = RAW / date
    d.mkdir(parents=True, exist_ok=True)
    return d


def record(date, name, **meta):
    path = raw_dir(date) / "MANIFEST.json"
    manifest = json.loads(path.read_text()) if path.exists() else {}
    manifest[name] = meta
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def download(url, dest, expected_size=None):
    """Stream url to dest and return (sha256, bytes). Writes to <dest>.part and resumes it if present."""
    if dest.exists():
        raise FileExistsError(f"{dest} exists; raw files are write-once")
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    h = hashlib.sha256()
    if have:
        with open(part, "rb") as f:
            while b := f.read(CHUNK):
                h.update(b)
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(req) as r, open(part, "ab") as f:
        if have and getattr(r, "status", None) != 206:
            raise IOError(f"server ignored the resume request; delete {part} and retry")
        n = have
        while b := r.read(CHUNK):
            f.write(b)
            h.update(b)
            n += len(b)
    if expected_size is not None and n != expected_size:
        raise IOError(f"got {n} bytes, expected {expected_size}; re-run to resume {part}")
    part.rename(dest)
    return h.hexdigest(), n


def fetch_iex_hist(date, feed="TOPS", version="1.6"):
    """Download IEX's free historical pcap for `date` (YYYY-MM-DD). Data provided for free by IEX."""
    ymd = date.replace("-", "")
    with urllib.request.urlopen(HIST_API.format(ymd=ymd)) as r:
        listing = json.load(r)
    entry = next(e for e in listing if e["feed"] == feed and e["version"] == version)
    dest = raw_dir(date) / f"{ymd}_IEXTP1_{feed}{version}.pcap.gz"
    sha, size = download(entry["link"], dest, int(entry["size"]))
    record(date, dest.name, sha256=sha, bytes=size, source=entry["link"],
           fetched_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    return dest


if __name__ == "__main__":
    import sys
    print(fetch_iex_hist(sys.argv[1]))
