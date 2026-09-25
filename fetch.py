"""Raw-data fetchers. Every raw file is write-once and logged in data/raw/<date>/MANIFEST.json."""
import hashlib
import json
import urllib.request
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
    with urlopen(url, {"Range": f"bytes={have}-"} if have else {}) as r, open(part, "ab") as f:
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
    with urlopen(HIST_API.format(ymd=ymd)) as r:
        listing = json.load(r)
    entry = next(e for e in listing if e["feed"] == feed and e["version"] == version)
    dest = raw_dir(date) / f"{ymd}_IEXTP1_{feed}{version}.pcap.gz"
    sha, size = download(entry["link"], dest, int(entry["size"]))
    record(date, dest.name, sha256=sha, bytes=size, source=entry["link"],
           fetched_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    return dest


def fetch_transcript(date):
    """Download the Fed's public-domain press-conference transcript PDF for `date` (YYYY-MM-DD)."""
    ymd = date.replace("-", "")
    url = FED_TRANSCRIPT.format(ymd=ymd)
    dest = raw_dir(date) / f"FOMCpresconf{ymd}.pdf"
    sha, size = download(url, dest)
    record(date, dest.name, sha256=sha, bytes=size, source=url,
           fetched_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    return dest


if __name__ == "__main__":
    import sys
    what, date = sys.argv[1], sys.argv[2]  # e.g. `python fetch.py transcript 2026-09-16`
    print({"iex": fetch_iex_hist, "transcript": fetch_transcript}[what](date))
