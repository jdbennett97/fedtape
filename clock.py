"""Tie the laptop's QPC clock (time.perf_counter_ns) to UTC with SNTP queries to NIST, for live recordings.

    uv run python clock.py before --out data/derived/recorder_tests/rehearsal.wav --w32tm   # 4 queries, + stripchart
    uv run python clock.py after --out data/derived/recorder_tests/rehearsal.wav
    uv run python clock.py report --out data/derived/recorder_tests/rehearsal.wav          # Gate R's clock checks
    uv run python clock.py before --date 2026-10-28 --w32tm   # live: data/raw/2026-10-28/, logged in MANIFEST.json

record.py adds a sample every 5 minutes while it records (NtpLogger). The files sit next to the recording:
<stem>.ntp_before.csv, <stem>.ntp_during.csv, <stem>.ntp_after.csv (a repeated run writes _2, _3: raw files are
write-once), <stem>.w32tm_<phase>.txt and nist_server_<date>.json.

Sign convention, in every file: offset = NIST - laptop clock. Positive means the laptop is behind, and
UTC = laptop + offset (the sign of NTP's theta and of w32tm's stripchart). The CSV column is offset_nist_minus_laptop_ns.

Why QPC (user decision 2026-10-16, Decision 1 in the plan's "Live recorder"): Windows slews its clock to remove
offsets up to 1 s (at offset/3,600 s: 150-220 ppm on Oct 6) and steps larger ones, mostly 15-65 s after a resume, so
the wall clock can't anchor a recording. QPC is never adjusted. Each exchange is stamped with QPC on both legs, so it
gives a (QPC, UTC) pair good to delay/2, and a line through the pairs from before, during and after maps any QPC time
to UTC. The precise wall clock (GetSystemTimePreciseAsFileTime) is logged for reference only.

NIST's rules (tf.nist.gov/tf-cgi/servers.cgi, RFC 4330): never query more than once every 4 s (queries here are at
least 16 s apart, RFC 4330's 15 s, across every run on this laptop: a lock file next to STATE takes turns between
processes); a stratum-0 reply is a Kiss-o'-Death, and that server is not used again for 24 h. time.nist.gov is
resolved once a day and its IP saved (kept for 24 h, so a session past midnight keeps it), with a fallback NIST
server at another site, so before, during and after share one network path. Tests never touch the network.
"""
import argparse
import csv
import ctypes
import json
import os
import re
import socket
import struct
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import date as _date, datetime, timezone
from pathlib import Path

import numpy as np

import config
import fetch

NTP_UNIX_S = 2_208_988_800  # seconds from the NTP epoch (1900-01-01) to the Unix epoch
FILETIME_UNIX = 116_444_736_000_000_000  # 100-ns ticks from FILETIME's epoch (1601-01-01) to the Unix epoch
HOST = "time.nist.gov"  # NIST's round robin over all its public servers
FALLBACK_HOSTS = ("time-a-g.nist.gov", "time-a-wwv.nist.gov", "time-a-b.nist.gov")  # Gaithersburg, Fort Collins, Boulder
NOT_UTC = {"132.163.97.7", "132.163.96.5", "132.163.97.5", "129.6.15.32"}  # ut1-wwv sends UT1; the others need a key
MIN_GAP_S = 16  # between any two queries from this laptop (NIST: at least 4 s; RFC 4330: 15 s)
BURST_N = 4
EVERY_S = 300  # record.py's samples during a recording
TIMEOUT_S = 2.0
FIT_TOL_NS = 50 * 10**6  # Gate R (Decision 2): every sample within 50 ms of the fitted QPC->UTC line
WINDOWS_TOL_NS = 10**9  # Gate R: the raw Windows offset under 1 s either way
STATE = config.DERIVED / "nist_state.json"  # the last query time and recent Kiss-o'-Death servers (not raw data)
SERVER_TTL_S = 24 * 3600  # a pinned server, and a Kiss-o'-Death mark, last this long
PACE_LOCK_WAIT_S = 150  # wait this long for another run's turn (its stripchart holds it ~80 s) before going ahead
PACE_LOCK_STALE_S = 180  # a lock this old was left by a run that died
W32TM = ["w32tm", "/stripchart", "/computer:time.nist.gov", "/samples:5", "/period:16", "/rdtsc"]  # Decision 2
KOD = "kiss-o'-death"
PHASES = ("before", "during", "after")
COLUMNS = ["phase", "server_ip", "p1_qpc_ns", "t1_wall_ns", "t2_ns", "t3_ns", "t4_wall_ns", "p4_qpc_ns",
           "qpc_mid_ns", "utc_mid_ns", "delay_ns", "offset_nist_minus_laptop_ns", "stratum", "refid", "li", "vn",
           "slew_ppm", "error"]
INTS = {c for c in COLUMNS if c.endswith("_ns")} | {"stratum", "li", "vn"}

if sys.platform == "win32":
    from ctypes import wintypes

    _get_precise = ctypes.WinDLL("kernel32").GetSystemTimePreciseAsFileTime
    _get_precise.argtypes, _get_precise.restype = [ctypes.POINTER(wintypes.FILETIME)], None
    _get_adjust = ctypes.WinDLL("kernelbase").GetSystemTimeAdjustmentPrecise  # not exported by kernel32
    _get_adjust.argtypes = [ctypes.POINTER(ctypes.c_uint64)] * 2 + [ctypes.POINTER(wintypes.BOOL)]
    _get_adjust.restype = wintypes.BOOL


def filetime_to_unix_ns(ticks):
    """100-ns ticks since 1601-01-01 (a Windows FILETIME) -> int ns since the Unix epoch."""
    return (ticks - FILETIME_UNIX) * 100


def precise_time_ns():
    """Windows' wall clock to 100 ns (GetSystemTimePreciseAsFileTime), int ns since the epoch. Python 3.11's
    time.time_ns() reads the coarse GetSystemTimeAsFileTime (1-16 ms ticks). Still Windows' clock: it follows every
    slew and step. A fresh FILETIME per call, because ctypes releases the GIL and a shared buffer could tear."""
    if sys.platform != "win32":
        return time.time_ns()
    ft = wintypes.FILETIME()
    _get_precise(ctypes.byref(ft))
    return filetime_to_unix_ns(ft.dwHighDateTime << 32 | ft.dwLowDateTime)


def slew_from(adjustment, increment, disabled):
    """Windows' clock slew in ppm from GetSystemTimeAdjustmentPrecise's values; positive = the wall clock runs fast.
    Both values are frequencies, so the rate is increment/adjustment - 1 (Oct 6: adj 9,997,804 and inc 10,000,000
    while the wall clock measurably ran +219.6 ppm against QPC). Disabled: no adjustment is being applied."""
    return 0.0 if disabled or not adjustment else (increment / adjustment - 1) * 1e6


def slew_ppm():
    """The slew Windows is applying right now (for reference in each row), or None if it can't be read."""
    if sys.platform != "win32":
        return None
    adj, inc, disabled = ctypes.c_uint64(), ctypes.c_uint64(), wintypes.BOOL()
    if not _get_adjust(ctypes.byref(adj), ctypes.byref(inc), ctypes.byref(disabled)):
        return None
    return round(slew_from(adj.value, inc.value, disabled.value), 3)


def unix_ns_to_ntp(ns):
    """int ns since the Unix epoch -> 64-bit NTP timestamp (32-bit seconds since 1900, 32-bit fraction)."""
    s, sub = divmod(ns, 10**9)
    return ((s + NTP_UNIX_S) % 2**32) << 32 | (sub << 32) // 10**9


def ntp_to_unix_ns(ts):
    """64-bit NTP timestamp -> int ns since the Unix epoch, rounded to the nearest ns (integer math: a float at
    1.8e18 ns is only good to 256 ns). Seconds with the top bit clear are era 1, from 2036-02-07 (RFC 4330 sec. 3)."""
    s, frac = ts >> 32, ts & 0xFFFFFFFF
    if s < 0x80000000:
        s += 2**32
    return (s - NTP_UNIX_S) * 10**9 + ((frac * 10**9 + 2**31) >> 32)


def request(t1_ns):
    """The 48-byte SNTP request: LI 0, version 4, mode 3 (client), our transmit time at bytes 40-47; nothing else."""
    return bytes([0x23]) + bytes(39) + struct.pack("!Q", unix_ns_to_ntp(t1_ns))


class BadReply(Exception):
    pass


class Stale(BadReply):
    """Not the answer to this request (say, a late reply to one that timed out): keep waiting."""


class KissOfDeath(BadReply):
    """Stratum 0: the server tells us to go away (RFC 4330 sec. 8); its 4-letter code is the message."""


def parse_reply(reply, sent):
    """The fields of a server's reply to the request `sent`, checked as RFC 4330 sec. 5 asks."""
    if len(reply) < 48:
        raise BadReply(f"{len(reply)}-byte reply")
    if reply[24:32] != sent[40:48]:
        raise Stale("its originate timestamp doesn't echo ours")
    li, vn, mode, stratum, refid = reply[0] >> 6, (reply[0] >> 3) & 7, reply[0] & 7, reply[1], reply[12:16]
    if mode != 4:
        raise BadReply(f"mode {mode}, not a server reply")
    if stratum == 0:
        raise KissOfDeath(refid.decode("ascii", "replace").strip("\0"))
    if li == 3 or stratum > 15:
        raise BadReply(f"server not synchronized (LI {li}, stratum {stratum})")
    recv, xmit = struct.unpack("!QQ", reply[32:48])
    if not recv or not xmit:
        raise BadReply("zero receive or transmit timestamp")
    t2, t3 = ntp_to_unix_ns(recv), ntp_to_unix_ns(xmit)
    if t3 < t2:
        raise BadReply("transmit time before receive time")
    return {"t2_ns": t2, "t3_ns": t3, "li": li, "vn": vn, "stratum": stratum,  # NIST answers vn 3 to a vn 4 request
            "refid": refid.decode("ascii", "replace").strip("\0") if stratum == 1 else socket.inet_ntoa(refid)}


def _udp():
    return socket.socket(socket.AF_INET, socket.SOCK_DGRAM)


def query(ip, timeout_s=TIMEOUT_S, make_socket=None, wall=None, qpc=time.perf_counter_ns):
    """One SNTP exchange with `ip`, as a row (COLUMNS). A timeout, a bad reply or a Kiss-o'-Death becomes the row's
    error instead of an exception. QPC brackets the wall-clock reads on both legs, so the delay is measured on QPC
    and a wall-clock step mid-query can't corrupt it.
    offset = ((T2 - T1) + (T3 - T4)) / 2 = NIST - laptop; delay = (P4 - P1) - (T3 - T2); and under a symmetric path
    UTC (T2 + T3) / 2 is the time at QPC (P1 + P4) / 2, within delay / 2."""
    wall = wall or precise_time_ns
    row = dict.fromkeys(COLUMNS, "") | {"server_ip": ip}
    s = (make_socket or _udp)()  # looked up at call time, so a test's patch of _udp holds
    try:
        s.settimeout(timeout_s)
        s.connect((ip, 123))  # the OS then drops datagrams from any other address
        p1, t1 = qpc(), wall()
        sent = request(t1)
        s.send(sent)
        deadline = p1 + round(timeout_s * 1e9)
        while True:
            data, addr = s.recvfrom(512)
            t4, p4 = wall(), qpc()
            try:
                if addr[0] != ip:
                    raise Stale(f"from {addr[0]}")
                fields = parse_reply(data, sent)
                break
            except Stale:
                left = (deadline - qpc()) / 1e9
                if left <= 0:
                    raise TimeoutError from None
                s.settimeout(left)
        t2, t3 = fields["t2_ns"], fields["t3_ns"]
        delay = (p4 - p1) - (t3 - t2)
        if delay < 0:
            raise BadReply(f"negative round-trip delay ({delay} ns)")
        row.update(fields, p1_qpc_ns=p1, t1_wall_ns=t1, t4_wall_ns=t4, p4_qpc_ns=p4, qpc_mid_ns=(p1 + p4) // 2,
                   utc_mid_ns=(t2 + t3) // 2, delay_ns=delay, offset_nist_minus_laptop_ns=((t2 - t1) + (t3 - t4)) // 2)
    except TimeoutError:
        row["error"] = f"timeout after {timeout_s:g} s"
    except KissOfDeath as e:
        row["error"] = f"{KOD} {e}"
    except (BadReply, OSError) as e:
        row["error"] = f"{type(e).__name__}: {e}"
    finally:
        s.close()
    row["slew_ppm"] = slew_ppm()
    return row


def today():
    """The laptop's local date: it names a new server file."""
    return _date.today().isoformat()


def _now_s():
    return time.time()


def _state(path):
    """STATE's contents; {} if it doesn't exist. A read that races another process's write (Windows refuses access
    to a file being replaced) is retried rather than taken as empty, which would skip the wait."""
    for attempt in range(20):
        try:
            return json.loads(Path(path).read_text())
        except FileNotFoundError:
            return {}
        except (PermissionError, ValueError):
            time.sleep(0.02)
    return {}


_lock = threading.Lock()  # one query at a time per process (record.py's logger thread and its main thread)


@contextmanager
def _pace_lock(path, wait=time.sleep):
    """A lock file next to STATE, so runs in other processes take their turn too (wait, query, note the time).
    A lock older than PACE_LOCK_STALE_S (a run killed while holding it; the longest holder, the stripchart, takes
    about 80 s) is taken over, and after waiting PACE_LOCK_WAIT_S we go ahead without it rather than miss a sample.
    Yields True if `wait` reported a stop while waiting: then nothing may be sent (review 2026-10-18)."""
    lock = Path(path).with_name(Path(path).name + ".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    waited, fd, stopped = 0.0, None, False
    while fd is None:
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                if _now_s() - lock.stat().st_mtime > PACE_LOCK_STALE_S:
                    lock.unlink(missing_ok=True)
                    continue
            except OSError:
                pass
            if waited >= PACE_LOCK_WAIT_S:
                break
            if wait(0.05):
                stopped = True
                break
            waited += 0.05
    try:
        yield stopped
    finally:
        if fd is not None:
            os.close(fd)
            lock.unlink(missing_ok=True)


@contextmanager
def _turn(path, wait=time.sleep, now=time.time_ns):
    """This laptop's turn to query NIST, for every kind of query (paced_query, the stripchart): one at a time in this
    process (_lock) and across processes (_pace_lock), then the wait until MIN_GAP_S after the last one. Yields
    mark(kod_ip=None, error=""), to call once the query has gone out, or None if `wait` reported a stop: then send
    nothing."""
    with _lock, _pace_lock(path, wait) as stopped:
        if stopped or _wait_turn(path, wait, now):
            yield None
        else:
            yield lambda kod_ip=None, error="": _mark(path, now, kod_ip, error)


def _wait_turn(path, wait, now):
    """Wait until MIN_GAP_S after the last query from any run on this laptop (kept in STATE). A clock that moved
    backwards can't stretch the wait past MIN_GAP_S. True if `wait` reported a stop instead."""
    gap_s = min(MIN_GAP_S, MIN_GAP_S - (now() - _state(path).get("last_query_wall_ns", 0)) / 1e9)
    return bool(gap_s > 0 and wait(gap_s))


def _mark(path, now, kod_ip=None, error=""):
    """Note the time of the query just made, and a Kiss-o'-Death server (not used again for SERVER_TTL_S). A failed
    write is reported, not raised: the exchange already happened, and losing its sample would be worse."""
    try:
        st = _state(path)
        st["last_query_wall_ns"] = now()
        if kod_ip:
            st.setdefault("kod", {})[kod_ip] = {"at_s": _now_s(), "error": error}
        path.parent.mkdir(parents=True, exist_ok=True)
        fetch.write_atomic(path, json.dumps(st, indent=2) + "\n")
    except OSError as e:
        print(f"clock: could not note the query in {path}: {e}", file=sys.stderr)


def paced_query(ip, wait=time.sleep, state=None, now=time.time_ns, **kw):
    """query() no sooner than MIN_GAP_S after the last query from any run, remembering a Kiss-o'-Death. `wait(s)`
    sleeps; if it returns True (an Event's wait: stop was asked) the query is skipped and None returned."""
    with _turn(Path(state or STATE), wait, now) as mark:
        if mark is None:
            return None
        row = query(ip, **kw)
        mark(ip if row["error"].startswith(KOD) else None, row["error"])
    return row


def _resolve(host):
    return socket.getaddrinfo(host, 123, socket.AF_INET, socket.SOCK_DGRAM)[0][4][0]


def _site(ip):
    return ip.rsplit(".", 1)[0]  # NIST's sites are on different /24s


def pick_servers(resolve=None):
    """time.nist.gov resolved once (its round robin picks one server) and, as the fallback, the first named server
    at another NIST site. Never a server that doesn't serve UTC to the public."""
    resolve, found = resolve or _resolve, []
    for host in (HOST, *FALLBACK_HOSTS):
        try:
            ip = resolve(host)
        except OSError:
            continue
        if ip not in NOT_UTC:
            found.append((host, ip))
    if not found:
        raise OSError("no NIST server could be resolved")
    (host, ip), *rest = found
    fb_host, fb_ip = next(((h, i) for h, i in rest if _site(i) != _site(ip)), (None, None))
    return {"primary": ip, "primary_host": host, "fallback": fb_ip, "fallback_host": fb_host,
            "resolved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def server_file(folder):
    """The server file in use in `folder`: the newest nist_server_<date>.json resolved under SERVER_TTL_S ago (so a
    session that runs past midnight keeps its server), else a new one named for today."""
    folder = Path(folder)
    for p in sorted(folder.glob("nist_server_*.json"), reverse=True):
        try:
            if _now_s() - datetime.fromisoformat(json.loads(p.read_text())["resolved_utc"]).timestamp() < SERVER_TTL_S:
                return p
        except (OSError, ValueError, KeyError):
            continue
    return folder / f"nist_server_{today()}.json"


def servers(folder, resolve=None, state=None):
    """The [primary, fallback] NIST IPs for `folder`, resolved once a day (server_file, write-once) so before, during
    and after use the same server; each network path has its own asymmetry, up to delay/2. A server that sent a
    Kiss-o'-Death in the last SERVER_TTL_S is dropped."""
    path = server_file(folder)
    if not path.exists():
        info = pick_servers(resolve)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(path, "x") as f:
                json.dump(info, f, indent=2)
        except FileExistsError:  # another run got there first: use its choice
            pass
    info = json.loads(path.read_text())
    dead = {ip for ip, k in _state(state or STATE).get("kod", {}).items() if _now_s() - k.get("at_s", 0) < SERVER_TTL_S}
    return [ip for ip in (info["primary"], info["fallback"]) if ip and ip not in dead]


def burst(ips, n=BURST_N, phase="before", wait=time.sleep, **kw):
    """Yield up to n rows, MIN_GAP_S apart, from the first server in `ips`; move on to the next after a
    Kiss-o'-Death or two failures in a row. The best sample is the ok row with the smallest delay (best())."""
    ips, misses = list(ips), 0
    for _ in range(n):
        if not ips:
            return
        row = paced_query(ips[0], wait=wait, **kw)
        if row is None:
            return
        row["phase"] = phase
        yield row
        misses = misses + 1 if row["error"] else 0
        if row["error"].startswith(KOD) or misses >= 2:
            ips.pop(0)
            misses = 0


def ok(rows):
    return [r for r in rows if not r["error"]]


def best(rows):
    """The ok row with the smallest round-trip delay (NTP's clock filter: the most accurate), or None."""
    return min(ok(rows), key=lambda r: r["delay_ns"], default=None)


def _open_rows(path):
    f = open(path, "x", newline="", encoding="utf-8")  # write-once
    w = csv.DictWriter(f, COLUMNS, extrasaction="ignore")
    w.writeheader()
    f.flush()
    return f, w


def read_rows(path):
    """A sample file's rows, with the ns and header columns as ints. A row that can't be read (review 2026-10-18: a
    crash or power cut mid-write leaves a last line cut short, so a field is missing, or extra, or not a number)
    keeps only its phase and becomes a failed sample with an error, never a real one, and never a crash."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for k, r in enumerate(rows):
        try:
            if None in r or None in r.values():  # DictReader's marks for an extra field and a missing one
                raise ValueError(f"{len(COLUMNS)} fields expected")
            for c in INTS:
                r[c] = int(r[c]) if r[c] != "" else None
            r["slew_ppm"] = float(r["slew_ppm"]) if r["slew_ppm"] else None
        except ValueError as e:
            rows[k] = dict.fromkeys(COLUMNS) | {"phase": r.get("phase") or "",
                                                "error": f"unreadable row, cut short? ({e})"}
    return rows


class NtpLogger:
    """SNTP samples while record.py records: one pass every `every_s` (the first after `every_s`), each row written
    and flushed at once. A pass that fails on the primary server tries the fallback (paced). Every error (DNS, the
    network, a bad reply, even a failed write) becomes a row or a printed line, never an exception in the audio loop;
    socket waits release the GIL, so the thread can't stall it."""

    def __init__(self, path, folder, every_s=EVERY_S, servers_fn=None, query_fn=None):
        self.path, self.folder, self.every_s = Path(path), Path(folder), every_s
        self._servers, self._query = servers_fn, query_fn  # None: servers and paced_query, looked up at each pass
        self._stop, self.rows, self._clock = threading.Event(), [], time.perf_counter
        self._file, self._writer = _open_rows(self.path)  # in the caller's thread: refuses an existing file
        self._thread = threading.Thread(target=self._run, name="ntp-logger", daemon=True)

    def start(self):
        self._thread.start()
        return self

    def _run(self):
        t0, k = self._clock(), 1
        while not self._stop.wait(max(0.0, t0 + k * self.every_s - self._clock())):  # a fixed 5-min grid
            self._pass()
            k += 1

    def _pass(self):
        try:
            ips = (self._servers or servers)(self.folder)  # at call time, so a test's patch of clock.servers holds
            for ip in ips[:2]:
                if self._stop.is_set():  # stopped while resolving (DNS has no timeout) or between the two tries
                    return
                row = (self._query or paced_query)(ip, wait=self._stop.wait)
                if row is None:  # stopped while waiting its turn
                    return
                self._write(row)
                if not row["error"]:
                    return
            if not ips:
                self._write(dict.fromkeys(COLUMNS, "") | {"error": "no usable NIST server today"})
        except Exception as e:  # noqa: BLE001 - nothing may reach the audio loop
            self._write(dict.fromkeys(COLUMNS, "") | {"error": f"{type(e).__name__}: {e}"})

    def _write(self, row):
        row["phase"] = "during"
        self.rows.append(row)
        try:
            self._writer.writerow(row)
            self._file.flush()
        except Exception as e:  # noqa: BLE001
            print(f"ntp logger: could not write a row: {e}", file=sys.stderr)

    def stop(self, timeout_s=TIMEOUT_S + 3):
        """Stop at once (a pass waiting its turn is cut short; one mid-query ends within TIMEOUT_S)."""
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout_s)
        self._file.close()


@dataclass(frozen=True)
class Line:
    """UTC(q) = base + q + round(alpha + skew * (q - q0)), all int ns: QPC time q -> UTC. Splitting off the big
    integer parts keeps the float math small enough to be exact to well under 1 ns."""
    q0: int
    base: int
    alpha: float
    skew: float

    def utc_ns(self, q):
        return self.base + int(q) + round(self.alpha + self.skew * (int(q) - self.q0))

    @property
    def rate_ppm(self):
        """How much faster UTC runs than QPC (positive: QPC runs slow)."""
        return self.skew * 1e6


def fit(rows, floor_ns=10**6):
    """Weighted least-squares line UTC(QPC) through the ok rows' (qpc_mid, utc_mid) pairs, weight 1/delay^2 (each
    pair is good to delay/2, so the fastest exchanges count most; delays under `floor_ns` count as `floor_ns`)."""
    rows = ok(rows)
    q = [r["qpc_mid_ns"] for r in rows]
    q0, base = q[0], rows[0]["utc_mid_ns"] - q[0]
    x = np.array([qi - q0 for qi in q], float)  # exact: well under 2**53 ns (104 days)
    y = np.array([r["utc_mid_ns"] - r["qpc_mid_ns"] - base for r in rows], float)  # ms-sized: exact
    w = 1 / np.maximum([r["delay_ns"] for r in rows], floor_ns).astype(float) ** 2
    xm, ym = (w * x).sum() / w.sum(), (w * y).sum() / w.sum()
    sxx = (w * (x - xm) ** 2).sum()
    skew = float((w * (x - xm) * (y - ym)).sum() / sxx) if sxx > 0 else 0.0
    return Line(q0, base, float(ym - skew * xm), skew)


def residuals(rows, line):
    """Each ok row's UTC minus the line's, int ns."""
    return [r["utc_mid_ns"] - line.utc_ns(r["qpc_mid_ns"]) for r in ok(rows)]


def _ms(ns):
    return round(ns / 1e6, 3)


def utc_iso(ns):
    """int ns since the epoch -> 'YYYY-MM-DDTHH:MM:SS.mmmZ', cut (not rounded) to the ms."""
    s, sub = divmod(int(ns), 10**9)
    return datetime.fromtimestamp(s, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S") + f".{sub // 10**6:03d}Z"


def tolerance_ns(delay_ns):
    """How far a sample may sit from the line (user decision 2026-10-18, Decision 10): 50 ms, or the sample's own
    error bar, half its round trip, when that is wider. A slow Wi-Fi exchange (the rehearsal's 221 ms round trip,
    good to +/-111 ms) can't test 50 ms, so it is judged by what it can measure; every precise one keeps 50 ms."""
    return max(FIT_TOL_NS, delay_ns / 2)


def within(residual_ns, delay_ns):
    """Is a sample `residual_ns` off the line close enough, given its round trip? (Decision 10.)"""
    return abs(residual_ns) <= tolerance_ns(delay_ns)


def check(rows, recording=None):
    """Gate R's clock items (Decision 2, reworded by Decision 10) over before / during / after rows: every ok sample
    within tolerance_ns (50 ms, or its own error bar when wider) of the weighted line through them (fit_ok, which
    also needs at least one ok sample before and one after), and the raw Windows offset under 1 s in every one
    (windows_offset_ok). `recording`: the (first, last) QPC ns of the audio, to
    check that the before and after samples bracket it, and that an ok sample came every 5 minutes during it
    (during_ok: no stretch of the recording longer than 1.5 x 5 min without one, so one missed pass shows)."""
    good = ok(rows)
    out = {"convention": "offset = NIST - laptop; positive = laptop behind; UTC = laptop + offset",
           "samples_ok_of": {ph: [len(ok(_in(rows, ph))), len(_in(rows, ph))] for ph in PHASES},
           "errors": [f"{r['phase']}: {r['error']}" for r in rows if r["error"]]}
    for ph in ("before", "after"):
        b = best(_in(rows, ph))
        out[f"best_{ph}"] = b and {"offset_ms": _ms(b["offset_nist_minus_laptop_ns"]),
                                   "half_delay_ms": _ms(b["delay_ns"] / 2), "server": b["server_ip"]}
    offsets = [abs(r["offset_nist_minus_laptop_ns"]) for r in good]
    out["max_abs_windows_offset_ms"] = _ms(max(offsets)) if offsets else None
    out["windows_offset_ok"] = bool(offsets) and max(offsets) < WINDOWS_TOL_NS
    if not (ok(_in(rows, "before")) and ok(_in(rows, "after"))):
        out.update(fit_ok=False, fit_problem="needs at least one ok sample before and one after")
        return out
    line = fit(good)
    res = residuals(good, line)
    tol = [tolerance_ns(r["delay_ns"]) for r in good]
    worst = max(range(len(res)), key=lambda i: abs(res[i]) / tol[i])  # the closest to (or furthest past) its limit
    precise = [abs(x) for x, t in zip(res, tol) if t == FIT_TOL_NS]
    out.update(fit_ok=all(within(x, r["delay_ns"]) for x, r in zip(res, good)), rate_ppm=round(line.rate_ppm, 3),
               max_abs_residual_ms=_ms(max(map(abs, res))),
               max_abs_residual_precise_ms=_ms(max(precise)) if precise else None,  # samples held to 50 ms
               worst_sample={"phase": good[worst]["phase"], "residual_ms": _ms(res[worst]),
                             "allowed_ms": _ms(tol[worst]), "half_delay_ms": _ms(good[worst]["delay_ns"] / 2)},
               judged_by_own_error_bar=[{"phase": r["phase"], "residual_ms": _ms(x), "allowed_ms": _ms(t)}
                                        for r, x, t in zip(good, res, tol) if t > FIT_TOL_NS],
               line=asdict(line))  # clock.Line(**line) rebuilds it
    if recording:
        first, last = recording
        before, during, after = (ok(_in(rows, ph)) for ph in PHASES)
        marks = [first, *sorted(q for q in (r["qpc_mid_ns"] for r in during) if first < q < last), last]
        gap = max(b - a for a, b in zip(marks, marks[1:]))
        out.update(brackets_ok=max(r["qpc_mid_ns"] for r in before) < first < last
                   < min(r["qpc_mid_ns"] for r in after),
                   during_n=len(marks) - 2, max_during_gap_s=round(gap / 1e9, 1),
                   during_ok=gap <= 1.5 * EVERY_S * 10**9)
    return out


def _in(rows, phase):
    return [r for r in rows if r["phase"] == phase]


def sample_files(wav):
    wav = Path(wav)
    return sorted(wav.parent.glob(wav.stem + ".ntp_*.csv"))


def report(wav, recording=None):
    """check() over every sample file next to `wav`, plus the w32tm cross-check files, if any."""
    wav = Path(wav)
    out = check([r for p in sample_files(wav) for r in read_rows(p)], recording)
    out["files"] = [p.name for p in sample_files(wav)]
    for p in sorted(wav.parent.glob(wav.stem + ".w32tm_*.txt")):
        out.setdefault("w32tm", {})[p.name] = summarize_stripchart(p.read_text(encoding="utf-8", errors="replace"))
    return out


STRIP_ROW = re.compile(r"^\s*\d+,\s*\d+,\s*(\d+),\s*([+-]?\d+\.\d+)s?,\s*([+-]?\d+\.\d+)s?\s*$", re.M)
STRIP_ERR = re.compile(r"^\s*\d+,\s*\d+,\s*\d+,\s*error:\s*(\S+)", re.M)
STRIP_HOST = re.compile(r"^Tracking \S+ \[(?:\[([0-9A-Fa-f:]+)\]|([\d.]+)):\d+\]", re.M)  # [ip:123] or [[ipv6]:123]


def parse_stripchart(text):
    """w32tm /stripchart /rdtsc output -> (samples, errors). Each sample: the FileTime column as Unix ns, the round
    trip and the offset (server - laptop, our sign) in seconds. w32tm exits 0 even when every sample times out."""
    samples = [{"wall_ns": filetime_to_unix_ns(int(ft)), "delay_s": float(d), "offset_s": float(o)}
               for ft, d, o in STRIP_ROW.findall(text)]
    return samples, STRIP_ERR.findall(text)


def summarize_stripchart(text):
    samples, errors = parse_stripchart(text)
    host = STRIP_HOST.search(text)
    return {"server": host and (host.group(1) or host.group(2)), "offsets_ms": [_ms(s["offset_s"] * 1e9) for s in samples],
            "delays_ms": [_ms(s["delay_s"] * 1e9) for s in samples], "errors": errors}


def w32tm_stripchart(path, run=subprocess.run, wait=time.sleep, state=None, qpc=time.perf_counter_ns, wall=None):
    """Decision 2's cross-check, `w32tm /stripchart /computer:time.nist.gov /samples:5 /period:16 /rdtsc` (5 queries
    16 s apart, no admin), saved verbatim between lines giving QPC and wall time at start and end, then
    `w32tm /query /status /verbose` for reference: its Phase Offset is W32Time's own model (a stale sample minus the
    slew already applied), not a measurement. Paced like every other query (_turn); None, and nothing run, if `wait`
    reported a stop."""
    wall, path = wall or precise_time_ns, Path(path)
    with _turn(Path(state or STATE), wait) as mark:
        if mark is None:
            return None
        with open(path, "x", encoding="utf-8") as f:
            f.write(f"# {' '.join(W32TM)}\n# start qpc_ns={qpc()} wall_ns={wall()}\n")
            try:
                r = run(W32TM, capture_output=True, text=True, errors="replace", timeout=240)
                f.write(r.stdout + r.stderr + f"# exit code {r.returncode}\n")
            except (OSError, subprocess.TimeoutExpired) as e:
                f.write(f"# failed: {e}\n")
            f.write(f"# end qpc_ns={qpc()} wall_ns={wall()}\n")
            mark()
            try:
                r = run(["w32tm", "/query", "/status", "/verbose"], capture_output=True, text=True, errors="replace",
                        timeout=30)
                f.write("# w32tm /query /status /verbose (W32Time's model values, not measurements):\n" + r.stdout)
            except (OSError, subprocess.TimeoutExpired) as e:
                f.write(f"# w32tm /query failed: {e}\n")
    return path


def next_free(path):
    """`path`, or path_2, path_3, ... if taken: a repeated before/after run never overwrites a raw file."""
    path = Path(path)
    free, k = path, 2
    while free.exists():
        free, k = path.with_name(f"{path.stem}_{k}{path.suffix}"), k + 1
    return free


def log_files(date, paths, source):
    """MANIFEST entries for raw clock files, each logged once (an entry already there is left alone)."""
    manifest = fetch.raw_dir(date) / "MANIFEST.json"
    have = json.loads(manifest.read_text()) if manifest.exists() else {}
    for p in map(Path, paths):
        if p.exists() and p.name not in have:
            fetch.record(date, p.name, sha256=fetch.sha256(p), bytes=p.stat().st_size, source=source,
                         fetched_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))


def _describe(row):
    off = row["offset_nist_minus_laptop_ns"]
    return f"offset {_ms(off):+.1f} ms (laptop {'behind' if off > 0 else 'ahead'}) +/- {_ms(row['delay_ns'] / 2):.1f} ms"


def run_phase(wav, phase, n=BURST_N, w32tm=False, written=None):
    """A before or after burst written to <stem>.ntp_<phase>.csv (and the stripchart, if asked). Each file goes into
    `written` as soon as it exists, so an interrupted run's files can still be logged; returns `written`."""
    wav, written = Path(wav), [] if written is None else written
    wav.parent.mkdir(parents=True, exist_ok=True)
    ips = servers(wav.parent)
    written.append(server_file(wav.parent))
    print(f"{phase}: NIST {', '.join(ips) or '(none usable today)'}; offset = NIST - laptop (+ = laptop behind)")
    path = next_free(wav.with_suffix(f".ntp_{phase}.csv"))
    print(f"  -> {path}")
    f, w = _open_rows(path)
    written.append(path)
    rows = []
    with f:
        for row in burst(ips, n, phase):
            w.writerow(row)
            f.flush()
            rows.append(row)
            print(f"  {row['server_ip']}: {row['error'] or _describe(row)}", flush=True)
    b = best(rows)
    print(f"  best: {_describe(b)}" if b else "  no ok sample")
    if w32tm:
        p = next_free(wav.with_suffix(f".w32tm_{phase}.txt"))
        print(f"w32tm stripchart (5 samples, 16 s apart) -> {p}", flush=True)
        written.append(p)
        w32tm_stripchart(p)
        print(f"  {summarize_stripchart(p.read_text(encoding='utf-8', errors='replace'))}")
    return written


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["before", "after", "report"])
    where = ap.add_mutually_exclusive_group(required=True)  # no default: a bare run once wrote into Sep 16's folder
    where.add_argument("--date", help="live: files go to data/raw/<date>/ next to audio.wav, logged in MANIFEST.json")
    where.add_argument("--out", help="the test recording's WAV path; clock files go next to it (not in MANIFEST.json)")
    ap.add_argument("--w32tm", action="store_true", help="also run and save the w32tm stripchart cross-check")
    ap.add_argument("-n", type=int, default=BURST_N, help="queries in the burst (default %(default)s)")
    args = ap.parse_args(argv)
    if args.date and args.phase != "report" and args.date != today():
        ap.error(f"--date {args.date} isn't today ({today()}): live clock samples are taken on the day; tests use --out")
    if args.out:
        wav = Path(args.out)
    else:  # a report only reads, so it makes no raw folder (review 2026-10-18); fetch.raw_dir does
        wav = (fetch.RAW / args.date if args.phase == "report" else fetch.raw_dir(args.date)) / "audio.wav"
    if args.phase == "report":
        print(json.dumps(report(wav), indent=2))
        return
    written = []
    try:
        run_phase(wav, args.phase, args.n, args.w32tm, written)
    finally:  # even when stopped or failed partway, every raw file written is logged once
        if args.date:
            log_files(args.date, written, "SNTP to NIST from clock.py (offset = NIST - laptop; QPC = perf_counter_ns)")


if __name__ == "__main__":
    main()
