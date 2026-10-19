"""clock.py, offline: a fake NIST server and fake clocks stand in for the network (NIST has been queried enough during
the research; only real runs query it). Sign convention under test: offset = NIST - laptop, positive = laptop behind."""
import json
import struct
import threading
import time

import pytest

import clock
import fetch

MS = 10**6
UTC0 = 1_792_000_000 * 10**9  # Oct 2026
Q0 = 123_456_789_012_345  # QPC ns at UTC0 (about 34 h of uptime)


@pytest.fixture(autouse=True)
def offline(tmp_path, monkeypatch, no_network):
    """No test may reach the network (conftest's no_network: any socket or DNS call fails) or the real pacing state."""
    monkeypatch.setattr(clock, "STATE", tmp_path / "nist_state.json")
    monkeypatch.setattr(clock, "today", lambda: "2026-10-16")


def test_the_network_guard_holds_for_default_arguments(tmp_path):
    """Review 2026-10-16 (clock-spec-1): defaults bound at import time slipped past a patch of clock's helpers."""
    with pytest.raises(AssertionError, match="network"):
        clock.query("1.2.3.4")
    with pytest.raises(AssertionError, match="network"):
        clock.servers(tmp_path)


class Sim:
    """True UTC, the laptop's wall clock (`behind_ns` behind UTC) and QPC (running `qpc_ppm` slow against UTC), plus a
    server that answers through a path of `out_ns` there and `back_ns` back, holding the packet `proc_ns`."""

    def __init__(self, behind_ns=800 * MS, out_ns=30 * MS, back_ns=30 * MS, proc_ns=1 * MS, qpc_ppm=0):
        self.utc, self.behind, self.out, self.back, self.proc, self.ppm = UTC0, behind_ns, out_ns, back_ns, proc_ns, qpc_ppm
        self.replies = []  # per query: "ok" or a fault; default ok

    def wall(self):
        return self.utc - self.behind

    def qpc(self):
        e = self.utc - UTC0
        return Q0 + e - e * self.ppm // 10**6

    def true_utc_at_qpc(self, q):  # inverse of qpc() (exact when ppm == 0)
        return UTC0 + (q - Q0) * 10**6 // (10**6 - self.ppm)

    def socket(self):
        return FakeSocket(self)


def reply(sent, t2, t3, li=0, vn=3, mode=4, stratum=1, refid=b"NIST", origin=None):
    head = bytes([li << 6 | vn << 3 | mode, stratum, 6, 0xEC]) + bytes(8) + refid + bytes(8)
    return head + (origin if origin is not None else sent[40:48]) + struct.pack(
        "!QQ", clock.unix_ns_to_ntp(t2), clock.unix_ns_to_ntp(t3))


class FakeSocket:
    def __init__(self, sim, ip=None):
        self.sim, self.queue, self.closed, self.timeouts = sim, [], False, []

    def settimeout(self, s):
        self.timeouts.append(s)

    def connect(self, addr):
        self.addr = addr

    def send(self, pkt):
        sim, kind = self.sim, (self.sim.replies.pop(0) if self.sim.replies else "ok")
        self.sent = pkt
        t2 = sim.utc + sim.out
        t3 = t2 + sim.proc
        ip = self.addr
        good = reply(pkt, t2, t3)
        self.queue = {
            "ok": [(good, ip)],
            "timeout": [],
            "stale": [(reply(pkt, t2 - 5 * 10**9, t3 - 5 * 10**9, origin=b"\1" * 8), ip), (good, ip)],  # earlier
            "elsewhere": [(good, ("10.0.0.1", 123))],
            # ntpd's Kiss-o'-Death: LI 3 (not synchronized), stratum 0, refid RATE, every timestamp our T1
            "kod": [(reply(pkt, t1 := clock.ntp_to_unix_ns(struct.unpack("!Q", pkt[40:48])[0]), t1, li=3, stratum=0,
                           refid=b"RATE"), ip)],
            "spoofed_kod": [(reply(pkt, t2, t3, stratum=0, refid=b"DENY", origin=b"\2" * 8), ip)],
            "mode3": [(reply(pkt, t2, t3, mode=3), ip)],
            "li3": [(reply(pkt, t2, t3, li=3), ip)],
            "stratum16": [(reply(pkt, t2, t3, stratum=16), ip)],
            "zero_xmit": [(good[:40] + bytes(8), ip)],
            "short": [(good[:47], ip)],
            "backwards": [(reply(pkt, t3, t2), ip)],
        }[kind]
        sim.utc = t3 + sim.back  # when the reply lands

    def recvfrom(self, n):
        if not self.queue:
            raise TimeoutError
        return self.queue.pop(0)

    def close(self):
        self.closed = True


def run(sim, ip="132.163.97.1"):
    return clock.query(ip, make_socket=sim.socket, wall=sim.wall, qpc=sim.qpc)


def test_ntp_timestamps_convert_exactly():
    assert clock.unix_ns_to_ntp(0) == clock.NTP_UNIX_S << 32
    assert clock.ntp_to_unix_ns(clock.NTP_UNIX_S << 32 | 1 << 31) == 500_000_000  # fraction 2^31 = half a second
    for ns in (UTC0, UTC0 + 1, UTC0 + 999_999_999, UTC0 + 123_456_789, 1_792_345_678_901_234_567):
        assert clock.ntp_to_unix_ns(clock.unix_ns_to_ntp(ns)) == ns  # NTP's 233 ps steps round back to the same ns
    era1 = 2_085_978_496 * 10**9  # 2036-02-07 06:28:16 UTC, where NTP seconds wrap to 0 (RFC 4330 sec. 3)
    assert clock.unix_ns_to_ntp(era1) == 0 and clock.ntp_to_unix_ns(0) == era1
    assert clock.ntp_to_unix_ns(clock.unix_ns_to_ntp(era1 + 5 * 10**9)) == era1 + 5 * 10**9


def test_request_is_48_bytes_client_v4_with_our_transmit_time():
    pkt = clock.request(UTC0 + 250 * MS)
    assert len(pkt) == 48 and pkt[0] == 0x23 and pkt[1:40] == bytes(39)  # LI 0, VN 4, mode 3; no other data
    assert clock.ntp_to_unix_ns(struct.unpack("!Q", pkt[40:48])[0]) == UTC0 + 250 * MS


def test_offset_sign_delay_and_qpc_pair():
    sim = Sim(behind_ns=800 * MS)
    r = run(sim)
    assert r["error"] == "" and r["offset_nist_minus_laptop_ns"] == 800 * MS  # laptop behind: positive
    assert r["delay_ns"] == 60 * MS  # out + back; the server's 1 ms hold is not network delay
    assert r["utc_mid_ns"] == sim.true_utc_at_qpc(r["qpc_mid_ns"])  # symmetric path: the pair is exact
    assert (r["stratum"], r["refid"], r["vn"], r["li"], r["server_ip"]) == (1, "NIST", 3, 0, "132.163.97.1")
    assert r["p1_qpc_ns"] < r["p4_qpc_ns"] and r["t1_wall_ns"] < r["t4_wall_ns"]
    ahead = run(Sim(behind_ns=-250 * MS))
    assert ahead["offset_nist_minus_laptop_ns"] == -250 * MS  # laptop ahead: negative


def test_delay_is_measured_on_qpc_not_the_wall_clock():
    sim = Sim()
    real_wall = sim.wall
    calls = []

    def stepping_wall():  # Windows steps the wall clock +1.2 s between send and receive
        calls.append(1)
        return real_wall() + (1200 * MS if len(calls) > 1 else 0)

    r = clock.query("1.2.3.4", make_socket=sim.socket, wall=stepping_wall, qpc=sim.qpc)
    assert r["delay_ns"] == 60 * MS  # unchanged: QPC never steps
    assert r["utc_mid_ns"] == sim.true_utc_at_qpc(r["qpc_mid_ns"])


def test_asymmetric_path_error_is_within_half_the_delay():
    sim = Sim(behind_ns=0, out_ns=50 * MS, back_ns=10 * MS)
    r = run(sim)
    err = r["offset_nist_minus_laptop_ns"] - 0
    assert err == 20 * MS and abs(err) <= r["delay_ns"] / 2  # (out - back) / 2, inside the delay/2 bound
    assert abs(r["utc_mid_ns"] - sim.true_utc_at_qpc(r["qpc_mid_ns"])) <= r["delay_ns"] / 2


@pytest.mark.parametrize("kind, error", [
    ("timeout", "timeout after 2 s"),
    ("kod", "kiss-o'-death RATE"),
    ("mode3", "BadReply: mode 3, not a server reply"),
    ("li3", "BadReply: server not synchronized (LI 3, stratum 1)"),
    ("stratum16", "BadReply: server not synchronized (LI 0, stratum 16)"),
    ("zero_xmit", "BadReply: zero receive or transmit timestamp"),
    ("short", "BadReply: 47-byte reply"),
    ("backwards", "BadReply: transmit time before receive time"),
    ("elsewhere", "timeout after 2 s"),  # a datagram from another address is ignored
    ("spoofed_kod", "timeout after 2 s"),  # a Kiss-o'-Death that doesn't echo our time is ignored, not obeyed
])
def test_bad_replies_become_row_errors(kind, error):
    sim = Sim()
    sim.replies = [kind]
    r = run(sim)
    assert r["error"] == error and r["offset_nist_minus_laptop_ns"] == "" and r["phase"] == ""


def test_a_stale_reply_is_skipped_for_the_real_one():
    sim = Sim()
    sim.replies = ["stale"]
    r = run(sim)
    assert r["error"] == "" and r["offset_nist_minus_laptop_ns"] == 800 * MS


def test_a_negative_delay_is_refused():
    sim = Sim(out_ns=0, back_ns=0, proc_ns=5 * MS)  # server claims a 5 ms hold inside a 5 ms round trip ...
    sim.qpc = lambda: Q0  # ... measured as 0 on QPC
    assert run(sim)["error"].startswith("BadReply: negative round-trip delay")


def test_the_socket_is_always_closed():
    socks = []
    sim = Sim()
    sim.replies = ["timeout"]

    def make():
        socks.append(sim.socket())
        return socks[-1]

    clock.query("1.2.3.4", make_socket=make, wall=sim.wall, qpc=sim.qpc)
    assert socks[0].closed and socks[0].addr == ("1.2.3.4", 123) and socks[0].timeouts[0] == 2.0


class Pace:
    """A fake wall clock and sleep for the pacing rule."""

    def __init__(self, t=UTC0, stop=False):
        self.t, self.waits, self.stop = t, [], stop

    def now(self):
        return self.t

    def wait(self, s):
        self.waits.append(s)
        self.t += round(s * 1e9)
        return self.stop


def test_queries_are_never_closer_than_16_s(tmp_path):
    sim, pace = Sim(), Pace()
    kw = dict(make_socket=sim.socket, wall=sim.wall, qpc=sim.qpc, now=pace.now, wait=pace.wait)
    assert clock.paced_query("1.2.3.4", **kw)["error"] == ""
    assert pace.waits == []  # nothing before it
    pace.t += 3 * 10**9
    clock.paced_query("1.2.3.4", **kw)
    assert pace.waits == [13.0]  # 3 s after the last one: wait out the rest of 16 s
    pace.t -= 3600 * 10**9  # the wall clock moved back an hour
    clock.paced_query("1.2.3.4", **kw)
    assert pace.waits[-1] == 16.0  # waits 16 s, not an hour
    pace.t += 16 * 10**9
    clock.paced_query("1.2.3.4", **kw)
    assert len(pace.waits) == 2  # 16 s later: no wait


def test_runs_in_other_processes_take_turns_through_a_lock_file(tmp_path, monkeypatch):
    """Review 2026-10-16 (clock-spec-2): the in-process lock let two runs query within milliseconds."""
    sim, lock = Sim(), clock.STATE.with_name(clock.STATE.name + ".lock")
    lock.write_text("")  # another run holds its turn
    waits = []

    def wait(s):  # the other run lets go after its third poll
        waits.append(s)
        if len(waits) == 3:
            lock.unlink()
        return False

    r = clock.paced_query("1.2.3.4", make_socket=sim.socket, wall=sim.wall, qpc=sim.qpc, wait=wait)
    assert r["error"] == "" and waits == [0.05, 0.05, 0.05] and not lock.exists()  # released after the query
    lock.write_text("")
    old = time.time() - clock.PACE_LOCK_STALE_S - 1
    import os

    os.utime(lock, (old, old))  # left by a run that died
    waits.clear()
    clock.paced_query("1.2.3.4", make_socket=sim.socket, wall=sim.wall, qpc=sim.qpc, now=lambda: 10**19, wait=wait)
    assert waits == [] and not lock.exists()
    lock.write_text("")  # held for good: after PACE_LOCK_WAIT_S, go ahead rather than miss the sample
    monkeypatch.setattr(clock, "PACE_LOCK_WAIT_S", 0.2)
    assert clock.paced_query("1.2.3.4", make_socket=sim.socket, wall=sim.wall, qpc=sim.qpc, now=lambda: 10**19,
                             wait=lambda s: waits.append(s))["error"] == ""
    assert waits == [0.05] * 4 + [16] and lock.exists()  # still paced; the other run's lock is left alone


def test_a_racing_state_read_is_retried_and_a_failed_write_keeps_the_sample(tmp_path, monkeypatch):
    """Review 2026-10-16 (clock-spec-2, -3): a read that raced a write came back empty (skipping the wait), and a
    failed write threw a completed exchange away."""
    clock._mark(clock.STATE, lambda: 123)
    real, fails = type(clock.STATE).read_text, [2]

    def flaky(self, *a, **kw):
        if self == clock.STATE and fails[0]:
            fails[0] -= 1
            raise PermissionError("being replaced")
        return real(self, *a, **kw)

    monkeypatch.setattr(type(clock.STATE), "read_text", flaky)
    assert clock._state(clock.STATE) == {"last_query_wall_ns": 123}

    def denied(path, text):
        raise PermissionError("Access is denied")

    monkeypatch.setattr(clock.fetch, "write_atomic", denied)
    sim = Sim()
    r = clock.paced_query("1.2.3.4", make_socket=sim.socket, wall=sim.wall, qpc=sim.qpc, now=lambda: 10**18,
                          wait=lambda s: False)
    assert r["error"] == "" and r["offset_nist_minus_laptop_ns"] == 800 * MS


def test_a_stop_while_waiting_skips_the_query(tmp_path):
    sim, pace = Sim(), Pace()
    clock.paced_query("1.2.3.4", make_socket=sim.socket, wall=sim.wall, qpc=sim.qpc, now=pace.now, wait=pace.wait)
    pace.stop = True
    sent = []
    assert clock.paced_query("1.2.3.4", make_socket=lambda: sent.append(1), now=pace.now, wait=pace.wait) is None
    assert sent == []


def test_a_stop_while_waiting_for_another_run_s_lock_sends_nothing(tmp_path):
    """Review 2026-10-18: a stop during the lock-file wait went ahead anyway when no 16 s gap was left to wait."""
    lock = clock.STATE.with_name(clock.STATE.name + ".lock")
    lock.write_text("")  # another run holds its turn
    sent, ran, waits = [], [], []

    def stop_at_once(s):
        waits.append(s)
        return True

    assert clock.paced_query("1.2.3.4", make_socket=lambda: sent.append(1), now=lambda: 10**19,
                             wait=stop_at_once) is None
    assert clock.w32tm_stripchart(tmp_path / "x.w32tm_after.txt", run=lambda *a, **kw: ran.append(a),
                                  wait=stop_at_once) is None
    assert sent == [] and ran == [] and waits == [0.05, 0.05] and not (tmp_path / "x.w32tm_after.txt").exists()
    assert lock.exists() and "last_query_wall_ns" not in clock._state(clock.STATE)  # nothing taken, nothing marked


def resolver(table):
    calls = []

    def resolve(host):
        calls.append(host)
        if table.get(host) is None:
            raise OSError("no such host")
        return table[host]

    return resolve, calls


NIST = {"time.nist.gov": "132.163.97.1", "time-a-g.nist.gov": "129.6.15.28", "time-a-wwv.nist.gov": "132.163.97.1",
        "time-a-b.nist.gov": "132.163.96.1"}


def test_servers_are_resolved_once_a_day_with_a_fallback_at_another_site(tmp_path):
    resolve, calls = resolver(NIST)
    assert clock.servers(tmp_path, resolve) == ["132.163.97.1", "129.6.15.28"]
    info = json.loads((tmp_path / "nist_server_2026-10-16.json").read_text())
    assert (info["primary_host"], info["fallback_host"]) == ("time.nist.gov", "time-a-g.nist.gov")
    n = len(calls)
    assert clock.servers(tmp_path, resolve) == ["132.163.97.1", "129.6.15.28"] and len(calls) == n  # reused


def test_server_choice_skips_ut1_and_same_site_servers(tmp_path):
    resolve, _ = resolver({**NIST, "time.nist.gov": "132.163.97.7", "time-a-g.nist.gov": None})  # ut1-wwv; no DNS
    info = clock.pick_servers(resolve)
    assert info["primary"] == "132.163.97.1" and info["fallback"] == "132.163.96.1"  # not 132.163.97.x again
    resolve, _ = resolver({**NIST, "time.nist.gov": "132.163.97.2", "time-a-g.nist.gov": None})  # time-b-wwv
    assert clock.pick_servers(resolve)["fallback"] == "132.163.96.1"  # time-a-wwv is the same site: skipped
    resolve, _ = resolver({"time.nist.gov": "129.6.15.30"})
    assert clock.pick_servers(resolve)["fallback"] is None
    assert clock.servers(tmp_path, resolve) == ["129.6.15.30"]
    with pytest.raises(OSError, match="no NIST server"):
        clock.pick_servers(resolver({})[0])


def test_a_kiss_of_death_server_is_dropped_for_24_hours(tmp_path, monkeypatch):
    clock.servers(tmp_path, resolver(NIST)[0])
    sim, pace = Sim(), Pace()
    sim.replies = ["kod"]
    r = clock.paced_query("132.163.97.1", make_socket=sim.socket, wall=sim.wall, qpc=sim.qpc, now=pace.now,
                          wait=pace.wait)
    assert r["error"] == "kiss-o'-death RATE"
    assert clock.servers(tmp_path) == ["129.6.15.28"]
    real = time.time()
    monkeypatch.setattr(clock, "_now_s", lambda: real + 23 * 3600)
    monkeypatch.setattr(clock, "today", lambda: "2026-10-17")  # past midnight, but under 24 h: still dropped
    assert clock.servers(tmp_path) == ["129.6.15.28"]
    monkeypatch.setattr(clock, "_now_s", lambda: real + 25 * 3600)
    assert clock.servers(tmp_path, resolver(NIST)[0]) == ["132.163.97.1", "129.6.15.28"]


def test_a_session_past_midnight_keeps_its_server(tmp_path, monkeypatch):
    """Review 2026-10-16 (clock-spec-7): pinning by the calendar date resolved time.nist.gov again at midnight."""
    resolve, calls = resolver(NIST)
    clock.servers(tmp_path, resolve)
    n = len(calls)
    real = time.time()
    monkeypatch.setattr(clock, "today", lambda: "2026-10-17")
    monkeypatch.setattr(clock, "_now_s", lambda: real + 3 * 3600)
    assert clock.servers(tmp_path, resolve) == ["132.163.97.1", "129.6.15.28"] and len(calls) == n
    assert clock.server_file(tmp_path).name == "nist_server_2026-10-16.json"
    monkeypatch.setattr(clock, "_now_s", lambda: real + 25 * 3600)  # a day later: resolved afresh
    assert clock.server_file(tmp_path).name == "nist_server_2026-10-17.json"
    clock.servers(tmp_path, resolve)
    assert len(calls) > n


def burst(sim, ips, n=4):
    pace = Pace()
    rows = list(clock.burst(ips, n, "after", make_socket=sim.socket, wall=sim.wall, qpc=sim.qpc, now=pace.now,
                            wait=pace.wait))
    return rows, pace


def test_burst_paces_labels_and_picks_the_fastest():
    sim = Sim()
    delays = iter([80, 56, 64, 96])
    real_send = FakeSocket.send

    def varied(self, pkt):
        sim.out = sim.back = next(delays) * MS // 2
        real_send(self, pkt)

    FakeSocket.send = varied
    try:
        rows, pace = burst(sim, ["a", "b"])
    finally:
        FakeSocket.send = real_send
    assert [r["delay_ns"] // MS for r in rows] == [80, 56, 64, 96] and {r["phase"] for r in rows} == {"after"}
    assert {r["server_ip"] for r in rows} == {"a"} and pace.waits == [16.0, 16.0, 16.0]
    assert clock.best(rows)["delay_ns"] == 56 * MS


def test_burst_moves_to_the_fallback_after_two_misses_or_a_kiss_of_death():
    sim = Sim()
    sim.replies = ["timeout", "timeout", "ok", "ok"]
    rows, _ = burst(sim, ["a", "b"])
    assert [r["server_ip"] for r in rows] == ["a", "a", "b", "b"]
    sim.replies = ["timeout", "ok", "timeout", "ok"]
    assert [r["server_ip"] for r in burst(sim, ["a", "b"])[0]] == ["a"] * 4  # misses not in a row
    sim.replies = ["kod", "ok"]
    rows, _ = burst(sim, ["a", "b"])
    assert [r["server_ip"] for r in rows] == ["a", "b", "b", "b"]
    sim.replies = ["kod"]
    assert [r["server_ip"] for r in burst(sim, ["a"])[0]] == ["a"]  # no server left: stop
    assert clock.best([{"error": "timeout", "delay_ns": None}]) is None


def rows_on_line(qs, rate_ppm=7, offset_ms=800, delay_ms=60, phase="during"):
    """Exact samples of UTC = UTC0 + (q - Q0) * (1 + rate) at QPC times qs."""
    return [{"phase": phase, "qpc_mid_ns": q, "utc_mid_ns": UTC0 + (q - Q0) + (q - Q0) * rate_ppm // 10**6,
             "delay_ns": delay_ms * MS, "offset_nist_minus_laptop_ns": offset_ms * MS, "server_ip": "a", "error": ""}
            for q in qs]


MIN = 60 * 10**9


def session(rate_ppm=7, **kw):
    before = rows_on_line([Q0 + i * 16 * 10**9 for i in range(4)], rate_ppm, phase="before", **kw)
    during = rows_on_line([Q0 + (5 + 5 * k) * MIN for k in range(14)], rate_ppm, **kw)
    after = rows_on_line([Q0 + 80 * MIN + i * 16 * 10**9 for i in range(4)], rate_ppm, phase="after", **kw)
    return before + during + after


def test_fit_recovers_the_line_to_the_nanosecond():
    rows = session(rate_ppm=-7)
    line = clock.fit(rows)
    assert abs(line.rate_ppm + 7) < 1e-6
    for q in (Q0, Q0 + 37 * MIN + 123_457, Q0 + 90 * MIN):  # inside and past the samples
        assert abs(line.utc_ns(q) - (UTC0 + (q - Q0) - 7 * (q - Q0) // 10**6)) <= 1
    assert max(map(abs, clock.residuals(rows, line))) <= 1


def test_fit_weights_fast_exchanges_over_slow_ones():
    rows = session()
    slow = rows_on_line([Q0 + 40 * MIN], delay_ms=600)[0]  # a 600 ms exchange 200 ms off the line
    slow["utc_mid_ns"] += 200 * MS
    line = clock.fit(rows + [slow])
    exact = clock.fit(rows)
    assert abs(line.utc_ns(Q0 + 40 * MIN) - exact.utc_ns(Q0 + 40 * MIN)) < 2 * MS  # weight 1/delay^2: barely moves
    assert clock.fit(rows_on_line([Q0])).skew == 0.0  # a single sample: no rate


def test_the_line_need_not_pass_through_its_first_sample():
    rows = session()
    rows[0]["utc_mid_ns"] += 30 * MS  # the reference row is 30 ms off, with next to no weight
    rows[0]["delay_ns"] = 10**7 * MS
    line = clock.fit(rows)
    q = Q0 + 40 * MIN
    assert abs(line.utc_ns(q) - (UTC0 + (q - Q0) + 7 * (q - Q0) // 10**6)) <= 1 and abs(line.alpha + 30 * MS) < 1


def test_a_sample_may_sit_50_ms_off_or_its_own_error_bar_when_wider():
    """Decision 10 (user decision 2026-10-18): 50 ms, or half the sample's round trip when that is wider."""
    assert clock.within(50 * MS, 60 * MS) and clock.within(-50 * MS, 60 * MS)
    assert not clock.within(50 * MS + 1, 60 * MS) and not clock.within(-50 * MS - 1, 100 * MS)  # 100 ms: still 50
    assert clock.within(110_600_000, 221_200_000) and not clock.within(110_600_001, 221_200_000)  # the rehearsal's
    assert clock.tolerance_ns(60 * MS) == 50 * MS and clock.tolerance_ns(221_200_000) == 110_600_000


def test_every_sample_within_its_tolerance_of_the_line():
    rows = session()
    assert clock.check(rows)["fit_ok"] is True

    def odd(off_ms, delay_ms):  # one more sample at 40 min, `off_ms` off the line
        s = rows_on_line([Q0 + 40 * MIN], delay_ms=delay_ms)[0]
        s["utc_mid_ns"] += off_ms * MS
        return clock.check(rows + [s])

    r = odd(-80, 221)  # the rehearsal's slow exchange: inside its +/-110.5 ms
    assert r["fit_ok"] is True and r["max_abs_residual_ms"] > 79 and r["max_abs_residual_precise_ms"] < 1
    assert [(j["phase"], j["allowed_ms"]) for j in r["judged_by_own_error_bar"]] == [("during", 110.5)]
    r = odd(-120, 221)  # past even its own error bar
    assert r["fit_ok"] is False and r["worst_sample"]["allowed_ms"] == 110.5
    r = odd(55, 60)  # a precise exchange 55 ms off: held to 50 ms
    assert r["fit_ok"] is False and r["worst_sample"]["allowed_ms"] == 50.0 and r["max_abs_residual_precise_ms"] > 50
    assert odd(45, 60)["fit_ok"] is True


def test_failed_rows_are_reported_but_not_fitted():
    rows = session()
    rows.append({"phase": "during", "error": "timeout after 2 s", "qpc_mid_ns": None, "utc_mid_ns": None,
                 "delay_ns": None, "offset_nist_minus_laptop_ns": None, "server_ip": "a"})
    r = clock.check(rows)
    assert r["fit_ok"] is True and r["errors"] == ["during: timeout after 2 s"] and r["samples_ok_of"]["during"] == [14, 15]


def test_the_fit_needs_samples_before_and_after():
    rows = session()
    assert clock.check([r for r in rows if r["phase"] != "after"])["fit_ok"] is False
    r = clock.check([r for r in rows if r["phase"] != "before"])
    assert r["fit_ok"] is False and "before" in r["fit_problem"] and r["best_before"] is None


def test_raw_windows_offset_must_stay_under_1_s():
    rows = session(offset_ms=999)
    assert clock.check(rows)["windows_offset_ok"] is True
    rows[5]["offset_nist_minus_laptop_ns"] = -10**9  # 1 s exactly, laptop ahead
    r = clock.check(rows)
    assert r["windows_offset_ok"] is False and r["max_abs_windows_offset_ms"] == 1000.0
    assert clock.check([])["windows_offset_ok"] is False


def test_best_before_and_after_and_convention_are_reported():
    rows = session()
    rows[1]["delay_ns"], rows[1]["offset_nist_minus_laptop_ns"] = 40 * MS, 790 * MS
    r = clock.check(rows)
    assert r["best_before"] == {"offset_ms": 790.0, "half_delay_ms": 20.0, "server": "a"}
    assert r["convention"].startswith("offset = NIST - laptop; positive = laptop behind")


def test_samples_bracket_the_recording_and_come_every_5_minutes():
    rows = session()
    rec = (Q0 + 2 * MIN, Q0 + 72 * MIN)  # 70 minutes of audio
    r = clock.check(rows, rec)
    assert r["brackets_ok"] is True and r["during_ok"] is True and r["during_n"] == 14 and r["max_during_gap_s"] == 300
    gap = [x for x in rows if x["qpc_mid_ns"] != Q0 + 40 * MIN]  # one pass missed: a 10-minute gap
    r = clock.check(gap, rec)
    assert r["during_ok"] is False and r["max_during_gap_s"] == 600
    assert clock.check(rows, (Q0 + 30 * 10**9, Q0 + 72 * MIN))["brackets_ok"] is False  # before samples after the start
    assert clock.check(rows, (Q0 + 2 * MIN, Q0 + 80 * MIN + 30 * 10**9))["brackets_ok"] is False  # after ones, before the end
    short = clock.check(rows[:4] + rows[-4:], (Q0 + 2 * MIN, Q0 + 9 * MIN))  # 7 minutes: none needed
    assert short["during_ok"] is True and short["during_n"] == 0


def test_rows_round_trip_through_the_csv(tmp_path):
    sim = Sim()
    r = run(sim)
    r["phase"] = "before"
    f, w = clock._open_rows(tmp_path / "x.ntp_before.csv")
    with f:
        w.writerow(r)
        w.writerow(dict.fromkeys(clock.COLUMNS, "") | {"phase": "before", "error": "timeout after 2 s"})
    back = clock.read_rows(tmp_path / "x.ntp_before.csv")
    assert back[0] == r and back[1]["delay_ns"] is None and back[1]["slew_ppm"] is None
    with pytest.raises(FileExistsError):  # write-once
        clock._open_rows(tmp_path / "x.ntp_before.csv")


def test_a_row_cut_short_is_a_failed_sample_not_a_crash(tmp_path):
    """Review 2026-10-18: a power cut mid-write leaves a last line cut short; read_rows raised TypeError on it, and a
    cut number would have passed for a real one."""
    sim = Sim()
    good = run(sim) | {"phase": "during"}
    p = tmp_path / "x.ntp_during.csv"
    f, w = clock._open_rows(p)
    with f:
        w.writerow(good)
        w.writerow(good)
    lines = p.read_text().splitlines()
    garbled = lines[2].split(",")
    garbled[clock.COLUMNS.index("delay_ns")] = "61x"
    for cut in (lines[2][:30], lines[2].rsplit(",", 3)[0], lines[2] + ",extra", ",".join(garbled)):
        q = tmp_path / "y.ntp_during.csv"
        q.write_text("\n".join(lines[:2] + [cut]))  # no newline at the end, as a cut file has none
        back = clock.read_rows(q)
        assert back[0] == good and back[1]["phase"] == "during" and back[1]["error"].startswith("unreadable row"), cut
        assert all(back[1][c] is None for c in clock.INTS) and clock.ok(back) == [good]
        q.unlink()
    rows = clock.read_rows(p)[:1] + [dict.fromkeys(clock.COLUMNS) | {"phase": "during", "error": "unreadable row"}]
    assert clock.check(rows)["errors"] == ["during: unreadable row"]


def test_logger_writes_during_rows_and_never_raises(tmp_path):
    seen = []

    def query_fn(ip, wait):
        seen.append(ip)
        if len(seen) == 1:
            return dict.fromkeys(clock.COLUMNS, "") | {"server_ip": ip, "error": "timeout after 2 s"}
        if len(seen) == 3:
            raise RuntimeError("boom")
        return {**rows_on_line([Q0 + len(seen)])[0], "server_ip": ip}

    log = clock.NtpLogger(tmp_path / "a.ntp_during.csv", tmp_path, every_s=0.01, servers_fn=lambda f: ["p", "f"],
                          query_fn=query_fn).start()
    deadline = time.monotonic() + 5
    while len(log.rows) < 4 and time.monotonic() < deadline:
        time.sleep(0.01)
    log.stop()
    assert seen[:2] == ["p", "f"]  # a failed pass tries the fallback
    assert [r["error"] for r in log.rows[:3]] == ["timeout after 2 s", "", "RuntimeError: boom"]
    assert all(r["phase"] == "during" for r in log.rows)
    on_disk = clock.read_rows(tmp_path / "a.ntp_during.csv")
    assert len(on_disk) == len(log.rows) and on_disk[1]["qpc_mid_ns"] == Q0 + 2


def test_logger_turns_server_lookup_failures_into_rows_and_stops_at_once(tmp_path):
    def no_servers(folder):
        raise OSError("no NIST server could be resolved")

    log = clock.NtpLogger(tmp_path / "b.ntp_during.csv", tmp_path, every_s=0.01, servers_fn=no_servers).start()
    deadline = time.monotonic() + 5
    while not log.rows and time.monotonic() < deadline:
        time.sleep(0.01)
    log.stop()
    assert log.rows[0]["error"] == "OSError: no NIST server could be resolved"
    asked = []  # outcomes are recorded here and checked in the test's thread (review 2026-10-16, clock-spec-8:
    # pytest.fail inside the logger's thread can't fail the test)
    empty = clock.NtpLogger(tmp_path / "c.ntp_during.csv", tmp_path, every_s=0.01, servers_fn=lambda f: [],
                            query_fn=lambda ip, wait: asked.append(ip)).start()
    deadline = time.monotonic() + 5
    while not empty.rows and time.monotonic() < deadline:
        time.sleep(0.01)
    empty.stop()
    assert empty.rows[0]["error"] == "no usable NIST server today" and asked == []

    started, cut_short = threading.Event(), []

    def waiting_query(ip, wait):  # a pass waiting its turn (16 s) must not hold up stop()
        started.set()
        cut_short.append(wait(16))
        return None

    slow = clock.NtpLogger(tmp_path / "d.ntp_during.csv", tmp_path, every_s=0.01, servers_fn=lambda f: ["p"],
                           query_fn=waiting_query).start()
    assert started.wait(5)
    t = time.monotonic()
    slow.stop()
    assert time.monotonic() - t < 1 and not slow._thread.is_alive() and slow.rows == [] and cut_short == [True]


def test_a_logger_stopped_while_resolving_sends_nothing(tmp_path):
    """Review 2026-10-16 (clock-spec-5): DNS has no timeout; a pass that outlived stop() still queried NIST."""
    resolving, asked = threading.Event(), []
    log = None

    def slow_servers(folder):
        resolving.set()
        log._stop.wait(5)  # DNS that answers only after the recording has stopped
        return ["p", "f"]

    log = clock.NtpLogger(tmp_path / "s.ntp_during.csv", tmp_path, every_s=0.01, servers_fn=slow_servers,
                          query_fn=lambda ip, wait: asked.append(ip))
    log.start()
    assert resolving.wait(5)
    log.stop()
    assert asked == [] and not log._thread.is_alive()


def test_logger_refuses_an_existing_file(tmp_path):
    (tmp_path / "e.ntp_during.csv").touch()
    with pytest.raises(FileExistsError):
        clock.NtpLogger(tmp_path / "e.ntp_during.csv", tmp_path)


def test_logger_passes_follow_a_fixed_grid(tmp_path):
    """Passes at k * every_s from the start, so a slow pass doesn't push every later one back; one that overruns
    its slot is followed at once. On a fake clock (review 2026-10-18: real sleeps had 0.25 s of slack on CI)."""
    now, starts, takes = [100.0], [], iter([100, 350, 100, 100, 100])

    class Stop:  # the logger's stop Event: waiting moves the fake clock on; stop once 5 passes ran
        def wait(self, s):
            now[0] += s
            return len(starts) >= 5

        def is_set(self):
            return False

        def set(self):
            pass

    def slow_query(ip, wait):
        starts.append(now[0] - 100)
        now[0] += next(takes)
        return rows_on_line([Q0])[0]

    log = clock.NtpLogger(tmp_path / "g.ntp_during.csv", tmp_path, every_s=300, servers_fn=lambda f: ["p"],
                          query_fn=slow_query)
    log._stop, log._clock = Stop(), lambda: now[0]
    log._run()  # in this thread
    log.stop()
    assert starts == [300, 600, 950, 1200, 1500]  # pushed back by each pass, they'd be 300, 700, 1350, 1750, 2150


def test_the_logger_looks_up_its_helpers_when_it_runs(tmp_path, monkeypatch):
    """Review 2026-10-18: defaults bound at import time slipped past a patch of clock.servers or clock.paced_query."""
    asked = []
    monkeypatch.setattr(clock, "servers", lambda folder: ["9.9.9.9"])
    monkeypatch.setattr(clock, "paced_query", lambda ip, wait: asked.append(ip) or rows_on_line([Q0])[0])
    log = clock.NtpLogger(tmp_path / "h.ntp_during.csv", tmp_path)
    log._pass()
    log.stop()
    assert asked == ["9.9.9.9"] and len(clock.read_rows(tmp_path / "h.ntp_during.csv")) == 1


STRIPCHART = """Tracking time.nist.gov [132.163.96.4:123].
Collecting 5 samples.
The current time is 10/16/2026 1:21:49 PM.
RdtscStart, RdtscEnd, FileTime, RoundtripDelay, NtpOffset
106651523960730, 106654608470762, 134366557091918772, +00.0713809, +00.6436085
106651523960731, 106654608470763, 134366557251918772, +00.0602000s, -00.0123000s
106651523960732, 106654608470764, 134366557411918772, error: 0x800705B4
"""  # the first row as w32tm printed it here on 2026-10-16 (no 's'); the second with one, as /dataonly prints


def test_stripchart_output_is_parsed_with_our_sign():
    samples, errors = clock.parse_stripchart(STRIPCHART)
    assert [s["offset_s"] for s in samples] == [0.6436085, -0.0123] and errors == ["0x800705B4"]
    assert samples[0]["wall_ns"] == (134366557091918772 - clock.FILETIME_UNIX) * 100
    s = clock.summarize_stripchart(STRIPCHART)
    assert s == {"server": "132.163.96.4", "offsets_ms": [643.609, -12.3], "delays_ms": [71.381, 60.2],
                 "errors": ["0x800705B4"]}


def test_a_stripchart_over_ipv6_names_its_server():
    """The rehearsal's (2026-10-18): w32tm reached time.nist.gov over IPv6, and the summary said server None."""
    text = STRIPCHART.replace("[132.163.96.4:123]", "[[2610:20:6f15:15::26]:123]")
    assert clock.summarize_stripchart(text)["server"] == "2610:20:6f15:15::26"
    assert clock.summarize_stripchart(STRIPCHART)["server"] == "132.163.96.4"


def test_w32tm_stripchart_is_saved_paced_and_write_once(tmp_path):
    calls, pace = [], Pace()

    class Done:
        def __init__(self, out):
            self.stdout, self.stderr, self.returncode = out, "", 0

    def fake_run(cmd, **kw):
        calls.append(cmd)
        return Done(STRIPCHART if "/stripchart" in cmd else "Phase Offset: 0.7908868s\n")

    clock._mark(clock.STATE, lambda: time.time_ns())  # a query just now
    p = clock.w32tm_stripchart(tmp_path / "x.w32tm_before.txt", run=fake_run, wait=pace.wait)
    assert calls[0] == ["w32tm", "/stripchart", "/computer:time.nist.gov", "/samples:5", "/period:16", "/rdtsc"]
    assert calls[1] == ["w32tm", "/query", "/status", "/verbose"]
    assert pace.waits and 15 < pace.waits[0] <= 16  # waited its turn
    text = p.read_text()
    assert text.startswith("# w32tm /stripchart") and "# start qpc_ns=" in text and "# end qpc_ns=" in text
    assert STRIPCHART in text and "not measurements" in text and "Phase Offset" in text
    with pytest.raises(FileExistsError):
        clock.w32tm_stripchart(tmp_path / "x.w32tm_before.txt", run=fake_run, wait=pace.wait)


def test_report_reads_every_file_next_to_the_recording(tmp_path):
    wav = tmp_path / "rehearsal.wav"
    rows = session()
    for phase in clock.PHASES:
        f, w = clock._open_rows(wav.with_suffix(f".ntp_{phase}.csv"))
        with f:
            for r in rows:
                if r["phase"] == phase:
                    w.writerow(r)
    (tmp_path / "rehearsal.w32tm_before.txt").write_text(STRIPCHART)
    (tmp_path / "other.ntp_before.csv").write_text("not ours")
    r = clock.report(wav, (Q0 + 2 * MIN, Q0 + 72 * MIN))
    assert r["fit_ok"] and r["during_ok"] and r["samples_ok_of"] == {"before": [4, 4], "during": [14, 14],
                                                                    "after": [4, 4]}
    assert r["files"] == ["rehearsal.ntp_after.csv", "rehearsal.ntp_before.csv", "rehearsal.ntp_during.csv"]
    assert r["w32tm"]["rehearsal.w32tm_before.txt"]["offsets_ms"] == [643.609, -12.3]


def test_the_cli_needs_a_place_and_takes_live_samples_on_the_day_only(tmp_path, monkeypatch, capsys):
    """Review 2026-10-16 (clock-spec-10): a bare run wrote into Sep 16's raw folder and MANIFEST."""
    monkeypatch.setattr(fetch, "RAW", tmp_path)  # first: even a mutant that skips the checks writes only here
    for argv in (["before"], ["before", "--date", "2026-10-28", "--out", "x.wav"],
                 ["before", "--date", "2026-10-28"]):  # no place; both; not today (today is 2026-10-16 here)
        with pytest.raises(SystemExit):
            clock.main(argv)
    clock.main(["report", "--date", "2026-10-28"])  # a report reads, any day
    assert '"fit_ok": false' in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []  # and makes no raw folder (review 2026-10-18)


def test_an_interrupted_run_still_logs_what_it_wrote(tmp_path, monkeypatch):
    """Review 2026-10-16 (clock-spec-6): a Ctrl+C mid-burst left a raw file MANIFEST never got."""
    monkeypatch.setattr(fetch, "RAW", tmp_path)

    def interrupted(wav, phase, n, w32tm, written):
        p = clock.next_free(wav.with_suffix(f".ntp_{phase}.csv"))
        p.write_text("phase\n")
        written.append(p)
        raise KeyboardInterrupt

    monkeypatch.setattr(clock, "run_phase", interrupted)
    with pytest.raises(KeyboardInterrupt):
        clock.main(["before", "--date", "2026-10-16"])
    assert "audio.ntp_before.csv" in json.loads((tmp_path / "2026-10-16" / "MANIFEST.json").read_text())


def test_run_phase_lists_each_file_as_soon_as_it_exists(tmp_path, monkeypatch):
    sim = Sim()

    def one_then_ctrl_c(ips, n, phase):
        yield clock.paced_query(ips[0], make_socket=sim.socket, wall=sim.wall, qpc=sim.qpc, wait=lambda s: False,
                                now=lambda: 10**19) | {"phase": phase}
        raise KeyboardInterrupt

    clock.servers(tmp_path, resolver(NIST)[0])
    monkeypatch.setattr(clock, "burst", one_then_ctrl_c)
    written = []
    with pytest.raises(KeyboardInterrupt):
        clock.run_phase(tmp_path / "r.wav", "before", written=written)
    assert [p.name for p in written] == ["nist_server_2026-10-16.json", "r.ntp_before.csv"]
    assert len(clock.read_rows(tmp_path / "r.ntp_before.csv")) == 1  # the row before the Ctrl+C was kept


def test_next_free_never_reuses_a_name(tmp_path):
    p = tmp_path / "audio.ntp_before.csv"
    assert clock.next_free(p) == p
    p.touch()
    assert clock.next_free(p).name == "audio.ntp_before_2.csv"
    (tmp_path / "audio.ntp_before_2.csv").touch()
    assert clock.next_free(p).name == "audio.ntp_before_3.csv"


def test_clock_files_are_logged_in_the_manifest_once(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "RAW", tmp_path)
    d = fetch.raw_dir("2026-10-28")
    a, b = d / "audio.ntp_before.csv", d / "nist_server_2026-10-16.json"
    a.write_text("x")
    b.write_text("{}")
    clock.log_files("2026-10-28", [a, b, d / "missing.csv"], "test")
    first = json.loads((d / "MANIFEST.json").read_text())
    assert set(first) == {"audio.ntp_before.csv", "nist_server_2026-10-16.json"}
    assert first["audio.ntp_before.csv"]["sha256"] == fetch.sha256(a)
    a.write_text("changed")  # (never happens to a raw file) an entry already there is not rewritten
    clock.log_files("2026-10-28", [a], "test")
    assert json.loads((d / "MANIFEST.json").read_text()) == first


def test_slew_sign_follows_the_measurement():
    assert abs(clock.slew_from(9_997_804, 10_000_000, False) - 219.65) < 0.01  # wall clock running fast
    assert clock.slew_from(10_000_000, 10_000_000, False) == 0.0
    assert clock.slew_from(9_997_804, 10_000_000, True) == 0.0
    assert clock.slew_from(10_002_000, 10_000_000, False) < 0


def test_precise_wall_clock_is_unix_ns():
    assert clock.filetime_to_unix_ns(clock.FILETIME_UNIX) == 0
    assert clock.filetime_to_unix_ns(134366557091918772) == 1_792_182_109_191_877_200  # 2026-10-16 20:21:49.19 UTC
    coarse = time.time_ns()
    precise = clock.precise_time_ns()
    assert 0 <= precise - coarse < 10**9  # the coarse clock reads the last tick, so the precise one is never behind
    reads = [clock.precise_time_ns() for _ in range(1000)]
    assert all(b >= a for a, b in zip(reads, reads[1:]))
    if clock.sys.platform == "win32":
        assert len(set(reads)) > 100  # finer than the 1-16 ms tick time.time_ns() gives on Python 3.11
        assert isinstance(clock.slew_ppm(), float)
