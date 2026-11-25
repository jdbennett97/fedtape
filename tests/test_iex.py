import gzip
import struct
from datetime import datetime

import pytest

import iex
from config import ET

# Example messages from the IEX TOPS Specification v1.66 (pp. 17, 19, 22); the spec prints times in ET.
QUOTE_EXAMPLE = bytes.fromhex("51 00 ac63c02096866d14 5a49455854202020 e4250000 241d0f0000000000 ec1d0f0000000000 e8030000")
TRADE_EXAMPLE = bytes.fromhex("54 00 c3dff705a2866d14 5a49455854202020 64000000 241d0f0000000000 968f060000000000")
BREAK_EXAMPLE = bytes.fromhex("42 00 b28fa5a0ab866d14 5a49455854202020 64000000 241d0f0000000000 968f060000000000")


def et(ns):
    return datetime.fromtimestamp(ns // 10**9, ET).strftime("%Y-%m-%d %H:%M:%S") + f".{ns % 10**9:09d}"


def test_spec_examples_decode_to_stated_values():
    mtype, flags, ts, sym, bid_size, bid, ask, ask_size = iex.QUOTE.unpack(QUOTE_EXAMPLE)
    assert (mtype, flags, sym, bid_size, bid / 1e4, ask / 1e4, ask_size) == (0x51, 0, b"ZIEXT   ", 9700, 99.05, 99.07, 1000)
    assert et(ts) == "2016-08-23 15:30:32.572715948"

    mtype, flags, ts, sym, size, price, tid = iex.TRADE.unpack(TRADE_EXAMPLE)
    assert (mtype, flags, sym, size, price / 1e4, tid) == (0x54, 0, b"ZIEXT   ", 100, 99.05, 429974)
    assert et(ts) == "2016-08-23 15:31:23.662974915"

    mtype, _, ts, _, _, _, tid = iex.TRADE.unpack(BREAK_EXAMPLE)
    assert (mtype, tid) == (0x42, 429974) and et(ts) == "2016-08-23 15:32:04.912754610"


# --- a tiny synthetic capture that exercises every layer -------------------------------------------

def block(btype, body):
    body += b"\0" * (-len(body) % 4)
    n = len(body) + 12
    return struct.pack("<II", btype, n) + body + struct.pack("<I", n)


def segment(first_seq, messages, session=7, proto=iex.TOPS_PROTOCOL, send=0):
    payload = b"".join(struct.pack("<H", len(m)) + m for m in messages)
    return iex.TP_HEADER.pack(1, 0, proto, 1, session, len(payload), len(messages), 0, first_seq, send) + payload


def frame(udp_payload, vlan=False):
    ip = bytes([0x45]) + b"\0" * 8 + bytes([17]) + b"\0" * 10  # 20-byte IPv4 header, protocol 17 = UDP
    eth = b"\0" * 12 + (b"\x81\x00\0\0" if vlan else b"") + b"\x08\x00"
    return eth + ip + b"\0" * 8 + udp_payload


def epb(ts_ns, pkt):
    return block(6, struct.pack("<IIIII", 0, ts_ns >> 32, ts_ns & 0xFFFFFFFF, len(pkt), len(pkt)) + pkt)


def trade(ts, sym, price, tid, flags=0, mtype=iex.TRADE_REPORT):
    return iex.TRADE.pack(mtype, flags, ts, sym.ljust(8).encode(), 100, round(price * 1e4), tid)


def quote(ts, sym, bid, ask):
    return iex.QUOTE.pack(iex.QUOTE_UPDATE, 0, ts, sym.ljust(8).encode(), 200, round(bid * 1e4), round(ask * 1e4), 300)


SHB = block(0x0A0D0D0A, struct.pack("<IHHq", 0x1A2B3C4D, 1, 0, -1))
IDB = block(1, struct.pack("<HHI", 1, 0, 65535) + struct.pack("<HHB3x", 9, 1, 9) + struct.pack("<HH", 0, 0))  # if_tsresol = ns


def test_gapless_reads_the_decode_stats(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(iex.config, "DERIVED", tmp_path)
    assert iex.gapless("2026-01-02") is False  # no stats: nothing proves the feed was complete
    (tmp_path / "2026-01-02").mkdir()
    stats = tmp_path / "2026-01-02" / "iex_decode_stats.json"
    for gaps, want in ((0, True), (3, False), (None, False)):
        stats.write_text(json.dumps({} if gaps is None else {"seq_gaps": gaps}))
        assert iex.gapless("2026-01-02") is want, gaps


@pytest.mark.parametrize("chunk", [1, 7, 29, 64 << 20])  # small chunks exercise blocks split across reads
def test_decode_synthetic_capture(tmp_path, monkeypatch, chunk):
    monkeypatch.setattr(iex, "CHUNK", chunk)
    t0 = 1_000 * 10**9
    shb, idb = SHB, IDB
    body = [
        epb(t0 - 60 * 10**9, frame(segment(1, [trade(t0 - 60 * 10**9, "TLT", 1.0, 1)]))),  # long before the window: skipped
        epb(t0, frame(segment(2, [trade(t0 - 1, "TLT", 2.0, 2),  # 1 ns before t0: excluded
                                  trade(t0 + 5, "TLT", 86.1234, 3, flags=0x20),
                                  quote(t0 + 6, "TLT", 86.12, 86.13),
                                  trade(t0 + 7, "MSFT", 400.0, 4)]))),
        epb(t0 + 1, frame(segment(2, [trade(t0 + 5, "TLT", 86.1234, 3)]))),  # duplicate segment (seq 2 again)
        epb(t0 + 2, frame(segment(10, [trade(t0 + 9, "TLT", 86.2, 5),  # seq jumped 6 -> 10: one gap of 4 messages
                                       trade(t0 + 10, "TLT", 86.3, 6)]), vlan=True)),
        epb(t0 + 3, frame(segment(12, [trade(t0 + 11, "TLT", 86.3, 6, mtype=iex.TRADE_BREAK)]))),  # breaks trade 6
        epb(t0 + 4, frame(segment(1, [trade(t0 + 12, "TLT", 9.0, 7)], proto=0x8004))),  # another protocol: ignored
    ]
    path = tmp_path / "x_IEXTP1_TOPS1.6.pcap.gz"
    path.write_bytes(gzip.compress(shb + idb + b"".join(body)))

    trades, quotes, stats = iex.decode(path, ["TLT"], t0, t0 + 10**9, margin_ns=10**9)
    assert trades[["ts_utc_ns", "price", "trade_id", "sale_flags"]].values.tolist() == [[t0 + 5, 86.1234, 3, 0x20], [t0 + 9, 86.2, 5, 0]]
    assert list(trades.columns[:5]) == ["ts_utc_ns", "price", "size", "symbol", "source"] and set(trades.source) == {"IEX"}
    assert quotes[["ts_utc_ns", "bid", "ask", "bid_size", "ask_size"]].values.tolist() == [[t0 + 6, 86.12, 86.13, 200, 300]]
    assert (stats["duplicate_segments"], stats["seq_gaps"], stats["seq_gap_messages"]) == (1, 1, 4)
    assert (stats["broken_trades"], stats["non_iex_packets"], stats["packets"]) == (1, 1, 6)


def test_break_after_the_window_still_cancels_its_trade(tmp_path):
    t0, t1 = 1_000 * 10**9, 1_001 * 10**9
    body = epb(t0, frame(segment(1, [trade(t0 + 5, "TLT", 86.0, 42)], send=t0))) + \
        epb(t1 + 5, frame(segment(2, [trade(t1 + 5, "TLT", 86.0, 42, mtype=iex.TRADE_BREAK)], send=t1 + 5)))
    path = tmp_path / "b.pcap.gz"
    path.write_bytes(gzip.compress(SHB + IDB + body))
    trades, _, stats = iex.decode(path, ["TLT"], t0, t1, margin_ns=10**9)
    assert trades.empty and stats["broken_trades"] == 1


def test_stop_uses_iex_send_time_not_capture_time(tmp_path):
    # the Sep 16 capture clock ran 37 s ahead of IEX's; stopping by it lost the window's last 37 s
    t0, t1, s, ahead = 1_000 * 10**9, 1_100 * 10**9, 10**9, 37 * 10**9
    body = (epb(t0 + 1 + ahead, frame(segment(1, [trade(t0 + 1, "TLT", 86.0, 1)], send=t0 + 1)))
            + epb(t1 - 1 + ahead, frame(segment(2, [quote(t1 - 1, "TLT", 86.0, 86.01)], send=t1 - 1)))
            + epb(t1 + 5 * s + ahead, frame(segment(3, [trade(t1 + 5 * s, "TLT", 86.0, 1, mtype=iex.TRADE_BREAK)],
                                                    send=t1 + 5 * s)))  # inside the margin: applied
            + epb(t1 + 11 * s + ahead, frame(segment(4, [quote(t1 + 11 * s, "TLT", 1.0, 2.0)], send=t1 + 11 * s))))
    path = tmp_path / "c.pcap.gz"
    path.write_bytes(gzip.compress(SHB + IDB + body))
    trades, quotes, stats = iex.decode(path, ["TLT"], t0, t1, margin_ns=10 * s)
    assert quotes.ts_utc_ns.tolist() == [t1 - 1] and trades.empty and stats["broken_trades"] == 1
    assert (stats["window_segments"], stats["capture_minus_send_ns"]) == (3, ahead)
    assert stats["last_send_utc_ns"] == t1 + 5 * s  # measured, not just the configured cutoff


def test_corrupt_send_time_is_an_error_not_an_early_stop(tmp_path):
    t0, s = 1_000 * 10**9, 10**9
    body = (epb(t0, frame(segment(1, [trade(t0, "TLT", 86.0, 1)], send=t0)))
            + epb(t0 + s, frame(segment(2, [trade(t0 + s, "TLT", 86.0, 2)], send=t0 + 10**6 * s))))  # far future
    path = tmp_path / "corrupt.pcap.gz"
    path.write_bytes(gzip.compress(SHB + IDB + body))
    with pytest.raises(ValueError, match="off the capture clock"):
        iex.decode(path, ["TLT"], t0, t0 + 100 * s, margin_ns=10 * s)


def test_capture_tail_without_tops_segments_still_stops(tmp_path):
    t0, t1, s = 1_000 * 10**9, 1_100 * 10**9, 10**9
    other = segment(1, [trade(t1 + 30 * s, "TLT", 9.0, 9)], proto=0x8004)  # not TOPS: never a stop on its own
    body = (epb(t0, frame(segment(1, [trade(t0, "TLT", 86.0, 1)], send=t0)))
            + epb(t1 + 30 * s, frame(other)) + epb(t1 + 40 * s, frame(other)))
    path = tmp_path / "tail.pcap.gz"
    path.write_bytes(gzip.compress(SHB + IDB + body))
    trades, _, stats = iex.decode(path, ["TLT"], t0, t1, margin_ns=10 * s)
    assert trades.trade_id.tolist() == [1] and (stats["packets"], stats["non_iex_packets"]) == (2, 0)


def test_capture_clock_behind_iex_is_an_error(tmp_path):
    t0, s = 1_000 * 10**9, 10**9
    path = tmp_path / "behind.pcap.gz"
    path.write_bytes(gzip.compress(SHB + IDB + epb(t0, frame(segment(1, [trade(t0 + 20 * s, "TLT", 86.0, 1)],
                                                                      send=t0 + 20 * s)))))
    with pytest.raises(ValueError, match="capture clock is behind"):
        iex.decode(path, ["TLT"], t0, t0 + 100 * s, margin_ns=10 * s)


def test_overlapping_segment_keeps_its_new_messages(tmp_path):
    t0 = 1_000 * 10**9
    first = [trade(t0 + i, "TLT", 86.0, 100 + i) for i in range(3)]  # seq 1-3
    again = [trade(t0 + i, "TLT", 86.0, 100 + i) for i in range(1, 6)]  # seq 2-6: 2-3 repeat, 4-6 are new
    path = tmp_path / "o.pcap.gz"
    path.write_bytes(gzip.compress(SHB + IDB + epb(t0, frame(segment(1, first))) + epb(t0 + 1, frame(segment(2, again)))))
    trades, _, stats = iex.decode(path, ["TLT"], t0, t0 + 10**9, margin_ns=10**9)
    assert trades.trade_id.tolist() == [100, 101, 102, 103, 104, 105]
    assert (stats["overlapping_segments"], stats["duplicate_segments"], stats["seq_gaps"]) == (1, 0, 0)


def test_truncated_message_is_counted_not_a_crash(tmp_path):
    t0 = 1_000 * 10**9
    seg = segment(1, [trade(t0 + 1, "TLT", 86.0, 1), trade(t0 + 2, "TLT", 86.5, 2)])
    path = tmp_path / "m.pcap.gz"
    path.write_bytes(gzip.compress(SHB + IDB + epb(t0, frame(seg[:-10]))))  # captured short: 2nd message cut off
    trades, _, stats = iex.decode(path, ["TLT"], t0, t0 + 10**9, margin_ns=10**9)
    assert trades.trade_id.tolist() == [1] and stats["malformed_segments"] == 1
    assert iex.udp_payload(b"\0" * 12 + b"\x08\x00" + b"\x45\0\0") is None  # runt frame


def test_each_interface_uses_its_own_timestamp_resolution(tmp_path):
    idb_us = block(1, struct.pack("<HHI", 1, 0, 65535) + struct.pack("<HH", 0, 0))  # no if_tsresol: microseconds
    ns = 5_000_000_000
    body = block(6, struct.pack("<IIIII", 0, ns >> 32, ns & 0xFFFFFFFF, 4, 4) + b"abcd") + \
        block(6, struct.pack("<IIIII", 1, 0, 5_000_000, 4, 4) + b"efgh")
    path = tmp_path / "i.pcap.gz"
    path.write_bytes(gzip.compress(SHB + IDB + idb_us + body))  # interface 0 in ns, interface 1 in µs
    assert [ts for ts, _ in iex.packets(path)] == [5 * 10**9, 5 * 10**9]


def test_zero_length_block_is_an_error_not_a_hang(tmp_path):
    path = tmp_path / "z.pcap.gz"
    path.write_bytes(gzip.compress(SHB + struct.pack("<II", 6, 0)))
    with pytest.raises(ValueError, match="block length"):
        list(iex.packets(path))


def test_truncated_file_is_an_error(tmp_path):
    shb = block(0x0A0D0D0A, struct.pack("<IHHq", 0x1A2B3C4D, 1, 0, -1))
    path = tmp_path / "t.pcap.gz"
    path.write_bytes(gzip.compress(shb + epb(0, frame(b""))[:-5]))
    try:
        list(iex.packets(path))
        raise AssertionError("expected ValueError")
    except ValueError as e:
        assert "truncated" in str(e)
