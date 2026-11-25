"""Decode IEX HIST TOPS 1.6 (pcapng, gzipped) into trades and quotes. Data provided for free by IEX.

Layers: pcapng blocks -> Ethernet/IPv4/UDP -> IEX-TP segment (40-byte header) -> TOPS messages.
Spec: IEX TOPS Specification v1.66. All fields little-endian; prices are int64 with 4 implied decimals.
"""
import gzip
import json
import struct
import sys
import time
from collections import Counter

import pandas as pd

import config
from instruments import INSTRUMENTS

NS = 10**9
CHUNK = 64 << 20
TOPS_PROTOCOL = 0x8003
TP_HEADER = struct.Struct("<BBHIIHHqqq")  # version, reserved, protocol, channel, session, payload len, msg count, offset, first seq, send time
TRADE = struct.Struct("<BBq8sIqq")  # type, sale-condition flags, timestamp, symbol, size, price, trade id (38 bytes)
QUOTE = struct.Struct("<BBq8sIqqI")  # type, flags, timestamp, symbol, bid size, bid, ask, ask size (42 bytes)
TRADE_REPORT, TRADE_BREAK, QUOTE_UPDATE = 0x54, 0x42, 0x51


def _tick_ns(idb_body):
    """Nanoseconds per timestamp tick from an Interface Description Block's if_tsresol option (default 1 µs)."""
    pos = 8  # linktype(2) reserved(2) snaplen(4)
    while pos + 4 <= len(idb_body):
        code, length = struct.unpack_from("<HH", idb_body, pos)
        if code == 0:
            break
        if code == 9:
            v = idb_body[pos + 4]
            if v & 0x80 or v > 9:
                raise NotImplementedError(f"if_tsresol {v:#x}")  # ponytail: binary / sub-ns resolutions unused by IEX
            return 10 ** (9 - v)
        pos += 4 + (length + 3) // 4 * 4
    return 1000


def packets(path):
    """Yield (capture_time_ns, packet bytes) for each Enhanced Packet Block."""
    ticks = []  # ns per timestamp tick, one per Interface Description Block, indexed by the EPB's interface id
    with gzip.open(path, "rb") as f:
        buf = b""
        while chunk := f.read(CHUNK):
            buf = buf + chunk if buf else chunk
            pos, n = 0, len(buf)
            while pos + 8 <= n:
                btype, blen = struct.unpack_from("<II", buf, pos)
                if blen < 12 or blen % 4:  # also rejects a classic-pcap header fast (blen 262146)
                    raise ValueError(f"bad pcapng block length {blen}")
                if pos + blen > n:
                    break
                if btype == 6:  # Enhanced Packet Block
                    iface, hi, lo, caplen = struct.unpack_from("<IIII", buf, pos + 8)
                    if iface >= len(ticks):
                        raise ValueError(f"packet on interface {iface} before its Interface Description Block")
                    yield ((hi << 32) | lo) * ticks[iface], buf[pos + 28:pos + 28 + caplen]
                elif btype == 1:  # Interface Description Block
                    ticks.append(_tick_ns(buf[pos + 8:pos + blen - 4]))
                elif btype == 0x0A0D0D0A:  # Section Header Block: a new section renumbers its interfaces
                    if struct.unpack_from("<I", buf, pos + 8)[0] != 0x1A2B3C4D:
                        raise ValueError("big-endian pcapng not supported")
                    ticks = []
                pos += blen
            buf = buf[pos:]
    if buf:
        raise ValueError(f"{len(buf)} trailing bytes: truncated file?")


def udp_payload(pkt):
    """Ethernet (optionally VLAN-tagged) / IPv4 / UDP -> payload bytes, or None (also for runt or truncated frames)."""
    off, ethertype = 14, int.from_bytes(pkt[12:14], "big")
    if ethertype == 0x8100:
        off, ethertype = 18, int.from_bytes(pkt[16:18], "big")
    if ethertype != 0x0800 or len(pkt) < off + 20 or pkt[off + 9] != 17:
        return None
    start = off + (pkt[off] & 0x0F) * 4 + 8
    return pkt[start:] if len(pkt) >= start else None


def decode(path, symbols, t0_ns, t1_ns, margin_ns=10 * NS, progress_every=20_000_000):
    """Trades, quotes and stats for `symbols` with message timestamps in [t0_ns, t1_ns). Broken trades are removed.

    Reading stops at the first IEX-TP segment that IEX sent after t1_ns + margin_ns, so a trade break sent later that
    day is never seen; the cutoff is stats["read_until_utc_ns"], and stats["last_send_utc_ns"] records how far IEX's
    feed was actually read. The stop uses IEX's send time, not the capture clock: on Sep 16 the capture clock ran
    37.000 s ahead of IEX's clock (TAI vs UTC, it seems), and stopping by it cut the last 37 s of the window (found in the
    Step 5 review, 2026-10-02). Every segment's capture-minus-send offset must stay within margin_ns of the first one's,
    so a corrupt send time raises instead of silently ending the decode."""
    want = {s.ljust(8).encode(): s for s in symbols}
    trades, quotes, broken = [], [], set()
    # explicit zeros, so "no gaps" is a recorded 0 rather than a missing key
    stats, next_seq = Counter(dict.fromkeys(("non_iex_packets", "duplicate_segments", "overlapping_segments",
                                             "seq_gaps", "seq_gap_messages", "malformed_segments"), 0)), None
    started, offset = time.monotonic(), None  # offset: capture clock minus IEX's send time, from the first segment
    for cap_ns, pkt in packets(path):
        stats["packets"] += 1
        if progress_every and stats["packets"] % progress_every == 0:
            s = time.monotonic() - started
            print(f"{stats['packets'] / 1e6:.0f}M packets in {s / 60:.1f} min ({s / stats['packets'] * 1e6:.1f} us/packet), "
                  f"capture time {time.strftime('%H:%M:%S', time.gmtime(cap_ns // NS))} UTC", file=sys.stderr, flush=True)
        if cap_ns < t0_ns - margin_ns:  # a fast skip: the capture clock runs ahead of IEX's (checked below)
            continue
        if offset is not None and cap_ns - offset > t1_ns + 2 * margin_ns:
            break  # backstop for a capture whose tail holds no TOPS segment to stop on
        tp = udp_payload(pkt)
        if tp is None or len(tp) < TP_HEADER.size:
            stats["non_iex_packets"] += 1
            continue
        _, _, proto, _, session, _, count, _, first_seq, send_ns = TP_HEADER.unpack_from(tp)
        if proto != TOPS_PROTOCOL:
            stats["non_iex_packets"] += 1
            continue
        if offset is None:
            if cap_ns - send_ns < -margin_ns:
                raise ValueError("the capture clock is behind IEX's send time by more than the margin, so the fast "
                                 "skip before the window could have dropped messages")
            offset = stats["capture_minus_send_ns"] = cap_ns - send_ns
        elif abs(cap_ns - send_ns - offset) > margin_ns:
            raise ValueError(f"a segment's send time is {(cap_ns - send_ns - offset) / NS:+.3f} s off the capture "
                             "clock's usual offset: a corrupt send time would end the decode early")
        if send_ns > t1_ns + margin_ns:
            break
        stats["last_send_utc_ns"] = send_ns
        stats["window_segments"] += 1
        skip = 0  # leading messages already seen (a retransmission that overlaps what we have)
        if count:
            if next_seq is not None and session == next_seq[0]:
                if first_seq + count <= next_seq[1]:
                    stats["duplicate_segments"] += 1
                    continue
                if first_seq < next_seq[1]:
                    stats["overlapping_segments"] += 1
                    skip = next_seq[1] - first_seq
                elif first_seq > next_seq[1]:
                    stats["seq_gaps"] += 1
                    stats["seq_gap_messages"] += first_seq - next_seq[1]
            next_seq = (session, first_seq + count)
        if not any(s in tp for s in want):
            continue
        off = TP_HEADER.size
        for k in range(count):
            if off + 2 > len(tp):
                stats["malformed_segments"] += 1
                break
            (mlen,) = struct.unpack_from("<H", tp, off)
            m, off = off + 2, off + 2 + mlen
            if off > len(tp):  # message runs past the captured bytes
                stats["malformed_segments"] += 1
                break
            if k < skip or mlen == 0:
                continue
            mtype = tp[m]
            if mtype in (TRADE_REPORT, TRADE_BREAK) and mlen >= TRADE.size:
                _, flags, ts, sym, size, price, tid = TRADE.unpack_from(tp, m)
                if sym in want and mtype == TRADE_BREAK:
                    broken.add(tid)  # a break can come later than the window; it still cancels its trade
                elif sym in want and t0_ns <= ts < t1_ns:
                    trades.append((ts, price / 1e4, size, want[sym], flags, tid))
            elif mtype == QUOTE_UPDATE and mlen >= QUOTE.size:
                _, flags, ts, sym, bid_size, bid, ask, ask_size = QUOTE.unpack_from(tp, m)
                if sym in want and t0_ns <= ts < t1_ns:
                    quotes.append((ts, want[sym], bid_size, bid / 1e4, ask / 1e4, ask_size, flags))
    t_all = pd.DataFrame(trades, columns=["ts_utc_ns", "price", "size", "symbol", "sale_flags", "trade_id"])
    t = t_all[~t_all.trade_id.isin(broken)].assign(source="IEX")
    q = pd.DataFrame(quotes, columns=["ts_utc_ns", "symbol", "bid_size", "bid", "ask", "ask_size", "quote_flags"]).assign(source="IEX")
    # ponytail: breaks later than t1 + margin are never read (decoding stops there); scan to EOF if that matters
    stats.update(trades=len(t), quotes=len(q), broken_trades=int(t_all.trade_id.isin(broken).sum()),
                 read_until_utc_ns=t1_ns + margin_ns, decode_seconds=round(time.monotonic() - started))
    order = ["ts_utc_ns", "price", "size", "symbol", "source", "sale_flags", "trade_id"]
    return (t[order].sort_values("ts_utc_ns", kind="stable").reset_index(drop=True),
            q.sort_values("ts_utc_ns", kind="stable").reset_index(drop=True), dict(stats))


def build(date=config.DATE):
    """Decode the day's raw TOPS file once for every IEX instrument and cache per-symbol parquet in data/derived/."""
    raw = next((config.RAW / date).glob("*_IEXTP1_TOPS1.6.pcap.gz"), None)
    if raw is None:
        raise FileNotFoundError(f"no IEX TOPS 1.6 file in {config.RAW / date} (run: python fetch.py iex {date})")
    symbols = [s for s, src in INSTRUMENTS.items() if src == "iex_hist"]
    trades, quotes, stats = decode(raw, symbols, *config.window_ns(date))
    out = config.derived_dir(date)
    for s in symbols:
        trades[trades.symbol == s].to_parquet(out / f"trades_{s}_iex.parquet", index=False)
        quotes[quotes.symbol == s].to_parquet(out / f"quotes_{s}_iex.parquet", index=False)
    (out / "iex_decode_stats.json").write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")
    return stats


def gapless(date=config.DATE):
    """True when the day's decode lost no IEX messages (0 sequence gaps), so a quote that hasn't changed is still
    IEX's standing quote, not a hole in the data. False if the decode stats are missing."""
    p = config.DERIVED / date / "iex_decode_stats.json"
    return p.exists() and json.loads(p.read_text()).get("seq_gaps") == 0


def paths(symbol, date=config.DATE):
    """The decoded files the readers below return."""
    out = config.DERIVED / date
    return {"trades": out / f"trades_{symbol}_iex.parquet", "quotes": out / f"quotes_{symbol}_iex.parquet"}


def trades(symbol, date=config.DATE):
    """The iex_hist trade reader: standard columns (ts_utc_ns, price, size, symbol, source) plus sale_flags and
    trade_id."""
    return pd.read_parquet(paths(symbol, date)["trades"])


def quotes(symbol, date=config.DATE):
    """IEX's own best bid and offer: ts_utc_ns, symbol, bid_size, bid, ask, ask_size, quote_flags, source. Rows that
    share a timestamp are in feed order (decode's stable sort)."""
    return pd.read_parquet(paths(symbol, date)["quotes"])


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
