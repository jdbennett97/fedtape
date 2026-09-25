"""Decode IEX HIST TOPS 1.6 (pcapng, gzipped) into trades and quotes. Data provided for free by IEX.

Layers: pcapng blocks -> Ethernet/IPv4/UDP -> IEX-TP segment (40-byte header) -> TOPS messages.
Spec: IEX TOPS Specification v1.66. All fields little-endian; prices are int64 with 4 implied decimals.
"""
import gzip
import json
import struct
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

DERIVED = config.DERIVED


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
    tick = 1000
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
                    hi, lo, caplen = struct.unpack_from("<III", buf, pos + 12)
                    yield ((hi << 32) | lo) * tick, buf[pos + 28:pos + 28 + caplen]
                elif btype == 1:  # Interface Description Block
                    tick = _tick_ns(buf[pos + 8:pos + blen - 4])
                elif btype == 0x0A0D0D0A:  # Section Header Block
                    if struct.unpack_from("<I", buf, pos + 8)[0] != 0x1A2B3C4D:
                        raise ValueError("big-endian pcapng not supported")
                pos += blen
            buf = buf[pos:]
    if buf:
        raise ValueError(f"{len(buf)} trailing bytes: truncated file?")


def udp_payload(pkt):
    """Ethernet (optionally VLAN-tagged) / IPv4 / UDP -> payload bytes, or None."""
    off, ethertype = 14, int.from_bytes(pkt[12:14], "big")
    if ethertype == 0x8100:
        off, ethertype = 18, int.from_bytes(pkt[16:18], "big")
    if ethertype != 0x0800 or pkt[off + 9] != 17:
        return None
    return pkt[off + (pkt[off] & 0x0F) * 4 + 8:]


def decode(path, symbols, t0_ns, t1_ns, margin_ns=10 * NS):
    """Trades, quotes and stats for `symbols` with message timestamps in [t0_ns, t1_ns). Broken trades are removed."""
    want = {s.ljust(8).encode(): s for s in symbols}
    trades, quotes, broken = [], [], set()
    # explicit zeros, so "no gaps" is a recorded 0 rather than a missing key
    stats, next_seq = Counter(dict.fromkeys(("non_iex_packets", "duplicate_segments", "seq_gaps", "seq_gap_messages"), 0)), None
    for cap_ns, pkt in packets(path):
        stats["packets"] += 1
        if cap_ns < t0_ns - margin_ns:
            continue
        if cap_ns > t1_ns + margin_ns:
            break
        tp = udp_payload(pkt)
        if tp is None or len(tp) < TP_HEADER.size:
            stats["non_iex_packets"] += 1
            continue
        _, _, proto, _, session, _, count, _, first_seq, _ = TP_HEADER.unpack_from(tp)
        if proto != TOPS_PROTOCOL:
            stats["non_iex_packets"] += 1
            continue
        stats["window_segments"] += 1
        if count:
            if next_seq is not None and session == next_seq[0]:
                if first_seq < next_seq[1]:
                    stats["duplicate_segments"] += 1
                    continue
                if first_seq > next_seq[1]:
                    stats["seq_gaps"] += 1
                    stats["seq_gap_messages"] += first_seq - next_seq[1]
            next_seq = (session, first_seq + count)
        if not any(s in tp for s in want):
            continue
        off = TP_HEADER.size
        for _ in range(count):
            (mlen,) = struct.unpack_from("<H", tp, off)
            m, off = off + 2, off + 2 + mlen
            mtype = tp[m]
            if mtype in (TRADE_REPORT, TRADE_BREAK):
                _, flags, ts, sym, size, price, tid = TRADE.unpack_from(tp, m)
                if sym in want and mtype == TRADE_BREAK:
                    broken.add(tid)  # a break can come later than the window; it still cancels its trade
                elif sym in want and t0_ns <= ts < t1_ns:
                    trades.append((ts, price / 1e4, size, want[sym], flags, tid))
            elif mtype == QUOTE_UPDATE:
                _, flags, ts, sym, bid_size, bid, ask, ask_size = QUOTE.unpack_from(tp, m)
                if sym in want and t0_ns <= ts < t1_ns:
                    quotes.append((ts, want[sym], bid_size, bid / 1e4, ask / 1e4, ask_size, flags))
    t_all = pd.DataFrame(trades, columns=["ts_utc_ns", "price", "size", "symbol", "sale_flags", "trade_id"])
    t = t_all[~t_all.trade_id.isin(broken)].assign(source="IEX")
    q = pd.DataFrame(quotes, columns=["ts_utc_ns", "symbol", "bid_size", "bid", "ask", "ask_size", "quote_flags"]).assign(source="IEX")
    # ponytail: breaks later than t1 + margin are never read (decoding stops there); scan to EOF if that matters
    stats.update(trades=len(t), quotes=len(q), broken_trades=int(t_all.trade_id.isin(broken).sum()))
    order = ["ts_utc_ns", "price", "size", "symbol", "source", "sale_flags", "trade_id"]
    return (t[order].sort_values("ts_utc_ns", kind="stable").reset_index(drop=True),
            q.sort_values("ts_utc_ns", kind="stable").reset_index(drop=True), dict(stats))


def build(date=config.DATE):
    """Decode the day's raw TOPS file once for every IEX instrument and cache per-symbol parquet in data/derived/."""
    raw = next((config.RAW / date).glob("*_IEXTP1_TOPS1.6.pcap.gz"))
    symbols = [s for s, src in INSTRUMENTS.items() if src == "iex_hist"]
    trades, quotes, stats = decode(raw, symbols, *config.WINDOW_NS)
    out = DERIVED / date
    out.mkdir(parents=True, exist_ok=True)
    for s in symbols:
        trades[trades.symbol == s].to_parquet(out / f"trades_{s}_iex.parquet", index=False)
        quotes[quotes.symbol == s].to_parquet(out / f"quotes_{s}_iex.parquet", index=False)
    (out / "iex_decode_stats.json").write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")
    return stats


def trades(symbol, date=config.DATE):
    """The iex_hist fetcher: standard columns (ts_utc_ns, price, size, symbol, source) plus sale_flags and trade_id."""
    return pd.read_parquet(DERIVED / date / f"trades_{symbol}_iex.parquet")


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
