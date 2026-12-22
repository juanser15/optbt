"""Low-memory reader for daily OHLCV DBN files (zstd). The vendor library turns every symbol mapping into Python objects,
several GB for an ALL_SYMBOLS OPRA month since 2023; this walks the metadata bytes and yields the records as numpy.

Layout: 'DBN' + version u8 + metadata length u32, then 100 fixed bytes, a schema definition (length u32), and four
lists (symbols, partial, not_found, mappings). Record: length u8, rtype u8, publisher u16, instrument u32, ts_event u64,
open/high/low/close i64 (1e-9 $), volume u64."""
from __future__ import annotations

import struct
from array import array

import numpy as np
import zstandard

OHLCV = np.dtype([("length", "u1"), ("rtype", "u1"), ("publisher_id", "<u2"), ("instrument_id", "<u4"), ("ts_event", "<u8"),
                  ("open", "<i8"), ("high", "<i8"), ("low", "<i8"), ("close", "<i8"), ("volume", "<u8")])
UNDEF = np.iinfo(np.int64).max


class DailyBars:
    def __init__(self, path: str):
        self._f = open(path, "rb")
        self._r = zstandard.ZstdDecompressor().stream_reader(self._f, read_across_frames=True)
        magic, ver, n = struct.unpack("<3sBI", self._read(8))
        if magic != b"DBN" or ver not in (1, 2, 3):
            raise ValueError(f"{path}: not a DBN v1-3 file")
        self.version = ver
        md = self._read(n)
        self.cstr = 22 if ver == 1 else struct.unpack_from("<H", md, 45)[0]
        self.start = np.datetime64(struct.unpack_from("<Q", md, 18)[0], "ns")
        self.schema = struct.unpack_from("<H", md, 16)[0]
        self._md = md

    def _read(self, n: int) -> bytes:
        out = bytearray(n)
        view, k = memoryview(out), 0
        while k < n:
            m = self._r.readinto(view[k:])
            if not m:
                raise EOFError("truncated DBN file")
            k += m
        view.release()
        return out

    def mappings(self, keep=None):
        """Symbols once, intervals compactly: (osi (S, 21) uint8, sym index u4, instrument_id u4, start u4, end u4), dates
        as int YYYYMMDD, end exclusive. Only full 21-character symbols; keep(bytes) -> bool drops symbols early (since 2025
        an OPRA id can change daily: one month holds tens of millions of intervals)."""
        md, w = self._md, self.cstr
        p = 100
        p += 4 + struct.unpack_from("<I", md, p)[0]
        for _ in range(3):
            p += 4 + w * struct.unpack_from("<I", md, p)[0]
        n = struct.unpack_from("<I", md, p)[0]
        p += 4
        six, ids, st, en, sy, ns = array("I"), array("I"), array("I"), array("I"), bytearray(), 0
        u4, dates = struct.Struct("<I"), struct.Struct("<II")
        for _ in range(n):
            sym = bytes(md[p:p + 21])
            full = md[p + 21] == 0 and md[p + 20] != 0
            k = u4.unpack_from(md, p + w)[0]
            p += w + 4
            if full and (keep is None or keep(sym)):
                sy += sym
                for _ in range(k):
                    a, b = dates.unpack_from(md, p)
                    q = p + 8
                    six.append(ns); ids.append(int(md[q:md.index(0, q)])); st.append(a); en.append(b)
                    p += 8 + w
                ns += 1
            else:
                p += k * (8 + w)
        if p != len(md) and any(md[p:]):
            raise ValueError("DBN metadata not fully consumed")
        self._md = b""
        del md
        u = lambda x: np.frombuffer(x, np.uint32)
        return np.frombuffer(bytes(sy), np.uint8).reshape(-1, 21), u(six), u(ids), u(st), u(en)

    def records(self, count: int = 1_000_000):
        sz, rest = OHLCV.itemsize, b""
        while True:
            b = self._r.read(count * sz)
            if not b:
                break
            b = rest + b
            m = len(b) // sz * sz
            rest = b[m:]
            x = np.frombuffer(b[:m], OHLCV)
            if len(x) and ((x["length"] != sz // 4).any()):
                raise ValueError("unexpected record size: not an ohlcv file")
            yield x
        if rest:
            raise EOFError("trailing partial record")
