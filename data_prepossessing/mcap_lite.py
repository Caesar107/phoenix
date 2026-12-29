"""Minimal MCAP + ROS2 CDR reader (no external deps). Handles zstd chunks, ros2msg schemas."""
import re
import struct
from pathlib import Path

import zstandard as zstd

PRIM = {
    "bool": ("?", 1), "byte": ("B", 1), "char": ("B", 1), "int8": ("b", 1), "uint8": ("B", 1),
    "int16": ("h", 2), "uint16": ("H", 2), "int32": ("i", 4), "uint32": ("I", 4),
    "int64": ("q", 8), "uint64": ("Q", 8), "float32": ("f", 4), "float64": ("d", 8),
}


def _rd_str(buf, i):
    n = struct.unpack_from("<I", buf, i)[0]
    return buf[i + 4:i + 4 + n], i + 4 + n


class Mcap:
    def __init__(self, path):
        self.raw = Path(path).read_bytes()
        self.schemas, self.channels, self.chunks = {}, {}, []
        raw, end, off = self.raw, len(self.raw) - 8, 8
        while off < end:
            op, ln = struct.unpack_from("<BQ", raw, off)
            body = raw[off + 9:off + 9 + ln]
            off += 9 + ln
            if op == 0x03:
                sid = struct.unpack_from("<H", body, 0)[0]
                name, i = _rd_str(body, 2)
                enc, i = _rd_str(body, i)
                data, i = _rd_str(body, i)
                self.schemas[sid] = (name.decode(), enc.decode(), data.decode(errors="replace"))
            elif op == 0x04:
                cid, sid = struct.unpack_from("<HH", body, 0)
                topic, i = _rd_str(body, 4)
                self.channels[cid] = (topic.decode(), sid)
            elif op == 0x06:
                self.chunks.append(body)
            elif op == 0x02:
                break
        self.topic_ids = {}
        for cid, (t, _s) in self.channels.items():
            self.topic_ids.setdefault(t, []).append(cid)

    def schema_of(self, topic):
        cid = self.topic_ids[topic][0]
        return self.schemas[self.channels[cid][1]]

    def messages(self, topics):
        """Yield (topic, log_time_ns, payload_bytes_without_encapsulation_header)."""
        want = {}
        for t in topics:
            for cid in self.topic_ids.get(t, []):
                want[cid] = t
        dctx = zstd.ZstdDecompressor()
        for body in self.chunks:
            comp, i = _rd_str(body, 28)
            rlen = struct.unpack_from("<Q", body, i)[0]
            blob = body[i + 8:i + 8 + rlen]
            data = dctx.decompress(blob) if comp == b"zstd" else blob
            j = 0
            while j < len(data):
                op, ln = struct.unpack_from("<BQ", data, j)
                rec = data[j + 9:j + 9 + ln]
                j += 9 + ln
                if op != 0x05:
                    continue
                cid, _seq, log_t, _pub = struct.unpack_from("<HIQQ", rec, 0)
                if cid in want:
                    yield want[cid], log_t, rec[22 + 4:]


# ---- ROS2 msg schema + CDR decode ----
def parse_schema(text, root_name):
    parts = re.split(r"^={80}\n", text, flags=re.M)
    defs = {}
    for k, part in enumerate(parts):
        lines = part.splitlines()
        if k == 0:
            name = root_name
        else:
            name = lines[0].replace("MSG:", "").strip()
            lines = lines[1:]
        fields = []
        for ln in lines:
            ln = ln.split("#")[0].strip()
            if not ln:
                continue
            m = re.match(r"^(\S+)\s+(\S+)(?:\s*=.*)?$", ln)
            if not m:
                m2 = re.match(r"^(\S+)\s+(\S+)\s+.*$", ln)
                if not m2:
                    continue
                m = m2
            typ, fname = m.group(1), m.group(2)
            if "=" in ln.split(None, 2)[1] or re.match(r"^\S+\s+[A-Z0-9_]+\s*=", ln):
                continue  # constant
            fields.append((typ, fname))
        defs[name] = fields
    return defs


def _resolve(defs, typ, parent):
    if typ in defs:
        return typ
    if "/" not in typ:
        pkg = parent.split("/")[0]
        if f"{pkg}/{typ}" in defs:
            return f"{pkg}/{typ}"
        if typ == "Header":
            return "std_msgs/Header"
    return typ


class CDR:
    def __init__(self, buf):
        self.b, self.o = buf, 0

    def align(self, n):
        r = self.o % n
        if r:
            self.o += n - r

    def prim(self, t):
        fmt, sz = PRIM[t]
        self.align(sz)
        v = struct.unpack_from("<" + fmt, self.b, self.o)[0]
        self.o += sz
        return v

    def string(self):
        n = self.prim("uint32")
        s = self.b[self.o:self.o + n]
        self.o += n
        return s[:-1].decode(errors="replace") if n else ""


def decode_msg(cdr, defs, name):
    out = {}
    for typ, fname in defs[name]:
        out[fname] = decode_field(cdr, defs, typ, name)
    return out


def decode_field(cdr, defs, typ, parent):
    arr = None
    m = re.match(r"^(.*)\[(\d*)\]$", typ)
    if m:
        typ, n = m.group(1), m.group(2)
        arr = int(n) if n else -1
    m = re.match(r"^(.*)<=\d+$", typ)
    if m:
        typ = m.group(1)
    is_prim = typ in PRIM
    is_str = typ in ("string", "wstring")

    def one():
        if is_prim:
            return cdr.prim(typ)
        if is_str:
            return cdr.string()
        t = _resolve(defs, typ, parent)
        return decode_msg(cdr, defs, t)

    if arr is None:
        return one()
    if arr == -1:
        n = cdr.prim("uint32")
    else:
        n = arr
    if is_prim and typ in ("uint8", "byte", "char", "int8", "bool"):
        v = cdr.b[cdr.o:cdr.o + n]
        cdr.o += n
        return bytes(v)
    if is_prim:
        import numpy as np
        fmt, sz = PRIM[typ]
        cdr.align(sz)
        a = np.frombuffer(cdr.b, dtype="<" + fmt, count=n, offset=cdr.o).copy()
        cdr.o += n * sz
        return a
    return [one() for _ in range(n)]


class Decoder:
    def __init__(self, mcap, topic):
        name, enc, text = mcap.schema_of(topic)
        self.name = name
        self.defs = parse_schema(text, name)

    def __call__(self, payload):
        return decode_msg(CDR(payload), self.defs, self.name)
