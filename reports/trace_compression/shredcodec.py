"""Schema-aware comparison codec: typed columns from parsed JSON, then PPMd or zstd.

    blob = compress(raw)
    raw = decompress(blob)

Every JSON path gets a column. A column holds one tag per value (object shape,
list, string, integer, float, true, false, null, or repeat of an earlier
string), delta-coded integers, and strings. A string of eight or more
characters that already occurred becomes a reference, so `source`,
`model_name`, and a tool call ID that appears three times cost a tag each.

The codec rebuilds the bytes with json.dumps in one of four styles. A trace
that no style reproduces is stored whole (style RAW), so every trace is
byte-exact.
"""

import json
import re

import pyppmd
import zstandard
from tracecodec import PPMD, ZSTD, _read_varints, _varints

LIST, STR, INT, FLOAT, TRUE, FALSE, NULL, REF, NUM_CODES = range(9)
RAW = 4
NUMBER_ARRAY = re.compile(r"\[\n\s*([-0-9.eE+,\s]+?)\n\s*\]")


def dump(obj, style):
    """Serialize obj as indent-2 JSON.

    Style bit 0 keeps non-ASCII characters; bit 1 puts number arrays on one line.
    """
    text = json.dumps(obj, indent=2, ensure_ascii=not style & 1)
    if style & 2:
        text = NUMBER_ARRAY.sub(
            lambda m: (
                "[" + ", ".join(part.strip() for part in m.group(1).split(",")) + "]"
            ),
            text,
        )
    return text.encode("utf-8", "surrogatepass")


def parse(raw):
    """Return (obj, style) when a style reproduces raw exactly, else (None, RAW)."""
    try:
        obj = json.loads(raw)
    except (ValueError, RecursionError):
        return None, RAW
    for style in range(4):
        if dump(obj, style) == raw:
            return obj, style
    return None, RAW


class Column:
    """The values found at one JSON path."""

    __slots__ = ("tags", "strs", "ints", "floats", "kids", "elem")

    def __init__(self):
        self.tags, self.strs, self.ints, self.floats, self.kids, self.elem = (
            [],
            [],
            [],
            [],
            {},
            None,
        )


def _shred(obj):
    shapes, seen, root = {}, {}, Column()

    def walk(value, column):
        kind = type(value)
        if kind is dict:
            column.tags.append(NUM_CODES + shapes.setdefault(tuple(value), len(shapes)))
            for key, item in value.items():
                kid = column.kids.get(key)
                if kid is None:
                    kid = column.kids[key] = Column()
                walk(item, kid)
        elif kind is list:
            column.tags.append(LIST)
            column.ints.append(len(value))
            if column.elem is None:
                column.elem = Column()
            for item in value:
                walk(item, column.elem)
        elif kind is str:
            if len(value) >= 8:
                at = seen.get(value)
                if at is not None:
                    column.tags.append(REF)
                    column.ints.append(len(seen) - at)
                    return
                seen[value] = len(seen)
            column.tags.append(STR)
            column.strs.append(value)
        elif kind is int:
            column.tags.append(INT)
            column.ints.append(value)
        elif kind is float:
            column.tags.append(FLOAT)
            column.floats.append(repr(value))
        else:
            column.tags.append(
                TRUE if value is True else FALSE if value is False else NULL
            )

    walk(obj, root)
    header, tags, ints, lengths, floats, text = [], [], [], [], [], []

    def emit(column, name):
        header.append(
            [
                name,
                len(column.tags),
                len(column.strs),
                len(column.ints),
                len(column.floats),
                len(column.kids),
                column.elem is not None,
            ]
        )
        tags.extend(column.tags)
        previous = 0
        for value in column.ints:
            delta = value - previous
            ints.append(delta * 2 if delta >= 0 else -delta * 2 - 1)
            previous = value
        encoded = [value.encode("utf-8", "surrogatepass") for value in column.strs]
        lengths.extend(map(len, encoded))
        text.extend(encoded)
        floats.extend(column.floats)
        for key, kid in column.kids.items():
            emit(kid, key)
        if column.elem is not None:
            emit(column.elem, "")

    emit(root, "")
    meta = json.dumps(
        [header, [list(shape) for shape in shapes], floats], separators=(",", ":")
    ).encode()
    return [meta, _varints(tags), _varints(ints), _varints(lengths)], text


def _pack(side, text):
    parts = side + [text]
    return _varints([len(part) for part in parts]) + b"".join(parts)


def _unshred(body, gap=0):
    sizes, position = _read_varints(body, 0, 5)
    parts = []
    for size in sizes:
        parts.append(body[position : position + size])
        position += size
    header, shapes, floats = json.loads(parts[0])
    tags = iter(_read_varints(parts[1], 0, sum(row[1] for row in header))[0])
    ints = iter(_read_varints(parts[2], 0, sum(row[3] for row in header))[0])
    lengths = iter(_read_varints(parts[3], 0, sum(row[2] for row in header))[0])
    floats = iter(floats)
    text, offset = parts[4], 0
    rows = iter(header)

    def load():
        nonlocal offset
        _, num_tags, num_strs, num_ints, num_floats, num_kids, has_elem = row = next(
            rows
        )
        column = Column()
        column.tags = iter([next(tags) for _ in range(num_tags)])
        values, previous = [], 0
        for _ in range(num_ints):
            zigzag = next(ints)
            previous += zigzag // 2 if zigzag % 2 == 0 else -(zigzag + 1) // 2
            values.append(previous)
        column.ints = iter(values)
        strs = []
        for _ in range(num_strs):
            size = next(lengths)
            strs.append(text[offset : offset + size].decode("utf-8", "surrogatepass"))
            offset += size + gap
        column.strs = iter(strs)
        column.floats = iter([float(next(floats)) for _ in range(num_floats)])
        kids = [load() for _ in range(num_kids)]
        column.kids = {name: kid for name, kid in kids}
        if has_elem:
            column.elem = load()[1]
        return row[0], column

    root = load()[1]
    table = []

    def build(column):
        tag = next(column.tags)
        if tag >= NUM_CODES:
            return {key: build(column.kids[key]) for key in shapes[tag - NUM_CODES]}
        if tag == LIST:
            return [build(column.elem) for _ in range(next(column.ints))]
        if tag == STR:
            value = next(column.strs)
            if len(value) >= 8:
                table.append(value)
            return value
        if tag == REF:
            return table[len(table) - next(column.ints)]
        if tag == INT:
            return next(column.ints)
        if tag == FLOAT:
            return next(column.floats)
        return {TRUE: True, FALSE: False, NULL: None}[tag]

    return build(root)


def compress(raw, backend="ppmd"):
    """Compress one trace; the result decodes without any other trace."""
    obj, style = parse(raw)
    if style == RAW:
        body = raw
    else:
        side, strings = _shred(obj)
        body = _pack(side, b"".join(strings))
    if backend == "zstd":
        return bytes([style | 8]) + zstandard.ZstdCompressor(
            compression_params=ZSTD
        ).compress(body)
    return bytes([style]) + pyppmd.compress(body, **PPMD)


def decompress(blob):
    """Return the exact bytes that compress() received."""
    style = blob[0] & 7
    if blob[0] & 8:
        body = zstandard.ZstdDecompressor().decompress(blob[1:])
    else:
        body = pyppmd.decompress(blob[1:], **PPMD)
    return body if style == RAW else dump(_unshred(body), style)
