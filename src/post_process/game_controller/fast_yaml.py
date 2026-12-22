"""Generic streaming YAML loader backed by PyYAML's libyaml CParser.

Skips PyYAML's pure-Python Node/Constructor/Resolver overhead while keeping
full YAML support (arbitrary indentation, key order, flow/block styles,
comments, quotes, anchors/aliases, ISO timestamps, and custom !tags).
"""

import io
import multiprocessing
import os
from contextlib import nullcontext

import yaml
from yaml._yaml import CParser
from yaml.constructor import SafeConstructor
from yaml.events import (
    AliasEvent,
    DocumentEndEvent,
    DocumentStartEvent,
    MappingEndEvent,
    MappingStartEvent,
    ScalarEvent,
    SequenceEndEvent,
    SequenceStartEvent,
    StreamEndEvent,
    StreamStartEvent,
)

_SAFE_CONSTRUCTOR = SafeConstructor()
_TIMESTAMP_RE = SafeConstructor.timestamp_regexp

_CONSTANTS = {
    "": None,
    "null": None,
    "Null": None,
    "NULL": None,
    "~": None,
    "true": True,
    "True": True,
    "TRUE": True,
    "false": False,
    "False": False,
    "FALSE": False,
    "yes": True,
    "Yes": True,
    "YES": True,
    "no": False,
    "No": False,
    "NO": False,
    "on": True,
    "On": True,
    "ON": True,
    "off": False,
    "Off": False,
    "OFF": False,
    ".inf": float("inf"),
    ".Inf": float("inf"),
    ".INF": float("inf"),
    "+.inf": float("inf"),
    "+.Inf": float("inf"),
    "+.INF": float("inf"),
    "-.inf": float("-inf"),
    "-.Inf": float("-inf"),
    "-.INF": float("-inf"),
    ".nan": float("nan"),
    ".NaN": float("nan"),
    ".NAN": float("nan"),
}
_SENTINEL = object()

_YAML_STR = "tag:yaml.org,2002:str"
_YAML_NULL = "tag:yaml.org,2002:null"
_YAML_BOOL = "tag:yaml.org,2002:bool"
_YAML_INT = "tag:yaml.org,2002:int"
_YAML_FLOAT = "tag:yaml.org,2002:float"
_YAML_TIMESTAMP = "tag:yaml.org,2002:timestamp"
_STANDARD_TAGS = frozenset(
    (_YAML_STR, _YAML_NULL, _YAML_BOOL, _YAML_INT, _YAML_FLOAT, _YAML_TIMESTAMP)
)


def _parse_standard_tag(val, tag):
    if tag == _YAML_STR:
        return val
    if tag == _YAML_NULL:
        return _SAFE_CONSTRUCTOR.construct_yaml_null(yaml.ScalarNode(tag, val))
    if tag == _YAML_BOOL:
        return _SAFE_CONSTRUCTOR.construct_yaml_bool(yaml.ScalarNode(tag, val))
    if tag == _YAML_INT:
        return _SAFE_CONSTRUCTOR.construct_yaml_int(yaml.ScalarNode(tag, val))
    if tag == _YAML_FLOAT:
        return _SAFE_CONSTRUCTOR.construct_yaml_float(yaml.ScalarNode(tag, val))
    if tag == _YAML_TIMESTAMP:
        return _SAFE_CONSTRUCTOR.construct_yaml_timestamp(yaml.ScalarNode(tag, val))
    return val


def _parse_scalar(val, is_plain, tag):
    if tag is not None:
        if tag in _STANDARD_TAGS:
            return _parse_standard_tag(val, tag)
        # Custom tag on a scalar: keep raw string value (matches GCLoader.construct_scalar).
        return val

    if not is_plain:
        return val

    const = _CONSTANTS.get(val, _SENTINEL)
    if const is not _SENTINEL:
        return const

    c0 = val[0]
    n = len(val)
    if (
        "0" <= c0 <= "9"
        or c0 == "."
        or ((c0 == "-" or c0 == "+") and n > 1 and ("0" <= val[1] <= "9" or val[1] == "."))
    ):
        if c0 == "0" and n > 1:
            c1 = val[1]
            if c1 in ("x", "X", "b", "B"):
                try:
                    return int(val, 0)
                except ValueError:
                    pass
            elif "0" <= c1 <= "9":
                if all("0" <= ch <= "7" for ch in val):
                    return int(val, 8)
                return val
        else:
            try:
                return int(val)
            except ValueError:
                pass

        # Guard against bare inf/nan strings that Python float() accepts (YAML 1.1 requires leading dot).
        if val[-1] not in ("f", "F", "n", "N"):
            try:
                return float(val)
            except ValueError:
                pass

        if "0" <= c0 <= "9" and n >= 8 and "-" in val:
            if _TIMESTAMP_RE.match(val):
                return _SAFE_CONSTRUCTOR.construct_yaml_timestamp(
                    yaml.ScalarNode(_YAML_TIMESTAMP, val)
                )

    return val


def _read_node(get_ev, first_ev, tag_handlers, anchors):
    """Build a single Python object from libyaml events starting at first_ev.

    Finished mappings and sequences are attached to their parent on EndEvent
    (after running any tag handler), allowing handlers to mutate in place or
    return a completely different replacement object.
    """
    t = type(first_ev)
    if t is ScalarEvent:
        val = _parse_scalar(first_ev.value, first_ev.implicit[0], first_ev.tag)
        tag = first_ev.tag
        if tag is not None and tag_handlers is not None:
            handler = tag_handlers.get(tag)
            if handler is not None:
                val = handler(val, "scalar")
        if first_ev.anchor is not None:
            anchors[first_ev.anchor] = val
        return val
    if t is AliasEvent:
        return anchors[first_ev.anchor]

    MS = MappingStartEvent
    ME = MappingEndEvent
    SS = SequenceStartEvent
    SE = SequenceEndEvent
    SC = ScalarEvent
    AL = AliasEvent

    if t is MS:
        cur = {}
        cur_type = 1  # expecting mapping key
    elif t is SS:
        cur = []
        cur_type = 0  # sequence element
    else:
        raise ValueError(f"Unexpected YAML event: {first_ev!r}")

    cur_tag = first_ev.tag
    cur_anchor = first_ev.anchor
    if cur_anchor is not None:
        anchors[cur_anchor] = cur

    stack = []
    keys = []

    while True:
        ev = get_ev()
        t = type(ev)

        if t is SC:
            val = _parse_scalar(ev.value, ev.implicit[0], ev.tag)
            tag = ev.tag
            if tag is not None and tag_handlers is not None:
                handler = tag_handlers.get(tag)
                if handler is not None:
                    val = handler(val, "scalar")
            if ev.anchor is not None:
                anchors[ev.anchor] = val
            if cur_type == 1:
                keys.append(val)
                cur_type = 2
            elif cur_type == 2:
                cur[keys.pop()] = val
                cur_type = 1
            else:
                cur.append(val)

        elif t is MS:
            stack.append((cur, cur_type, cur_tag, cur_anchor))
            cur = {}
            cur_type = 1
            cur_tag = ev.tag
            cur_anchor = ev.anchor
            if cur_anchor is not None:
                anchors[cur_anchor] = cur

        elif t is SS:
            stack.append((cur, cur_type, cur_tag, cur_anchor))
            cur = []
            cur_type = 0
            cur_tag = ev.tag
            cur_anchor = ev.anchor
            if cur_anchor is not None:
                anchors[cur_anchor] = cur

        elif t is ME or t is SE:
            obj = cur
            if cur_tag is not None and tag_handlers is not None:
                handler = tag_handlers.get(cur_tag)
                if handler is not None:
                    obj = handler(obj, "mapping" if t is ME else "sequence")
                    if cur_anchor is not None:
                        anchors[cur_anchor] = obj
            if not stack:
                return obj
            cur, cur_type, cur_tag, cur_anchor = stack.pop()
            if cur_type == 1:
                keys.append(obj)
                cur_type = 2
            elif cur_type == 2:
                cur[keys.pop()] = obj
                cur_type = 1
            else:
                cur.append(obj)

        elif t is AL:
            val = anchors[ev.anchor]
            if cur_type == 1:
                keys.append(val)
                cur_type = 2
            elif cur_type == 2:
                cur[keys.pop()] = val
                cur_type = 1
            else:
                cur.append(val)

        else:
            raise ValueError(f"Unexpected YAML event: {ev!r}")


def _open_stream(source):
    if isinstance(source, (str, os.PathLike)):
        return open(source, "rb")
    if isinstance(source, (bytes, bytearray)):
        return nullcontext(io.BytesIO(source))
    return nullcontext(source)


def iter_yaml_list(source, tag_handlers=None, progress_callback=None, progress_interval=256):
    """Stream items of a top-level YAML sequence using libyaml's CParser.

    Args:
        source: Path to a YAML file, bytes, or an open binary/text file-like object.
        tag_handlers: Optional mapping of ``"!tag" -> callable(value, node_kind)``
            where ``node_kind`` is ``"mapping"``, ``"sequence"``, or ``"scalar"``.
        progress_callback: Optional callable receiving the current stream byte offset.
        progress_interval: Number of yielded items between progress_callback calls.
    """
    with _open_stream(source) as stream:
        parser = CParser(stream)
        get_ev = parser.get_event

        ev = get_ev()
        if type(ev) is not StreamStartEvent:
            raise ValueError(f"Expected StreamStartEvent, got {ev!r}")

        ev = get_ev()
        if type(ev) is StreamEndEvent:
            raise ValueError("Top-level YAML object must be a sequence")
        if type(ev) is not DocumentStartEvent:
            raise ValueError(f"Expected DocumentStartEvent, got {ev!r}")

        root_ev = get_ev()
        if type(root_ev) is not SequenceStartEvent:
            raise ValueError("Top-level YAML object must be a sequence")

        anchors = {}
        can_tell = progress_callback is not None and callable(getattr(stream, "tell", None))
        count = 0

        try:
            while True:
                ev = get_ev()
                if type(ev) is SequenceEndEvent:
                    break
                yield _read_node(get_ev, ev, tag_handlers, anchors)
                count += 1
                if can_tell and (count % progress_interval == 0):
                    progress_callback(stream.tell())
        finally:
            if can_tell:
                try:
                    progress_callback(stream.tell())
                except ValueError:
                    pass

        # Drain trailing DocumentEndEvent / StreamEndEvent if present.
        while parser.check_event():
            ev = get_ev()
            if type(ev) is DocumentEndEvent or type(ev) is StreamEndEvent:
                continue
            break


def load_yaml(source, tag_handlers=None):
    """Parse a single YAML document into Python objects using libyaml's CParser."""
    with _open_stream(source) as stream:
        parser = CParser(stream)
        get_ev = parser.get_event

        ev = get_ev()
        if type(ev) is not StreamStartEvent:
            raise ValueError(f"Expected StreamStartEvent, got {ev!r}")

        ev = get_ev()
        if type(ev) is StreamEndEvent:
            return None
        if type(ev) is not DocumentStartEvent:
            raise ValueError(f"Expected DocumentStartEvent, got {ev!r}")

        root_ev = get_ev()
        anchors = {}
        return _read_node(get_ev, root_ev, tag_handlers, anchors)


_WORKER_TAG_HANDLERS = None


def _worker_init(tag_handlers):
    global _WORKER_TAG_HANDLERS
    _WORKER_TAG_HANDLERS = tag_handlers


def _parse_chunk_worker(args):
    yaml_path, start, end = args
    with open(yaml_path, "rb") as f:
        f.seek(start)
        data = f.read(end - start)
    items = list(iter_yaml_list(data, tag_handlers=_WORKER_TAG_HANDLERS))
    return end - start, items


def _compute_byte_ranges(yaml_path, total_bytes, num_chunks):
    if num_chunks <= 1 or total_bytes == 0:
        return [(0, total_bytes)]
    boundaries = [0]
    with open(yaml_path, "rb") as f:
        for i in range(1, num_chunks):
            target = (total_bytes * i) // num_chunks
            if target <= boundaries[-1]:
                continue
            f.seek(target)
            f.readline()  # finish partial line at seek target
            while True:
                pos = f.tell()
                line = f.readline()
                if not line:
                    break
                if line.startswith(b"- "):
                    if pos > boundaries[-1]:
                        boundaries.append(pos)
                    break
    if boundaries[-1] < total_bytes:
        boundaries.append(total_bytes)
    return list(zip(boundaries[:-1], boundaries[1:]))


def iter_yaml_list_parallel(
    yaml_path,
    tag_handlers=None,
    progress_callback=None,
    num_workers=None,
    min_parallel_bytes=4 * 1024 * 1024,
    chunks_per_worker=4,
):
    """Stream items of a top-level YAML sequence using parallel byte-range workers.

    Splits on top-level ``b"- "`` lines (assuming a block-style top-level sequence
    and no cross-item YAML ``&anchor``/``*alias`` references). Falls back to
    single-threaded ``iter_yaml_list`` for small files, non-``b"- "`` headers,
    ``num_workers=1``, or daemonic processes.

    Args:
        yaml_path: Path to a YAML file.
        tag_handlers: Optional picklable mapping of ``"!tag" -> callable(value, node_kind)``.
        progress_callback: Optional callable receiving cumulative bytes completed.
        num_workers: Worker process count (defaults to ``min(os.cpu_count() or 1, 12)``).
        min_parallel_bytes: Minimum file size in bytes to enable multiprocessing.
        chunks_per_worker: Target chunk count per worker for load balancing.
    """
    total_bytes = os.path.getsize(yaml_path)
    if num_workers is None:
        num_workers = min(os.cpu_count() or 1, 12)
    effective_workers = min(num_workers, max(1, total_bytes // (2 * 1024 * 1024)))

    if (
        effective_workers <= 1
        or total_bytes < min_parallel_bytes
        or multiprocessing.current_process().daemon
    ):
        yield from iter_yaml_list(
            yaml_path,
            tag_handlers=tag_handlers,
            progress_callback=progress_callback,
        )
        return

    with open(yaml_path, "rb") as f:
        prefix = f.read(2)
    if prefix != b"- ":
        yield from iter_yaml_list(
            yaml_path,
            tag_handlers=tag_handlers,
            progress_callback=progress_callback,
        )
        return

    ranges = _compute_byte_ranges(yaml_path, total_bytes, effective_workers * chunks_per_worker)
    if len(ranges) <= 1:
        yield from iter_yaml_list(
            yaml_path,
            tag_handlers=tag_handlers,
            progress_callback=progress_callback,
        )
        return

    actual_workers = min(effective_workers, len(ranges))
    path_str = os.fspath(yaml_path)
    tasks = [(path_str, s, e) for s, e in ranges]
    bytes_done = 0

    with multiprocessing.Pool(
        processes=actual_workers,
        initializer=_worker_init,
        initargs=(tag_handlers,),
    ) as pool:
        for chunk_bytes, items in pool.imap(_parse_chunk_worker, tasks):
            bytes_done += chunk_bytes
            if progress_callback is not None:
                progress_callback(bytes_done)
            yield from items
