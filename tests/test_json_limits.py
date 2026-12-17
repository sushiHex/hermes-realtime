"""JSON nesting has one stated bound, checked by code and not by the recursion limit (#543).

``json.loads`` refuses deep nesting only by raising ``RecursionError`` near the interpreter's
recursion limit, which any imported library may raise. ``hermes_realtime.limits.loads``
checks ``MAX_JSON_DEPTH`` before decoding. Every decoder in ``src/hermes_realtime`` goes through
it; the scan below refuses any other spelling of the standard decoder.
"""

from __future__ import annotations

import ast
import json
import time
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path

import pytest

from hermes_realtime import json_limits as limits

# Every decode runs under a raised recursion limit, where the standard decoder would accept
# the deep documents, so only the stated bound can refuse them.
pytestmark = pytest.mark.usefixtures("raised_recursion_limit")

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src/hermes_realtime"
OWNER = SOURCE / "json_limits.py"

# Standalone commands that run without hermes_realtime importable, each named so it stays a
# decision. The scan fails when a row's file stops decoding JSON or starts importing the package.
_STANDALONE = {
    "integration/codex_access_credentials.py": (
        "an isolated stdlib-only command run as python -I -B -S <file>"
    ),
    "providers/kokoro_worker.py": "the Kokoro CUDA worker run as python -I <file> in its own venv",
}

_JSON_MODULES = frozenset({"json", "json.decoder"})
_MODULE_DECODERS = frozenset({"load", "loads", "JSONDecoder"})
_ANY_RECEIVER_DECODERS = frozenset({"JSONDecoder", "raw_decode"})


def _decoder_uses(text: str, name: str) -> list[str]:
    tree = ast.parse(text, filename=name)
    module_names = {"json"}
    for node in ast.walk(tree):
        if type(node) is ast.Import:
            for alias in node.names:
                if alias.name in _JSON_MODULES:
                    module_names.add(alias.asname or alias.name.split(".")[0])
    uses: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if type(node) is ast.ImportFrom and node.module in _JSON_MODULES:
            uses.extend(
                (node.lineno, f"from {node.module} import {alias.name}")
                for alias in node.names
                if alias.name in _MODULE_DECODERS | _ANY_RECEIVER_DECODERS
            )
        elif type(node) is ast.Attribute and (
            node.attr in _ANY_RECEIVER_DECODERS
            or (
                node.attr in _MODULE_DECODERS
                and type(node.value) is ast.Name
                and node.value.id in module_names
            )
        ):
            uses.append((node.lineno, f".{node.attr}"))
    return [f"{name}:{line} {use}" for line, use in sorted(uses)]


def _library_decoder_uses(text: str, name: str) -> list[str]:
    """aiohttp-style ``.json()`` calls that leave ``loads`` at the library's standard decoder."""
    return [
        f"{name}:{node.lineno} .json() without loads="
        for node in ast.walk(ast.parse(text, filename=name))
        if type(node) is ast.Call
        and type(node.func) is ast.Attribute
        and node.func.attr == "json"
        and not any(keyword.arg == "loads" for keyword in node.keywords)
    ]


def _imports_package(text: str) -> bool:
    for node in ast.walk(ast.parse(text)):
        if type(node) is ast.Import and any(
            alias.name.split(".")[0] == "hermes_realtime" for alias in node.names
        ):
            return True
        if type(node) is ast.ImportFrom and (
            node.level > 0 or (node.module or "").split(".")[0] == "hermes_realtime"
        ):
            return True
    return False


def test_every_package_decoder_uses_the_depth_bounded_loads() -> None:
    """Mutation: restore one ``json.loads`` call site; it is listed here."""
    offending: list[str] = []
    for path in sorted(SOURCE.rglob("*.py")):
        relative = path.relative_to(SOURCE).as_posix()
        if path == OWNER or relative in _STANDALONE:
            continue
        offending.extend(_decoder_uses(path.read_text(encoding="utf-8"), relative))
    assert offending == []


def test_every_library_json_call_passes_the_depth_bounded_loads() -> None:
    """Mutation: drop ``loads=`` from an aiohttp ``.json()`` call; it is listed here (#669)."""
    offending: list[str] = []
    for path in sorted(SOURCE.rglob("*.py")):
        relative = path.relative_to(SOURCE).as_posix()
        if path == OWNER or relative in _STANDALONE:
            continue
        offending.extend(_library_decoder_uses(path.read_text(encoding="utf-8"), relative))
    assert offending == []


def test_the_library_scan_flags_only_json_calls_without_loads() -> None:
    text = "\n".join([
        "await response.json()",
        "await request.json(content_type=None)",
        "await response.json(loads=json_limits.loads)",
        "web.json_response({})",
        "json_limits.loads('1')",
    ])
    assert _library_decoder_uses(text, "probe.py") == [
        "probe.py:1 .json() without loads=",
        "probe.py:2 .json() without loads=",
    ]


@pytest.mark.parametrize("relative", sorted(_STANDALONE))
def test_each_standalone_exemption_is_still_needed_and_still_true(relative: str) -> None:
    text = (SOURCE / relative).read_text(encoding="utf-8")
    assert _decoder_uses(text, relative), f"{relative} no longer decodes JSON; drop its row"
    assert not _imports_package(text), f"{relative} imports the package; use json_limits"


def test_the_scan_sees_every_spelling_of_the_standard_decoder() -> None:
    text = "\n".join([
        "import json",
        "import json as codec",
        "import json.decoder",
        "from json import loads",
        "from json.decoder import JSONDecoder",
        "json.loads('1')",
        "codec.load(None)",
        "json.decoder.JSONDecoder().raw_decode('1')",
        "parse = json.loads",
        "json.dumps(1)",
        "json.JSONDecodeError",
        "json_limits.loads('1')",
    ])
    assert _decoder_uses(text, "probe.py") == [
        "probe.py:4 from json import loads",
        "probe.py:5 from json.decoder import JSONDecoder",
        "probe.py:6 .loads",
        "probe.py:7 .load",
        "probe.py:8 .JSONDecoder",
        "probe.py:8 .raw_decode",
        "probe.py:9 .loads",
    ]
    assert _imports_package("from hermes_realtime import json_limits")
    assert _imports_package("from . import json_limits")
    assert not _imports_package("import json")


def _arrays(depth: int) -> str:
    return "[" * depth + "0" + "]" * depth


def _objects(depth: int) -> str:
    return '{"k":' * depth + "0" + "}" * depth


_SHAPES = pytest.mark.parametrize(
    "build,opener_width", [(_arrays, 1), (_objects, len('{"k":'))], ids=["array", "object"],
)


def _depth(value: object) -> int:
    depth = 0
    while True:
        if type(value) is list:
            value = value[0]
        elif type(value) is dict:
            value = value["k"]
        else:
            return depth
        depth += 1


@_SHAPES
def test_depth_exactly_at_the_bound_is_accepted(
    build: Callable[[int], str], opener_width: int,
) -> None:
    assert _depth(limits.loads(build(limits.MAX_JSON_DEPTH))) == limits.MAX_JSON_DEPTH


@_SHAPES
@pytest.mark.parametrize("excess", [1, 2000])
def test_depth_past_the_bound_is_refused_as_malformed_json_at_any_recursion_limit(
    build: Callable[[int], str], opener_width: int, excess: int,
) -> None:
    """Mutation: skip the depth scan; under the raised limit the standard decoder accepts these.

    The value 128 is pinned by the deep cases in the Ollama, cleanup and browser tests.
    """
    document = build(limits.MAX_JSON_DEPTH + excess)
    refusal = "^JSON nesting exceeds the depth bound"
    with pytest.raises(json.JSONDecodeError, match=refusal) as caught:
        limits.loads(document)
    # The position names the first opener past the bound.
    assert caught.value.pos == limits.MAX_JSON_DEPTH * opener_width


def test_mixed_arrays_and_objects_share_one_depth() -> None:
    half = limits.MAX_JSON_DEPTH // 2
    at_bound = '[{"k":' * half + "0" + "}]" * half
    assert limits.loads(at_bound)
    with pytest.raises(json.JSONDecodeError, match="depth bound"):
        limits.loads("[" + at_bound + "]")


def test_closed_siblings_do_not_accumulate_depth() -> None:
    sibling = _arrays(limits.MAX_JSON_DEPTH - 1)
    assert len(limits.loads("[" + ",".join([sibling] * 100) + "]")) == 100


def test_brackets_inside_strings_do_not_count() -> None:
    deep = limits.MAX_JSON_DEPTH * 10
    assert limits.loads('["' + "[{" * deep + '"]') == ["[{" * deep]
    # Escaped quotes do not end a string.
    assert limits.loads('["\\"' + "[" * deep + '\\""]') == ['"' + "[" * deep + '"']
    # An escaped backslash does end one: the brackets after it are real and they count.
    with pytest.raises(json.JSONDecodeError, match="depth bound"):
        limits.loads('["\\\\",' + _arrays(limits.MAX_JSON_DEPTH) + "]")
    assert limits.loads('["\\\\",' + _arrays(limits.MAX_JSON_DEPTH - 1) + "]")[0] == "\\"
    key = "]" * 100 + "[" * 100
    assert limits.loads(json.dumps({key: [[1]]})) == {key: [[1]]}


@pytest.mark.parametrize("kind", [bytes, bytearray])
def test_bytes_are_decoded_as_json_loads_decodes_them_and_bounded(
    kind: Callable[[bytes], bytes | bytearray],
) -> None:
    assert limits.loads(kind('{"text":"café"}'.encode())) == {"text": "café"}
    assert limits.loads(kind('["é"]'.encode("utf-16"))) == ["é"]
    assert limits.loads(kind("﻿[1]".encode())) == json.loads("﻿[1]".encode()) == [1]
    with pytest.raises(json.JSONDecodeError, match="depth bound"):
        limits.loads(kind(_arrays(limits.MAX_JSON_DEPTH + 1).encode()))
    with pytest.raises(UnicodeDecodeError):
        limits.loads(kind(b'["\xff"]'))


def test_str_handling_matches_the_standard_decoder() -> None:
    with pytest.raises(json.JSONDecodeError, match="BOM"):
        limits.loads("﻿[1]")
    with pytest.raises(json.JSONDecodeError):
        limits.loads('["unterminated')
    with pytest.raises(json.JSONDecodeError):
        limits.loads("")


@pytest.mark.parametrize("value", [None, 1, memoryview(b"[]"), ["[]"]])
def test_non_document_types_are_refused_like_the_standard_decoder(
    value: object,
) -> None:
    with pytest.raises(TypeError, match="must be str, bytes or bytearray"):
        limits.loads(value)


def test_decoder_options_pass_through() -> None:
    assert limits.loads('{"a":1,"a":2}', object_pairs_hook=list) == [("a", 1), ("a", 2)]
    assert limits.loads("[1.5]", parse_float=Decimal) == [Decimal("1.5")]
    assert limits.loads('{"k":"v"}', object_hook=sorted) == ["k"]

    def refuse(name: str) -> object:
        raise ValueError(f"constant {name}")

    with pytest.raises(ValueError, match="constant NaN"):
        limits.loads("[NaN]", parse_constant=refuse)


def test_megabyte_flat_documents_decode() -> None:
    numbers = json.dumps(list(range(150_000)))
    strings = json.dumps(["[{\\\"}]" + str(index) for index in range(70_000)])
    assert min(len(numbers), len(strings)) > 1_000_000
    started = time.perf_counter()
    assert limits.loads(numbers) == list(range(150_000))
    assert len(limits.loads(strings)) == 70_000
    # Both decode in well under a second; the bound only catches a pathological scan.
    assert time.perf_counter() - started < 10


def test_an_unterminated_string_is_scanned_once() -> None:
    """Mutation: make the closing quote required; every later quote then rescans to the end.

    The document stays small on purpose: the quadratic scan runs inside one regex call that
    holds the GIL, so pytest-timeout cannot stop it. Measured on Windows: 60 KB scans in about
    2 ms with the optional quote and about 12 s without it.
    """
    unterminated = '["' + '\\"x' * 20_000 + "[" * 100
    started = time.perf_counter()
    with pytest.raises(json.JSONDecodeError, match="Unterminated string"):
        limits.loads(unterminated)
    assert time.perf_counter() - started < 1
