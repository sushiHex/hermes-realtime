"""The one stated bound on JSON nesting depth, checked before any document is decoded.

The standard decoder recurses once per nesting level and refuses deep documents only by raising
``RecursionError`` near ``sys.getrecursionlimit()``. That limit is process-wide state that any
imported library may raise, so it bounds nothing this package can state. ``loads`` counts depth
iteratively first and refuses a document nested past ``MAX_JSON_DEPTH`` as malformed JSON, the
same ``json.JSONDecodeError`` (a ``ValueError``) every caller already maps to its refusal.
"""

from __future__ import annotations

import json
import re
from typing import Any

# No document this package reads nests anywhere near this, and a peer's legitimate document past it
# would fail its whole transport, so the bound leaves headroom while staying far below the default
# recursion limit. Deep nesting is cheap in bytes, so a size bound alone cannot stand in for it.
MAX_JSON_DEPTH = 128

# A whole string, so brackets inside it never count, or one bracket. An unterminated string runs
# to the end, which keeps the scan linear; the decoder then refuses it.
_TOKENS = re.compile(r'"[^"\\]*(?:\\.[^"\\]*)*"?|(?P<open>[\[{])|(?P<close>[\]}])', re.DOTALL)


def loads(document: str | bytes | bytearray, **options: Any) -> Any:
    """Decode ``document`` as ``json.loads`` does, refusing nesting past ``MAX_JSON_DEPTH``."""
    if type(document) is str:
        text = document
    elif type(document) is bytes or type(document) is bytearray:
        text = document.decode(json.detect_encoding(document), "surrogatepass")
    else:
        raise TypeError(
            "the JSON object must be str, bytes or bytearray, "
            f"not {type(document).__name__}"
        )
    depth = 0
    for token in _TOKENS.finditer(text):
        kind = token.lastgroup
        if kind == "open":
            depth += 1
            if depth > MAX_JSON_DEPTH:
                raise json.JSONDecodeError(
                    "JSON nesting exceeds the depth bound", text, token.start(),
                )
        elif kind == "close" and depth:
            depth -= 1
    return json.loads(text, **options)
