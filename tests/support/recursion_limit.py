"""Run a test under a stated interpreter recursion limit and always restore the previous one.

Any imported library may raise the process-wide recursion limit (mypy's entry point raises it to
16384), so a refusal that holds only at the default limit is not a stated bound (#543). Tests that
pin a refusal on deeply nested input request ``raised_recursion_limit``, or ``recursion_limit`` to
run once at the default and once raised.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator

import pytest

DEFAULT_RECURSION_LIMIT = 1000
RAISED_RECURSION_LIMIT = 16384


def _limited(limit: int) -> Iterator[int]:
    previous = sys.getrecursionlimit()
    sys.setrecursionlimit(limit)
    try:
        yield limit
    finally:
        sys.setrecursionlimit(previous)


@pytest.fixture
def raised_recursion_limit() -> Iterator[int]:
    yield from _limited(RAISED_RECURSION_LIMIT)


@pytest.fixture(
    params=[DEFAULT_RECURSION_LIMIT, RAISED_RECURSION_LIMIT],
    ids=["default_recursion_limit", "raised_recursion_limit"],
)
def recursion_limit(request: pytest.FixtureRequest) -> Iterator[int]:
    yield from _limited(request.param)
