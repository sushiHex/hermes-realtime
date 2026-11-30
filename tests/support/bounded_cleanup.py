"""Check a finite cleanup bound against a fake that never returns, without timing races.

Used where a test holds a provider or policy fake that ignores cancellation, so only the
code's own cleanup bound can settle the task under test (#597).
"""

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

# Far above the tests' 5-20 ms cleanup bounds, so a scheduling stall cannot fail the check,
# and below the 1 s defaults of StreamingSpeechLoop and ConversationUpdateDirector, so an
# ignored or missing bound still does.
OUTER_BOUND_SECONDS = 0.5


@contextmanager
def released_on_exit(release: asyncio.Event) -> Iterator[None]:
    """Release a never-returning fake even when the test body fails.

    A failed assertion would otherwise leave the fake's task pending forever, and asyncio
    teardown would hang until pytest-timeout, hiding the failure.
    """
    try:
        yield
    finally:
        release.set()


async def assert_settles_within_outer_bound(task: asyncio.Future[Any]) -> None:
    """Assert a task held by a never-returning fake settles through its cleanup bound.

    It waits without cancelling, so a missing bound fails here instead of hanging. A fixed
    sleep-then-done() check failed on any ~80 ms event-loop stall landing in the window,
    although the task settled just after the stall.
    """
    done, _ = await asyncio.wait({task}, timeout=OUTER_BOUND_SECONDS)
    assert task in done, "task did not settle within the outer bound"
