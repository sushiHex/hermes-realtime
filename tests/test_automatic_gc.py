"""The guard around tight timed windows runs no collection of its own."""

import gc
from collections.abc import Iterator

import pytest

from tests.support.automatic_gc import no_automatic_gc


@pytest.fixture
def collections() -> Iterator[list[int]]:
    """The generation of every collection that starts while the test runs."""
    started: list[int] = []

    def note(phase: str, info: dict[str, int]) -> None:
        if phase == "start":
            started.append(info["generation"])

    was_enabled, threshold = gc.isenabled(), gc.get_threshold()
    gc.callbacks.append(note)
    try:
        yield started
    finally:
        gc.callbacks.remove(note)
        gc.set_threshold(*threshold)
        (gc.enable if was_enabled else gc.disable)()


def allocate() -> None:
    for _ in range(1_000):
        cycle: list[object] = []
        cycle.append(cycle)


def test_nothing_is_collected_from_entry_to_exit(collections: list[int]) -> None:
    gc.disable()
    gc.set_threshold(1, 1, 1)
    gc.enable()
    allocate()
    assert collections, "the control: without the guard, these allocations collect"

    gc.disable()
    collections.clear()
    with no_automatic_gc():
        allocate()
        inside = list(collections)
    assert inside == []


@pytest.mark.parametrize("enabled", [True, False])
def test_the_earlier_setting_comes_back_after_an_error(
    collections: list[int], enabled: bool
) -> None:
    (gc.enable if enabled else gc.disable)()
    with pytest.raises(RuntimeError, match="synthetic"), no_automatic_gc():
        assert not gc.isenabled()
        raise RuntimeError("synthetic")
    assert gc.isenabled() is enabled
