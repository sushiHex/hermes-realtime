"""Retained file authority must reject aliasing and expire with its owner."""

import os
import stat
from hashlib import sha256

import pytest


@pytest.mark.parametrize("unsupported", ["remote", "unknown_filesystem"])
def test_file_seals_refuse_unsupported_volume_authority(tmp_path, monkeypatch, unsupported):
    from scripts import qualification_file_seals as owner

    (tmp_path / "artifact.bin").write_bytes(b"synthetic artifact\n")
    kernel, _ = owner._api()
    if unsupported == "remote":
        monkeypatch.setattr(kernel, "GetDriveTypeW", lambda *_: 4)
    else:
        monkeypatch.setattr(kernel, "GetVolumeInformationByHandleW", lambda *_: 0)
    with (
        pytest.raises(ValueError, match="fixed|NTFS"),
        owner.retain_file_seals(tmp_path, ("artifact.bin",)),
    ):
        pytest.fail("unsupported volume was admitted")

pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows retained file sharing semantics")


def test_seals_deny_transient_write_replace_delete_and_ancestor_rename(tmp_path):
    from scripts.qualification_file_seals import retain_file_seals, sealed_file_bytes

    root = tmp_path / "inputs"
    (root / "artifacts").mkdir(parents=True)
    artifact = root / "artifacts/tool.bin"
    artifact.write_bytes(b"synthetic immutable input")
    with retain_file_seals(root, ("artifacts/tool.bin",)) as seal:
        assert sealed_file_bytes(seal, "artifacts/tool.bin", 1024) == b"synthetic immutable input"
        with pytest.raises(OSError):
            artifact.write_bytes(b"changed")
        with pytest.raises(OSError):
            artifact.unlink()
        with pytest.raises(OSError):
            artifact.rename(root / "artifacts/changed.bin")
        with pytest.raises(OSError):
            (root / "artifacts").rename(root / "changed")
        with pytest.raises(OSError):
            root.rename(tmp_path / "moved")
    with pytest.raises(ValueError, match="closed"):
        sealed_file_bytes(seal, "artifacts/tool.bin", 1024)
    artifact.write_bytes(b"released")


def test_hard_link_input_is_rejected_and_failed_seals_release_handles(tmp_path):
    from scripts.qualification_file_seals import retain_file_seals

    root = tmp_path / "inputs"
    root.mkdir()
    original, alias = root / "first.bin", root / "second.bin"
    original.write_bytes(b"synthetic")
    os.link(original, alias)
    with (
        pytest.raises(ValueError, match="hard link"),
        retain_file_seals(root, ("first.bin", "second.bin")),
    ):
        pytest.fail("aliased input accepted")
    original.unlink()
    alias.unlink()


def test_read_and_metadata_require_the_original_live_capability(tmp_path):
    from scripts.qualification_file_seals import (
        RetainedFileSealsV1,
        retain_file_seals,
        sealed_file_bytes,
        sealed_file_metadata,
    )

    (tmp_path / "input.bin").write_bytes(b"synthetic")
    with pytest.raises(TypeError):
        RetainedFileSealsV1()
    with pytest.raises(ValueError, match="closed"):
        sealed_file_metadata(object.__new__(RetainedFileSealsV1))
    with retain_file_seals(tmp_path, ("input.bin",)) as seal:
        assert sealed_file_metadata(seal) == (("input.bin", sha256(b"synthetic").hexdigest(), 9),)
        with pytest.raises(ValueError, match="member"):
            sealed_file_bytes(seal, "unknown.bin", 1024)
        with pytest.raises(ValueError, match="bound"):
            sealed_file_bytes(seal, "input.bin", 2)


@pytest.mark.parametrize(
    "relative", ["../escape", "C:/outside", "input.bin:stream", "a//b", "a/../b"]
)
def test_indirect_or_noncanonical_member_paths_are_rejected(tmp_path, relative):
    from scripts.qualification_file_seals import retain_file_seals

    with pytest.raises(ValueError), retain_file_seals(tmp_path, (relative,)):
        pytest.fail("noncanonical member accepted")


@pytest.mark.parametrize("member", ["launcher manifest.xml", "GMT+0", "script (dev).tmpl"])
def test_file_seals_preserve_ordinary_windows_resource_names(tmp_path, member):
    from scripts.qualification_file_seals import retain_file_seals, sealed_file_bytes

    (tmp_path / member).write_bytes(b"synthetic resource")
    with retain_file_seals(tmp_path, (member,)) as receipt:
        assert sealed_file_bytes(receipt, member, 1024) == b"synthetic resource"
        with pytest.raises(OSError):
            (tmp_path / member).write_bytes(b"changed")


def _grow(folder):
    """Add files until Windows reports a new size for the folder itself."""
    before = os.stat(folder).st_size
    for index in range(2000):
        (folder / f"neighbour-{index:04d}-{'x' * 40}").write_bytes(b"")
        if os.stat(folder).st_size != before:
            return
    pytest.fail("folder size never changed")


def _nested_root(tmp_path):
    root = tmp_path / "outer" / "shared" / "inputs"
    (root / "sub").mkdir(parents=True)
    (root / "sub/member.bin").write_bytes(b"synthetic")
    return root


@pytest.mark.parametrize("levels_up", [1, 2])
def test_growth_of_a_folder_above_the_root_does_not_break_the_seal(tmp_path, levels_up):
    from scripts.qualification_file_seals import retain_file_seals

    root = _nested_root(tmp_path)
    with retain_file_seals(root, ("sub/member.bin",)):
        _grow(root.parents[levels_up - 1])


@pytest.mark.parametrize("folder", ["", "sub"])
def test_growth_of_the_sealed_tree_is_refused_by_size(tmp_path, folder):
    from scripts.qualification_file_seals import retain_file_seals

    root = _nested_root(tmp_path)
    with (
        pytest.raises(ValueError) as refused,
        retain_file_seals(root, ("sub/member.bin",)),
    ):
        _grow(root / folder)
    # The whole message: a fixed word, never a path or a value.
    assert str(refused.value) == "retained file identity changed: size"


def test_attribute_change_above_the_root_is_still_refused(tmp_path):
    from scripts.qualification_file_seals import retain_file_seals

    root = _nested_root(tmp_path)
    try:
        with (
            pytest.raises(ValueError) as refused,
            retain_file_seals(root, ("sub/member.bin",)),
        ):
            os.chmod(root.parent, stat.S_IREAD)
    finally:
        os.chmod(root.parent, stat.S_IREAD | stat.S_IWRITE)
    assert str(refused.value) == "retained file identity changed: attributes"


def test_a_second_name_for_a_sealed_file_is_refused_by_links(tmp_path):
    from scripts.qualification_file_seals import retain_file_seals

    root = _nested_root(tmp_path)
    with (
        pytest.raises(ValueError) as refused,
        retain_file_seals(root, ("sub/member.bin",)),
    ):
        # Outside the root, so no sealed folder can change its size as well.
        os.link(root / "sub/member.bin", tmp_path / "alias.bin")
    assert str(refused.value) == "retained file identity changed: links"


def test_a_folder_above_a_sealed_root_cannot_be_renamed(tmp_path):
    from scripts.qualification_file_seals import retain_file_seals

    root = _nested_root(tmp_path)
    with retain_file_seals(root, ("sub/member.bin",)), pytest.raises(OSError):
        root.parent.rename(tmp_path / "moved")
