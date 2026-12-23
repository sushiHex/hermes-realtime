"""A copy's skills and the skills Hermes learned, in one home that lasts, by pinned Hermes.

Opt-in: set HERMES_PROOF_SOURCE to a checkout of the pinned Hermes, and HERMES_PROOF_PYTHON
to an interpreter holding its locked packages. Each start is a fresh process over the home
``preview_cutover`` installed, with the config it staged.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

from scripts import preview_cutover
from scripts.real_gate_support import HERMES_BASELINE

PROJECT = Path(__file__).resolve().parents[1]
SOURCE = os.environ.get("HERMES_PROOF_SOURCE")
PYTHON = os.environ.get("HERMES_PROOF_PYTHON")

pytestmark = pytest.mark.skipif(
    not (SOURCE and PYTHON), reason="HERMES_PROOF_SOURCE and HERMES_PROOF_PYTHON are not set"
)


def _copy(root: Path, name: str, *skills: str) -> Path:
    """A finished copy whose operator supplied ``skills``."""
    profile = root / name / "input" / "home"
    profile.mkdir(parents=True)
    for skill in skills:
        folder = profile / "skills" / skill
        (folder / "references").mkdir(parents=True)
        (folder / "references" / "kept.md").write_text("kept", encoding="utf-8")
        (folder / "SKILL.md").write_text(
            f"---\nname: {skill}\ndescription: supplied\n---\n\noperator text of {name}\n",
            encoding="utf-8",
        )
    (profile / "config.yaml").write_text(
        preview_cutover._staged_config({}, profile / "skills"), encoding="utf-8")
    return profile


def _start(
    root: Path, profile: Path, *, install: bool = True, **calls: list[str]
) -> dict[str, Any]:
    assert SOURCE and PYTHON
    head = subprocess.run(
        ["git", "--no-optional-locks", "rev-parse", "HEAD"], cwd=SOURCE, capture_output=True,
        text=True, check=True, timeout=30,
    ).stdout.strip()
    assert head == HERMES_BASELINE["commit"]
    home = root / "state" / "hermes-home"
    home.parent.mkdir(exist_ok=True)
    if install:
        preview_cutover._install_profile_inputs(
            profile, home, hashlib.sha256((profile / "config.yaml").read_bytes()).hexdigest())
    receipt, log = root / "receipt.json", root / "case.log"
    receipt.unlink(missing_ok=True)
    command = [
        PYTHON, "-B", str(PROJECT / "tests" / "native_lasting_home_case.py"),
        "--hermes-source", SOURCE, "--receipt", str(receipt),
    ]
    for option, names in calls.items():
        command += ["--" + option, *names]
    with log.open("wb") as output:
        completed = subprocess.run(
            command, env=preview_cutover._gateway_environment(home, 49001), cwd=root,
            stdin=subprocess.DEVNULL, stdout=output, stderr=output, timeout=600,
        )
    assert completed.returncode == 0, log.read_text(encoding="utf-8", errors="replace")[-4000:]
    value = json.loads(receipt.read_bytes())
    assert type(value) is dict
    return value


def _files(folder: Path) -> dict[str, bytes]:
    return {
        path.relative_to(folder).as_posix(): path.read_bytes()
        for path in folder.rglob("*") if path.is_file()
    }


def test_learned_skills_last_and_a_review_only_reads_the_copys(tmp_path: Path) -> None:
    learned = tmp_path / "state" / "hermes-home" / "skills" / "learned-skill" / "SKILL.md"
    first = _copy(tmp_path, "one", "operator-skill", "dropped-skill")
    supplied = _files(first)

    value = _start(
        tmp_path, first, create=["learned-skill", "operator-skill"], view=["operator-skill"],
        attack=["operator-skill"],
    )
    # The review reads what the operator supplied, and every way to change it is refused.
    assert value["views"]["operator-skill"]["success"] is True
    assert "operator text of one" in value["views"]["operator-skill"]["content"]
    for action, answer in value["attacks"]["operator-skill"].items():
        assert answer["success"] is False, action
        assert "external_dirs" in answer["error"], action
    assert _files(first) == supplied
    # It learns its own, but not under a name the operator already uses.
    assert value["created"]["learned-skill"]["success"] is True
    assert value["created"]["operator-skill"]["success"] is False
    assert "already exists" in value["created"]["operator-skill"]["error"]
    assert {"learned-skill", "operator-skill", "dropped-skill"} <= set(value["listed"])
    assert "first version" in learned.read_text(encoding="utf-8")

    # The next copy drops one skill. What was learned stays, with its usage record, and a
    # review can still improve it.
    second = _copy(tmp_path, "two", "operator-skill")
    value = _start(
        tmp_path, second, view=["learned-skill", "operator-skill"], improve=["learned-skill"])
    assert value["views"]["learned-skill"]["success"] is True
    assert "operator text of two" in value["views"]["operator-skill"]["content"]
    assert value["improved"]["learned-skill"]["success"] is True
    assert "learned-skill" in value["listed"]
    assert "dropped-skill" not in value["listed"]
    assert value["usage"]["learned-skill"] == 1
    assert "second version" in learned.read_text(encoding="utf-8")


def test_a_copy_that_supplies_a_learned_name_changes_neither(tmp_path: Path) -> None:
    learned = tmp_path / "state" / "hermes-home" / "skills" / "shared-name" / "SKILL.md"
    _start(tmp_path, _copy(tmp_path, "one"), create=["shared-name"])
    before = learned.read_bytes()
    second = _copy(tmp_path, "two", "shared-name")
    supplied = _files(second)
    value = _start(tmp_path, second, view=["shared-name"])
    # Hermes will not guess between them; both stay as they were.
    assert value["views"]["shared-name"]["success"] is False
    assert "Ambiguous skill name" in value["views"]["shared-name"]["error"]
    assert learned.read_bytes() == before
    assert _files(second) == supplied
    # Once the operator renames theirs, the learned one answers again.
    value = _start(tmp_path, _copy(tmp_path, "three", "renamed"), view=["shared-name"])
    assert value["views"]["shared-name"]["success"] is True


def test_a_key_hermes_gave_up_on_is_tried_again_after_the_next_install(tmp_path: Path) -> None:
    profile = _copy(tmp_path, "one")
    (profile / ".env").write_text("OPENROUTER_API_KEY=synthetic-key\n", encoding="utf-8")
    assert _start(tmp_path, profile, key=["reject"]) == {"usable": True, "states": ["dead"]}
    # Hermes remembers it for good: a gateway started on the home as it is has no key.
    assert _start(tmp_path, profile, install=False, key=["use"]) == {
        "usable": False, "states": ["dead"]}
    value = _start(tmp_path, profile, key=["use"])
    assert value["usable"] is True and value["states"] != ["dead"]
