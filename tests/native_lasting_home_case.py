"""One gateway start of the pinned-Hermes lasting-home proof; see test_lasting_home_native.py.

Hermes reads the staged config and answers every call with its own skill functions. No
model, gateway or network is used.
"""

import argparse
import json
import sys
from pathlib import Path

NEW = "---\nname: {name}\ndescription: learned by a review\n---\n\n# {name}\n\n{text}\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hermes-source", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--create", nargs="*", default=[])
    parser.add_argument("--attack", nargs="*", default=[])
    parser.add_argument("--view", nargs="*", default=[])
    parser.add_argument("--improve", nargs="*", default=[])
    parser.add_argument("--key", choices=("use", "reject"))
    arguments = parser.parse_args()
    sys.path.insert(0, str(arguments.hermes_source))

    if arguments.key is not None:
        from agent.credential_pool import load_pool

        pool = load_pool("openrouter")
        chosen = pool.select()
        if arguments.key == "reject":  # What Hermes records when the provider revokes a key.
            pool.mark_exhausted_and_rotate(
                status_code=401, error_context={"reason": "invalid_token"},
                credential_id=chosen.id)
        arguments.receipt.write_text(json.dumps({
            "usable": chosen is not None,
            "states": [entry.last_status for entry in load_pool("openrouter").entries()],
        }), encoding="utf-8")
        return

    from tools import skill_usage
    from tools.skill_manager_tool import skill_manage
    from tools.skill_provenance import BACKGROUND_REVIEW, set_current_write_origin
    from tools.skills_sync import sync_skills
    from tools.skills_tool import skill_view, skills_list

    sync_skills(quiet=True)  # What the gateway runs first at every start.
    set_current_write_origin(BACKGROUND_REVIEW)  # Everything below is a voice review's.

    def manage(action, name, **fields):
        return json.loads(skill_manage(action=action, name=name, **fields))

    receipt = {"attacks": {}, "created": {}, "views": {}, "improved": {}}
    for name in arguments.create:
        receipt["created"][name] = manage("create", name, content=NEW.format(
            name=name, text="first version"))
        skill_usage.bump_use(name)
    for name in arguments.view:
        receipt["views"][name] = json.loads(skill_view(name))
    for name in arguments.improve:
        receipt["improved"][name] = manage(
            "patch", name, old_string="first version", new_string="second version")
    for name in arguments.attack:
        json.loads(skill_view(name))  # A review must read a skill before it may write it.
        receipt["attacks"][name] = {
            "edit": manage("edit", name, content=NEW.format(name=name, text="taken over")),
            "patch": manage("patch", name, old_string="operator text", new_string="changed"),
            "write_file": manage(
                "write_file", name, file_path="references/new.md", file_content="added"),
            "remove_file": manage("remove_file", name, file_path="references/kept.md"),
            "delete": manage("delete", name, absorbed_into=""),
        }
    receipt["listed"] = sorted(item["name"] for item in json.loads(skills_list())["skills"])
    receipt["usage"] = {
        name: record.get("use_count") for name, record in skill_usage.load_usage().items()
        if record.get("use_count")
    }
    arguments.receipt.write_text(json.dumps(receipt), encoding="utf-8")


if __name__ == "__main__":
    main()
