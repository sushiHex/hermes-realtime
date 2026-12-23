"""A project copy holds one commit's plain text, runs nothing and never drops files to fit."""

import hashlib
import json
import os
import subprocess

import pytest

from hermes_realtime.integration import project_reading
from scripts import project_snapshot

_ENVIRONMENT = {
    name: value for name, value in os.environ.items() if not name.upper().startswith("GIT_")
} | {"GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull}


def git(repository, *arguments, given=b""):
    return subprocess.run(
        ["git", "-C", str(repository), "-c", "user.name=Synthetic",
         "-c", "user.email=fixture@example.invalid", *arguments],
        input=given, check=True, capture_output=True, timeout=60, env=_ENVIRONMENT,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ).stdout


def blob(repository, data):
    return git(repository, "hash-object", "-w", "--stdin", given=data).decode().strip()


def blob_id(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest().encode()


def commit_tree(repository, tree):
    return git(repository, "commit-tree", tree, "-m", "synthetic").decode().strip()


def commit(repository, entries):
    """Commit ``{path: bytes}`` or ``{path: (mode, bytes)}`` without any worktree filter."""
    stream = [
        b"commit refs/heads/synthetic\ncommitter Synthetic <fixture@example.invalid> 0 +0000\n"
        b"data 0\ndeleteall\n"
    ]
    for path, value in entries.items():
        mode, data = ("100644", value) if type(value) is bytes else value
        if mode == "160000":
            stream.append(f"M {mode} {data} {path}\n".encode())
        else:
            stream.append(f"M {mode} inline {path}\ndata {len(data)}\n".encode() + data + b"\n")
    git(repository, "fast-import", "--quiet", "--force", given=b"".join(stream))
    return git(repository, "rev-parse", "refs/heads/synthetic").decode().strip()


def raw_tree(repository, *entries):
    """Write a tree object git's porcelain would refuse to create."""
    body = b"".join(
        mode + b" " + name + b"\0" + bytes.fromhex(oid) for mode, name, oid in entries
    )
    return git(
        repository, "hash-object", "-t", "tree", "-w", "--stdin", "--literally", given=body,
    ).decode().strip()


@pytest.fixture
def repository(tmp_path):
    root = tmp_path / "repository"
    root.mkdir()
    git(root, "init", "-q")
    git(root, "config", "core.ignorecase", "false")  # Trees may differ only by case.
    return root


@pytest.fixture
def output(tmp_path):
    folder = tmp_path / "copies"
    folder.mkdir()
    return folder / "demo.json"


def build(repository, revision, output, name="demo"):
    return project_snapshot.main([
        "build", "--repository", str(repository), "--commit", revision,
        "--name", name, "--output", str(output),
    ])


def evidence(kind):
    return (
        '[project-snapshot-refused] {"category":"build_refused","kind":"' + kind
        + '","version":1}\n'
    )


def refused(capsys, output):
    """The fixed refusal category, after checking that nothing was left behind."""
    captured = capsys.readouterr()
    assert captured.out == ""
    assert not output.exists() and not list(output.parent.glob("*"))
    prefix, _, category = captured.err.splitlines()[0].partition(": ")
    assert prefix == "project snapshot refused"
    # Nothing else is written: no path, name, commit, count or exception text.
    assert captured.err == f"project snapshot refused: {category}\n" + evidence(category)
    return category


def test_copy_is_the_exact_committed_text_and_never_the_working_tree(
    repository, output, capsys,
):
    entries = {
        "README.md": "Grüße — 𝄞\n".encode(),
        "empty.txt": b"",
        "src/crlf.txt": b"one\r\ntwo\r\n\x0cthree",
        "src/tool.sh": ("100755", b"#!/bin/sh\n"),
    }
    revision = commit(repository, entries)
    git(repository, "update-ref", "HEAD", revision)
    git(repository, "reset", "-q", "--hard")
    (repository / "README.md").write_bytes(b"EDITED BUT NOT COMMITTED\n")
    (repository / "staged.txt").write_bytes(b"STAGED BUT NOT COMMITTED\n")
    git(repository, "add", "staged.txt")
    (repository / "untracked.txt").write_bytes(b"UNTRACKED\n")

    assert build(repository, revision, output) == 0

    raw = output.read_bytes()
    document = json.loads(raw)
    assert set(document) == {"version", "name", "commit", "tree", "files", "left_out"}
    assert (document["version"], document["name"], document["commit"]) == (1, "demo", revision)
    assert document["tree"] == git(repository, "rev-parse", revision + "^{tree}").decode().strip()
    assert document["left_out"] == []
    assert [row["path"] for row in document["files"]] == sorted(entries)
    text_bytes = 0
    for row in document["files"]:
        assert set(row) == {"path", "sha256", "text"}
        content = git(repository, "cat-file", "blob", f"{revision}:{row['path']}")
        assert row["text"].encode("utf-8") == content
        assert row["sha256"] == hashlib.sha256(content).hexdigest()
        text_bytes += len(content)
    assert b"COMMITTED" not in raw and b"UNTRACKED" not in raw
    assert raw == json.dumps(
        document, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")

    captured = capsys.readouterr()
    assert captured.err == ""
    report = json.loads(captured.out)
    assert report == {
        "sha256": hashlib.sha256(raw).hexdigest(), "name": "demo", "commit": revision,
        "tree": document["tree"], "files": 4, "text_bytes": text_bytes, "snapshot_bytes": len(raw),
        "included": sorted(entries), "left_out": [],
    }


def test_same_commit_builds_the_same_bytes(repository, output):
    revision = commit(repository, {"b.txt": b"b\n", "a.txt": b"a\n"})
    other = output.with_name("again.json")
    assert build(repository, revision, output) == build(repository, revision, other) == 0
    assert output.read_bytes() == other.read_bytes()


SECRET_NAMES = [
    ".env", ".ENV", ".env.production", "deploy/.Env.Local", "tls/Server.PEM", "server.Key",
    "store.PFX", "store.p12", "ID_RSA", "id_rsa.pub", "id_ed25519", "id_ed25519-old", ".netrc",
    ".NPMRC", ".pypirc", ".git-credentials", "credentials.json", "Credentials/readme.txt",
    "nested/CREDENTIALS-old/deep/note.ini", "auth.json", "app/Auth.JSON", "key.private.txt",
    "Site.Private.d/plain.txt", "deploy/Staging.ENV", "secrets.yml", "Secrets.YAML",
    "secrets.json", "client_secret_1.json", "service-account.json", "service_account-old.json",
    "serviceAccountKey.json", "token.json", "application_default_credentials.json",
    "aws-credentials/readme.txt", "gcp-credentials-old.json", "db_credentials.yml",
    "new_user_credentials.csv", "terraform.tfstate", "terraform.tfstate.backup", "prod.tfvars",
    "id_ecdsa", "id_ecdsa_sk.pub", "id_dsa", "login.ppk", "AuthKey_1.p8", "release.jks",
    "debug.keystore", "vault.kdbx", ".pgpass", ".htpasswd", "_netrc", ".ssh/config",
    ".aws/config", ".docker/config.json", "home/.kube/config", ".gnupg/pubring.kbx",
    "gcp-service-account.json", "secret.json", "secret.yaml", ".streamlit/secrets.toml",
    "secrets.ini", "secrets.properties", "client-secret.xml", "google_client_secret.json",
    "credential.conf", "app-secrets.cfg", "secrets/api.log", "credentials.yml.enc",
    "terraform.tfvars.json", "terraform.tfstate.1700000000.backup", ".dockercfg", "kubeconfig",
    "prod.kubeconfig", ".dev.vars", ".dev.vars.local", ".vault_pass", "pgpass.conf",
    "prod.env.local", ".env.sample.local", "server.key.bak", "server.pem.old", ".secrets/api",
    "secrets/db_password.txt",
    "passwords.txt", "Password.json", "config/db-passwd", "private_key.txt", "private-key.json",
    "privateKey.xml", "api_keys.json", "api-key.yaml", "apikey.txt", "access_token.txt",
    "access-token", "accessToken.json", "api_keys/prod.txt",
]
ORDINARY_NAMES = [
    ".env.example", ".Env.Example", "environment.md", "src/codex_access_credentials.py",
    "src/auth.json.md", "docs/private.md", "keys.txt", "my_id_rsa.md",
    "docs/live-credentials.md", "tests/test_presentation_credentials.py", "src/secrets.py",
    "src/token.py", "tokens.json", "docs/service-account.md", "src/ssh/config.py", ".dockerignore",
    "docker/config.json", "src/env.py", "credentials.py", "internal/credentials/credentials.go",
    "docs/credentials.md", "src/live-credentials/index.ts", "secrets/README.md", "Foo.private.h",
    "module.private.modulemap", "types.private.d.ts", ".env.sample", ".env.template", ".env.dist",
    "kubeconfig.go", "docs/kubeconfig.md", "src/config.env.ts", "src/server.key.ts",
    "accounts.json", "docs/private.txt", "src/password_form.py", "docs/api-keys.md",
    "src/private_key.go", "tests/access_token.test.ts", "passport.json", "secrets/deploy.sh",
]


def test_login_and_secret_names_are_left_out_unread_in_any_case_and_in_folders(
    repository, output, monkeypatch, capsys,
):
    marker = b"SYNTHETIC-PLACEHOLDER "
    revision = commit(
        repository,
        {name: marker + name.encode() for name in SECRET_NAMES}
        | {name: b"ordinary " + name.encode() for name in ORDINARY_NAMES},
    )
    requests = []
    original = project_snapshot._git

    def observe(*arguments, **options):
        requests.append(options.get("request", b""))
        return original(*arguments, **options)

    monkeypatch.setattr(project_snapshot, "_git", observe)
    assert build(repository, revision, output) == 0

    raw = output.read_bytes()
    document = json.loads(raw)
    assert {row["path"] for row in document["files"]} == set(ORDINARY_NAMES)
    assert document["left_out"] == [
        {"path": name, "reason": "secret_name"} for name in sorted(SECRET_NAMES)
    ]
    assert json.loads(capsys.readouterr().out)["left_out"] == document["left_out"]
    assert marker not in raw
    asked = b"".join(requests)
    assert blob_id(b"ordinary keys.txt") in asked
    for name in SECRET_NAMES:
        assert blob_id(marker + name.encode()) not in asked


def test_links_submodules_binary_and_oversize_files_are_left_out_with_a_reason(
    repository, output, monkeypatch, capsys,
):
    monkeypatch.setattr(project_snapshot, "MAX_FILE_BYTES", 64)
    revision = commit(repository, {
        "kept.txt": b"x" * 64,
        "too-large.txt": b"x" * 65,
        "zero.dat": b"text\0text",
        "latin1.txt": "café".encode("latin-1"),
        "surrogate.txt": b"\xed\xa0\x80",
        "link": ("120000", b"../../outside"),
        "vendored": ("160000", "1" * 40),
        ".env": ("120000", b"elsewhere"),
        "auth.json": b"{}",
    })
    assert build(repository, revision, output) == 0
    document = json.loads(output.read_bytes())
    assert [row["path"] for row in document["files"]] == ["kept.txt"]
    assert json.loads(capsys.readouterr().out)["included"] == ["kept.txt"]
    assert document["left_out"] == [
        {"path": ".env", "reason": "symlink"},
        {"path": "auth.json", "reason": "secret_name"},
        {"path": "latin1.txt", "reason": "binary"},
        {"path": "link", "reason": "symlink"},
        {"path": "surrogate.txt", "reason": "binary"},
        {"path": "too-large.txt", "reason": "too_large"},
        {"path": "vendored", "reason": "submodule"},
        {"path": "zero.dat", "reason": "binary"},
    ]
    # The reader accepts a built copy, and has a sentence for exactly the reasons a build gives.
    left_out = project_reading._parse(output.read_bytes()).left_out
    assert set(left_out.values()) == set(project_reading.LEFT_OUT_REASONS)


@pytest.mark.parametrize("name", [
    b"..", b".", b"/etc", b"a//b", b"a/../b", b"..\\up", b"a\\b", b"C:", b"C:/x", b"a.txt:stream",
    b"new\nline", b"escape\x1b[2J", b"delete\x7f", "c1\x85".encode(), b"\xff\xfe", b"n" * 1025,
])
def test_an_unsafe_tree_path_refuses_the_whole_copy(repository, output, capsys, name):
    content = blob(repository, b"content\n")
    tree = raw_tree(repository, (b"100644", b"a.txt", content), (b"100644", name, content))
    assert build(repository, commit_tree(repository, tree), output) == 1
    assert refused(capsys, output) == "path"


@pytest.mark.parametrize("folder", [b"..", b"C:", b"back\\slash"])
def test_an_unsafe_folder_refuses_the_whole_copy(repository, output, capsys, folder):
    inner = raw_tree(repository, (b"100644", b"file.txt", blob(repository, b"content\n")))
    tree = raw_tree(repository, (b"40000", folder, inner))
    assert build(repository, commit_tree(repository, tree), output) == 1
    assert refused(capsys, output) == "path"


@pytest.mark.parametrize(("limit", "value", "category"), [
    ("MAX_FILES", 2, "file_count"),
    ("MAX_TOTAL_BYTES", 29, "total_size"),
    ("MAX_SNAPSHOT_BYTES", 400, "snapshot_size"),
])
def test_a_limit_refuses_the_copy_and_never_drops_a_file_to_fit(
    repository, output, monkeypatch, capsys, limit, value, category,
):
    revision = commit(repository, {f"{name}.txt": b"0123456789" for name in "abc"})
    read = []
    original = project_snapshot._git

    def observe(*arguments, **options):
        read.append("cat-file" in arguments)
        return original(*arguments, **options)

    monkeypatch.setattr(project_snapshot, "_git", observe)
    monkeypatch.setattr(project_snapshot, limit, value)
    assert build(repository, revision, output) == 1
    assert refused(capsys, output) == category
    # Sizes come from the tree listing, so an oversize tree is refused before any content is read.
    assert any(read) is (category == "snapshot_size")

    monkeypatch.setattr(project_snapshot, limit, {"MAX_FILES": 3, "MAX_TOTAL_BYTES": 30}.get(
        limit, 4096,
    ))
    assert build(repository, revision, output) == 0
    assert len(json.loads(output.read_bytes())["files"]) == 3


def _touch(path):
    return f'echo ran > "{path.as_posix()}"'


def test_repository_configuration_attributes_and_hooks_run_nothing(
    repository, output, tmp_path, monkeypatch,
):
    ran = tmp_path / "ran"
    command = _touch(ran)
    hooks = tmp_path / "hooks"
    hooks.mkdir()
    for hook in ("post-checkout", "reference-transaction", "post-index-change"):
        (hooks / hook).write_text(f"#!/bin/sh\n{command}\n", encoding="utf-8")
        (hooks / hook).chmod(0o755)
    attributes = b"* filter=run diff=run text eol=crlf ident\n"
    revision = commit(repository, {".gitattributes": attributes, "file.txt": b"$Id$ line\n"})
    # Git takes attributes from the working tree and from the repository's own info folder.
    (repository / ".gitattributes").write_bytes(attributes)
    (repository / ".git" / "info" / "attributes").write_bytes(attributes)
    for key in (
        "core.fsmonitor", "core.pager", "pager.ls-tree", "pager.cat-file", "core.sshCommand",
        "core.editor", "core.askPass", "alias.ls-tree", "alias.cat-file", "alias.rev-parse",
        "filter.run.clean", "filter.run.smudge", "filter.run.process", "diff.run.textconv",
        "diff.run.command", "diff.external", "credential.helper",
    ):
        git(repository, "config", key, ("!" if key.startswith("alias.") else "") + command)
    git(repository, "config", "filter.run.required", "true")
    git(repository, "config", "core.hooksPath", hooks.as_posix())
    # The caller's own configuration and git variables must not reach the build either.
    ambient = tmp_path / "ambient.gitconfig"
    ambient.write_text("[core]\n\tbroken = [\n[", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(ambient))
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "no-such-repository"))
    monkeypatch.setenv("GIT_OBJECT_DIRECTORY", str(tmp_path / "no-such-objects"))
    monkeypatch.setenv("GIT_EXTERNAL_DIFF", command)
    monkeypatch.setenv("GIT_TRACE", str(tmp_path / "trace"))

    assert build(repository, revision, output) == 0

    texts = {row["path"]: row["text"] for row in json.loads(output.read_bytes())["files"]}
    assert texts["file.txt"] == "$Id$ line\n"
    assert not ran.exists() and not (tmp_path / "trace").exists()
    # The same content does change, and the command does run, once git applies the attributes.
    filtered = subprocess.run(
        ["git", "-C", str(repository), "cat-file", "--textconv", f"{revision}:file.txt"],
        capture_output=True, timeout=60, env=_ENVIRONMENT,
    )
    assert filtered.stdout != b"$Id$ line\n" and ran.exists()


def test_a_replacement_object_cannot_stand_in_for_committed_content(repository, output):
    revision = commit(repository, {"file.txt": b"committed\n"})
    git(
        repository, "replace", blob(repository, b"committed\n"), blob(repository, b"swapped!!\n"),
    )
    assert git(repository, "cat-file", "blob", f"{revision}:file.txt") == b"swapped!!\n"
    assert build(repository, revision, output) == 0
    assert json.loads(output.read_bytes())["files"][0]["text"] == "committed\n"


def test_missing_objects_refuse_the_copy_and_are_never_fetched(
    repository, output, tmp_path, capsys,
):
    revision = commit(repository, {"file.txt": b"only at the remote\n"})
    git(repository, "update-ref", "refs/heads/main", revision)
    git(repository, "config", "uploadpack.allowFilter", "true")
    git(repository, "config", "uploadpack.allowAnySHA1InWant", "true")
    partial = tmp_path / "partial"
    git(
        tmp_path, "clone", "-q", "--no-checkout", "--filter=blob:none",
        repository.as_uri(), str(partial),
    )
    contacted = tmp_path / "contacted"
    git(partial, "config", "remote.origin.uploadpack", f"{_touch(contacted)}; git-upload-pack")

    assert build(partial, revision, output) == 1
    assert refused(capsys, output) == "git_output"
    assert not contacted.exists()
    # The same clone does contact its remote when git may fetch, so the check above can fail.
    assert git(partial, "cat-file", "blob", f"{revision}:file.txt") == b"only at the remote\n"
    assert contacted.exists()


def test_an_existing_output_is_never_replaced(repository, output, capsys):
    revision = commit(repository, {"file.txt": b"content\n"})
    output.write_bytes(b"already reviewed")
    assert build(repository, revision, output) == 1
    captured = capsys.readouterr()
    assert captured.err == (
        "project snapshot refused: output_exists\n" + evidence("output_exists")
    )
    assert captured.out == ""
    assert output.read_bytes() == b"already reviewed"
    assert list(output.parent.iterdir()) == [output]


def test_an_interrupted_write_leaves_no_output(repository, output, monkeypatch, capsys):
    def fail(_):
        raise OSError("synthetic full disk")

    monkeypatch.setattr(project_snapshot.os, "fsync", fail)
    revision = commit(repository, {"file.txt": b"content\n"})
    assert build(repository, revision, output) == 1
    assert refused(capsys, output) == "output"


class Stream:
    """A stderr on which writing any line that starts with ``start`` fails."""

    def __init__(self, start, error):
        self.start, self.error, self.written = start, error, ""

    def write(self, text):
        if text.startswith(self.start):
            raise self.error
        self.written += text

    def flush(self):
        pass


@pytest.mark.parametrize(("start", "written"), [
    ("project", evidence("arguments")),
    ("[", "project snapshot refused: arguments\n"),
    ("", ""),
])
def test_a_failed_write_changes_neither_the_refusal_nor_its_exit_code(
    tmp_path, monkeypatch, start, written,
):
    stream = Stream(start, OSError("synthetic broken stream"))
    monkeypatch.setattr(project_snapshot.sys, "stderr", stream)
    assert build(tmp_path, "a" * 40, "relative.json") == 1
    assert stream.written.strip() == written.strip()


def test_an_interrupt_while_refusing_still_leaves_the_line(tmp_path, monkeypatch):
    stream = Stream("project", KeyboardInterrupt())
    monkeypatch.setattr(project_snapshot.sys, "stderr", stream)
    with pytest.raises(KeyboardInterrupt):
        build(tmp_path, "a" * 40, "relative.json")
    assert stream.written == evidence("arguments")


@pytest.mark.parametrize("folder", ["public", "public/deep", "öffentlich"])
def test_a_folder_inside_a_repository_is_refused_not_widened(
    repository, output, capsys, folder,
):
    # Git finds the repository from any folder in it, so this would copy private.txt as well.
    revision = commit(repository, {"private.txt": b"private\n", "public/a.txt": b"a\n"})
    (repository / folder).mkdir(parents=True)
    assert build(repository / folder, revision, output) == 1
    assert refused(capsys, output) == "not_top_folder"


def test_a_bare_repository_and_a_linked_worktree_are_copied(
    repository, output, tmp_path, capsys,
):
    revision = commit(repository, {"public/a.txt": b"a\n"})
    bare, linked = tmp_path / "bare.git", tmp_path / "linked"
    git(tmp_path, "clone", "-q", "--bare", str(repository), str(bare))
    git(repository, "worktree", "add", "-q", "--detach", str(linked), revision)
    assert build(linked / "public", revision, output) == 1
    assert refused(capsys, output) == "not_top_folder"
    copies = [output.with_name(name) for name in ("top.json", "bare.json", "linked.json")]
    for folder, copy in zip((repository, bare, linked), copies, strict=True):
        assert build(folder, revision, copy) == 0
    assert len({copy.read_bytes() for copy in copies}) == 1


def test_only_the_full_id_of_a_commit_is_accepted(repository, output, capsys):
    revision = commit(repository, {"file.txt": b"content\n"})
    git(repository, "update-ref", "refs/heads/main", revision)
    git(repository, "tag", "-a", "v1", "-m", "annotated", revision)
    tag = git(repository, "rev-parse", "refs/tags/v1").decode().strip()
    tree = git(repository, "rev-parse", revision + "^{tree}").decode().strip()
    assert len({tag, tree, revision}) == 3
    for other, category in (
        (tag, "commit"), (tree, "git_failed"), ("0" * 40, "git_failed"),
        ("main", "arguments"), (revision[:12], "arguments"), (revision.upper(), "arguments"),
        (revision + "\n", "arguments"), ("--batch" + "a" * 33, "arguments"),
    ):
        if other == revision:
            continue
        assert project_snapshot.main([
            "build", "--repository", str(repository), f"--commit={other}",
            "--name", "demo", "--output", str(output),
        ]) == 1
        assert refused(capsys, output) == category


@pytest.mark.parametrize("change", [
    {"repository": "relative"}, {"output": "relative.json"}, {"name": ""}, {"name": "a" * 65},
    {"name": "../up"}, {"name": "line\nbreak"}, {"repository": "missing"},
])
def test_arguments_are_checked_before_git_runs(repository, output, monkeypatch, capsys, change):
    monkeypatch.setattr(
        project_snapshot.subprocess, "run", lambda *_, **__: pytest.fail("git was started"),
    )
    values = {"repository": str(repository), "output": str(output), "name": "demo"} | change
    if change == {"repository": "missing"}:
        values["repository"] = str(repository / "missing")
    assert project_snapshot.main([
        "build", "--repository", values["repository"], "--commit", "a" * 40,
        f"--name={values['name']}", "--output", values["output"],
    ]) == 1
    assert refused(capsys, output) == "arguments"


def test_git_runs_without_a_shell_within_a_time_bound(repository, output, monkeypatch, capsys):
    revision = commit(repository, {"file.txt": b"content\n"})
    calls = []

    def expire(command, **options):
        calls.append((command, options))
        raise subprocess.TimeoutExpired(command, options["timeout"])

    monkeypatch.setattr(project_snapshot.subprocess, "run", expire)
    assert build(repository, revision, output) == 1
    assert refused(capsys, output) == "git_timeout"
    [(command, options)] = calls
    assert os.path.isabs(command[0]) and 0 < options["timeout"] <= 120
    assert options.get("shell", False) is False
    assert options["env"]["GIT_TERMINAL_PROMPT"] == "0"
    assert not {"HOME", "USERPROFILE", "XDG_CONFIG_HOME"} & set(options["env"])


def test_a_git_found_only_in_the_current_folder_is_refused(
    repository, output, monkeypatch, capsys,
):
    monkeypatch.setattr(project_snapshot.shutil, "which", lambda _: os.path.join(".", "git.exe"))
    monkeypatch.setattr(
        project_snapshot.subprocess, "run", lambda *_, **__: pytest.fail("git was started"),
    )
    assert build(repository, "a" * 40, output) == 1
    assert refused(capsys, output) == "git_unavailable"
