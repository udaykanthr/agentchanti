"""Scaffolding into a directory that already holds files.

Measured 2026-12-29: `npm create vite@latest .` was cancelled by this
tool's own `.agentchanti/` and seeded contract (8 recovery turns, ~35k
tokens), and the recovery reached for `--overwrite`, which deletes
everything in the directory, `.agentchanti/snapshots` included.

Only the scaffolder process is faked; `Executor.run_command` is real. The
fake wipes its directory when given the flag, as create-vite and
create-vue were both observed to.
"""
import os
import shutil

import pytest

from agentchanti import scaffold
from agentchanti.executor import Executor

VITE = "npm create vite@latest . -- --template react"
TEMPLATE = {
    "package.json": '{"name": "x"}', "index.html": "<html>",
    "src/main.jsx": "template main", "README.md": "template readme",
    ".gitignore": "# logs\nnode_modules\ndist\n",
}


class FakeProcessExecutor(Executor):
    def __init__(self, template=TEMPLATE, ok=True):
        super().__init__()
        self.calls = []
        self.template, self.ok = template, ok

    def _run_command_once(self, cmd, env=None, timeout=120,
                          background=False, cwd=None):
        cwd = cwd or os.getcwd()
        self.calls.append((cmd, cwd))
        if "create" not in cmd:
            return True, "ran"
        if not self.ok:
            return False, "network down"
        if "--overwrite" in cmd or "--force" in cmd:
            for name in os.listdir(cwd):
                p = os.path.join(cwd, name)
                shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
        if any(n != ".git" for n in os.listdir(cwd)):
            return True, "Operation cancelled"
        for rel, body in self.template.items():
            p = os.path.join(cwd, rel)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w") as f:
                f.write(body)
        return True, f"Scaffolding project in {cwd}..."


def put(root, rel, body="mine"):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(body)
    return p


def tree(root):
    return {p.relative_to(root).as_posix(): p.read_text()
            for p in root.rglob("*") if p.is_file()}


@pytest.fixture
def root(tmp_path):
    """What the run's own root looks like before step 1."""
    r = tmp_path / "my-app"
    put(r, ".agentchanti/logs/agent.log")
    put(r, "acceptance.contract.test.mjs")
    return r


def test_our_own_files_no_longer_cancel_the_scaffold(root):
    before = tree(root)
    ex = FakeProcessExecutor()
    ok, out = ex.run_command(VITE, cwd=str(root))
    assert ok, out
    after = tree(root)
    assert after["src/main.jsx"] == "template main"
    assert before.items() <= after.items()
    assert not (root / ".agentchanti" / "scaffold").exists()
    # The command is unchanged and the package name is still the project's.
    assert ex.calls[0][0] == VITE
    assert os.path.basename(ex.calls[0][1]) == "my-app"
    assert "scaffold" + os.sep not in out


def test_empty_directory_runs_as_written(tmp_path):
    (tmp_path / ".git").mkdir()
    ex = FakeProcessExecutor()
    assert ex.run_command(VITE, cwd=str(tmp_path))[0]
    assert ex.calls == [(VITE, str(tmp_path))]
    assert not (tmp_path / ".agentchanti").exists()


@pytest.mark.parametrize("cmd", [
    VITE + " --overwrite",
    "npm create vue@latest . -- --default --force",
])
def test_the_wiping_flag_deletes_nothing(root, cmd):
    put(root, "notes.txt")
    before = tree(root)
    ex = FakeProcessExecutor()
    ok, out = ex.run_command(cmd, cwd=str(root))
    assert ok, out
    assert before.items() <= tree(root).items()
    assert "--overwrite" not in ex.calls[0][0]
    assert "--force" not in ex.calls[0][0]


def test_a_conflict_changes_nothing(root):
    put(root, "src/main.jsx", "my work")
    before = tree(root)
    ok, out = FakeProcessExecutor().run_command(VITE, cwd=str(root))
    assert not ok
    assert "src/main.jsx" in out and "Nothing was changed" in out
    assert tree(root) == before


def test_an_existing_project_is_never_scaffolded_over(root):
    put(root, "package.json", "{}")
    before = tree(root)
    ex = FakeProcessExecutor()
    ok, out = ex.run_command(VITE + " --overwrite", cwd=str(root))
    assert not ok and "package.json" in out
    assert ex.calls == [] and tree(root) == before


def test_readme_kept_and_gitignore_merged(root):
    put(root, "README.md", "my readme")
    put(root, ".gitignore", "secret.env\ndist")
    assert FakeProcessExecutor().run_command(VITE, cwd=str(root))[0]
    assert (root / "README.md").read_text() == "my readme"
    assert (root / ".gitignore").read_text().split() == [
        "secret.env", "dist", "node_modules"]


def test_the_rest_of_a_chain_runs_in_the_project(root):
    ex = FakeProcessExecutor()
    ok, _ = ex.run_command(VITE + " 2>&1 && npm install", cwd=str(root))
    assert ok
    assert ex.calls[1] == ("npm install", str(root))


def test_a_failed_scaffold_moves_nothing_and_stops_the_chain(root):
    before = tree(root)
    ex = FakeProcessExecutor(ok=False)
    ok, out = ex.run_command(VITE + " && npm install", cwd=str(root))
    assert not ok and "network down" in out
    assert len(ex.calls) == 1 and tree(root) == before


def test_a_move_that_fails_partway_is_undone(root, monkeypatch):
    before = tree(root)
    real, seen = os.rename, []

    def flaky(s, d):
        seen.append(d)
        if len(seen) == 3:
            raise OSError("disk full")
        real(s, d)
    monkeypatch.setattr(scaffold.os, "rename", flaky)
    ok, out = FakeProcessExecutor().run_command(VITE, cwd=str(root))
    assert not ok and "disk full" in out
    assert tree(root) == before


@pytest.mark.parametrize("cmd", [
    "npm create vite@latest app -- --template react --overwrite",
    "npm create vite@latest -- --template react app --overwrite",
    "cd app && npm create vite@latest . -- --overwrite",
    "echo y | npx create-vite app --overwrite",
    "npm create vue@latest app -- --force",
    "npx --yes create-vue@latest ./app --force",
])
def test_overwriting_a_directory_with_work_is_refused(tmp_path, cmd):
    put(tmp_path, "app/src/App.jsx")
    ex = FakeProcessExecutor()
    ok, out = ex.run_command(cmd, cwd=str(tmp_path))
    assert not ok and "refused" in out
    assert ex.calls == []
    # Background commands must not round the check.
    assert not ex.run_command(cmd, cwd=str(tmp_path), background=True)[0]
    assert ex.calls == []


@pytest.mark.parametrize("cmd", [
    "npm create vite@latest new-app -- --overwrite",      # nothing there
    "npm create vite@latest app -- --template react",      # tool refuses
    "mkdir new && cd new && npm create vite@latest .",
    "npm install --force",
    "npm run build -- --overwrite",
    "git commit -m 'npm create vite@latest . --overwrite'",
])
def test_other_commands_are_untouched(tmp_path, cmd):
    put(tmp_path, "app/src/App.jsx")
    assert scaffold.run_staged(None, cmd, str(tmp_path)) is None
    assert scaffold.overwrite_reason(cmd, str(tmp_path)) is None
