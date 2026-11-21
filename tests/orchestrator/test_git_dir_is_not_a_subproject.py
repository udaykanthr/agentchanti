r"""`.git/` is never a sub-project root, and the agent may not write into it.

Measured 2026-11-19, "an end to end simple commerce application with FE
using React and BE any service". A gate asserted the host ran Node 24; the
host had 22. The agent copied a Node 24 `node.exe` into the project and
edited `.git/info/exclude` to hide it. That edit was the only nested path
in FileMemory, so `_detect_subproject_root` answered `.git/`:

    Memory: package.json, .git/info/exclude
    [SubProject] Detected sub-project root: .git/
    [Executor] npm install react ... (cwd=.git)
    [Executor] cd .git && node -e "...readFileSync('vitest.setup.js')..."
    [GateIntegrity] gate STALLED — 7 identical failing verdicts ...

Every later gate looked for root files inside `.git`, step 4.1 stalled
over a correct `vitest.setup.js`, and the run failed at wave 4 of 9.

These tests replay that memory and go through the real tool construction
path for the write guard.
"""

import pytest

from agentchanti.agent_tools import vcs_metadata_reason
from agentchanti.llm.chat_types import ToolCall
from agentchanti.orchestrator.agent_loop import build_step_tools
from agentchanti.orchestrator.memory import FileMemory
from agentchanti.orchestrator.step_handlers import _detect_subproject_root

EXCLUDE = "# git ls-files --others --exclude-from=.git/info/exclude\n/node.exe\n"


@pytest.fixture
def incident(tmp_path, monkeypatch):
    """The test1 tree after wave 2, with the run's own memory."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "package.json").write_text('{"name": "simple-commerce"}')
    (tmp_path / ".git" / "info").mkdir(parents=True)
    (tmp_path / ".git" / "info" / "exclude").write_text(EXCLUDE)
    mem = FileMemory()
    mem.update({
        "_cmd_output/step_1.txt": "$ npm init -y\nWrote to package.json",
        "package.json": '{"name": "simple-commerce"}',
        ".git/info/exclude": EXCLUDE,
    })
    return tmp_path, mem


def test_the_incident_memory_has_no_subproject(incident):
    _, mem = incident
    assert _detect_subproject_root(mem) is None


def test_git_alone_without_a_root_manifest_is_still_not_a_subproject(
        incident):
    """The root-manifest guard must not be what saves it: the
    single-first-component rule runs before that guard."""
    root, _ = incident
    (root / "package.json").unlink()
    mem = FileMemory()  # filled first: it skips manifests already on disk
    mem.update({".git/info/exclude": EXCLUDE, ".git/package.json": "{}"})
    (root / ".git" / "package.json").write_text("{}")
    assert ".git/package.json" in mem.all_files()
    assert _detect_subproject_root(mem) is None


@pytest.mark.parametrize("dot_dir", [".github", ".vscode", ".hg"])
def test_other_dot_directories_are_not_subprojects(tmp_path, monkeypatch,
                                                   dot_dir):
    monkeypatch.chdir(tmp_path)
    mem = FileMemory()  # filled first: it skips manifests already on disk
    mem.update({f"{dot_dir}/package.json": "{}"})
    (tmp_path / dot_dir).mkdir()
    (tmp_path / dot_dir / "package.json").write_text("{}")
    assert f"{dot_dir}/package.json" in mem.all_files()
    assert _detect_subproject_root(mem) is None


def test_a_real_scaffold_is_still_detected_beside_git(tmp_path, monkeypatch):
    """The filter must not cost the case the function exists for."""
    monkeypatch.chdir(tmp_path)
    mem = FileMemory()
    mem.update({
        ".git/info/exclude": EXCLUDE,
        "my-app/package.json": "{}",
        "my-app/src/App.jsx": "export default () => null",
    })
    (tmp_path / ".git" / "info").mkdir(parents=True)
    (tmp_path / "my-app").mkdir()
    (tmp_path / "my-app" / "package.json").write_text("{}")
    assert _detect_subproject_root(mem) == "my-app"


# ── the write guard ───────────────────────────────────────────────────

@pytest.mark.parametrize("rel", [
    ".git/info/exclude", ".git/config", ".git\\hooks\\pre-commit",
    "sub/.git/HEAD", ".hg/hgrc", ".svn/entries",
])
def test_vcs_paths_are_named(rel):
    assert vcs_metadata_reason(rel) is not None


@pytest.mark.parametrize("rel", [
    ".gitignore", ".gitattributes", ".github/workflows/ci.yml",
    "src/git/client.js", "package.json", ".git",
])
def test_ordinary_paths_are_not(rel):
    assert vcs_metadata_reason(rel) is None


def _tools(root):
    return build_step_tools(None, FileMemory(), project_root=str(root))


def test_the_incident_edit_is_refused(incident):
    root, _ = incident
    tools = _tools(root)
    out = tools.execute(ToolCall(name="edit_file", arguments={
        "path": ".git/info/exclude",
        "old_text": "/node.exe\n",
        "new_text": "/node.exe\n/other.exe\n",
    }))
    assert out.startswith("ERROR: refusing to edit")
    assert (root / ".git" / "info" / "exclude").read_text() == EXCLUDE


def test_writing_into_git_is_refused(incident):
    root, _ = incident
    tools = _tools(root)
    out = tools.execute(ToolCall(name="write_file", arguments={
        "path": ".git/hooks/pre-commit", "content": "exit 0\n"}))
    assert out.startswith("ERROR: refusing to write")
    assert not (root / ".git" / "hooks").exists()


def test_gitignore_at_the_root_is_still_writable(incident):
    """The refusal points at .gitignore, so that route must stay open."""
    root, _ = incident
    tools = _tools(root)
    out = tools.execute(ToolCall(name="write_file", arguments={
        "path": ".gitignore", "content": "node_modules/\n"}))
    assert not out.startswith("ERROR")
    assert (root / ".gitignore").read_text() == "node_modules/\n"
