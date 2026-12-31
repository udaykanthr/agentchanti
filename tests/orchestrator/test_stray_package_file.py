"""An `__init__.py` written only because a gate looked in the wrong folder.

Measured 2026-12-31 over five django-webapp runs: a gate read `site.core`
from the repository root, the model wrote `site/__init__.py` to allow it,
and the site's own test command broke later. Plain packages here: the rule
is about folders, not about Django.
"""
from types import SimpleNamespace

import pytest

from agentchanti.agent_tools import AgentTools
from agentchanti.executor import Executor
from agentchanti.llm.chat_types import ChatResponse, ToolCall
from agentchanti.orchestrator import gate_integrity
from agentchanti.orchestrator.agent_loop import run_agent_loop
from agentchanti.orchestrator.gate_directory import gate_directory_variants
from agentchanti.orchestrator.memory import FileMemory

# `site_app.conf` lives in the inner package, `site_app.core` beside it.
GATE = ('python -c "import site_app.conf; from site_app.core.forms import F; '
        'assert F == 1"')
FIXED = ('cd site_app && python -c "import site_app.conf; '
         'from core.forms import F; assert F == 1"')
FORMS = "site_app/core/forms.py"
STRAY = "site_app/__init__.py"
SHIM = ("import os\n__path__.append(os.path.join(os.path.dirname(__file__), "
        "'site_app'))\n")


def put(root, files):
    for name, body in files.items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body, encoding="utf-8")


def turn(**files):
    return ChatResponse(tool_calls=[ToolCall(
        name="write_file", id=str(i), arguments={"path": p, "content": b})
        for i, (p, b) in enumerate(files.items())], stop_reason="tool_calls")


class LLM:
    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def chat(self, messages, tools=None):
        self.seen.append([m.content or "" for m in messages])
        return self.replies.pop(0)


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gate_integrity, "_repairs", {})
    gate_integrity.reset_gate_verdicts()
    put(tmp_path, {"site_app/site_app/__init__.py": "",
                   "site_app/site_app/conf.py": "X = 1\n",
                   "site_app/core/__init__.py": ""})

    def loop(*replies, gate=GATE, planned=(FORMS,)):
        memory = FileMemory()
        memory._plan_declared_files = set(planned)
        llm = LLM(*replies)
        tools = AgentTools(project_root=str(tmp_path), executor=Executor(),
                           memory=memory)
        ok, info = run_agent_loop(llm, tools, "write the form", "task",
                                  max_turns=len(replies) + 1, verify_cmd=gate,
                                  required_files={FORMS})
        return SimpleNamespace(ok=ok, info=info, llm=llm, memory=memory)
    return SimpleNamespace(root=tmp_path, loop=loop)


def test_the_import_path_is_corrected_so_no_file_is_needed(project):
    got = project.loop(turn(**{FORMS: "F = 1\n"}))
    assert got.ok and len(got.llm.seen) == 1
    assert gate_integrity.effective_gate(GATE) == FIXED


def test_the_model_sees_why_the_corrected_check_fails(project):
    got = project.loop(turn(**{FORMS: "F = 22\n"}), turn(**{FORMS: "F = 1\n"}))
    assert got.ok
    shown = got.llm.seen[1][-1]
    assert FIXED in shown and "AssertionError" in shown
    assert "Do not add files" in shown


def test_the_corrected_failure_is_not_shown_when_it_is_no_better(project):
    # Still about a missing module, so nothing proves the correction right.
    got = project.loop(turn(**{FORMS: "import nowhere\n"}),
                       turn(**{FORMS: "F = 1\n"}))
    assert got.ok and "Corrected, it is" not in got.llm.seen[1][-1]


def test_a_file_written_for_the_gate_is_removed(project):
    got = project.loop(turn(**{FORMS: "F = 1\n", STRAY: SHIM}))
    assert got.ok
    assert not (project.root / STRAY).exists()
    assert gate_integrity.effective_gate(GATE) == FIXED
    assert STRAY not in got.memory.all_files()


@pytest.mark.parametrize("why, gate, planned", [
    ("the plan asked for it", GATE, (FORMS, STRAY)),
    ("the gate passes without it",
     'python -c "import sys; sys.path.insert(0, \'site_app\'); '
     'from core.forms import F; assert F == 1"', (FORMS,)),
    ("the gate asks for the file itself",
     f"python -c \"assert open('{STRAY}').read()\"", (FORMS,)),
])
def test_any_other_package_file_is_kept(project, why, gate, planned):
    got = project.loop(turn(**{FORMS: "F = 1\n", STRAY: SHIM}),
                       gate=gate, planned=planned)
    assert got.ok, got.info
    assert (project.root / STRAY).read_text(encoding="utf-8") == SHIM, why


def test_code_that_uses_the_package_keeps_it(project):
    # Nothing under the corrected reading can import this, so it is real.
    got = project.loop(turn(**{
        STRAY: SHIM, "site_app/core/util.py": "F = 1\n",
        FORMS: "from site_app.core.util import F\n"}))
    assert got.ok and (project.root / STRAY).exists()


def test_a_package_file_that_was_already_there_is_never_a_candidate(project):
    put(project.root, {STRAY: "OLD = 1\n"})
    got = project.loop(turn(**{FORMS: "F = 1\n", STRAY: SHIM}))
    assert got.ok and (project.root / STRAY).exists()


@pytest.mark.parametrize("cmd, want", [
    # Named inside the folder only, so the prefix goes, wherever it is used.
    ("python -c \"import web.core; patch('web.core.x')\"",
     "python -c \"import core; patch('core.x')\""),
    # A package of the same name sits inside and owns this one.
    ('python -c "import web.conf"', 'python -c "import web.conf"'),
    # Nothing on disk says what it is.
    ('python -c "import web.later"', 'python -c "import web.later"'),
    ("python -c \"Path('web') / 'a'\"", "python -c \"Path('.') / 'a'\""),
    ("python -c \"name == 'web'\"", "python -c \"name == 'web'\""),
])
def test_only_references_the_disk_confirms_are_rewritten(tmp_path, cmd, want):
    put(tmp_path, {"web/core/__init__.py": "", "web/web/conf.py": "",
                   "web/only.py": ""})
    [(_why, got)] = gate_directory_variants(
        cmd, "No module named 'only'", ["web/only.py"], root=str(tmp_path))
    assert got == f"cd web && {want}"
