"""Build a new project or feature from an agreed checklist.

The planner splits a request into many small steps, each run as its own
conversation that cannot see the others. Measured 2026-12-31 on "implement a
2d snake game using pygame with production ready features": the plan never
named a start screen, difficulty, sound or rising speed, so every check
passed without them, and 10 separate conversations cost three times the
output of one. Asking for the feature list first, then building it in one
conversation that goes back through the list, produced all four in 3 of 3.

`propose` writes the checklist and returns one CODE step per stage, so wave
snapshots, the gate ledger, checkpoints, recovery and the evidence check all
apply unchanged. `run_build_step` runs a stage. When the run fails, the CLI
calls `set_aside` and starts again with the ordinary planner.

Fixes, refactors and small edits are not offered to it, and the model can
decline a request that slips through.
"""

from __future__ import annotations

import copy
import os
import re
import shutil
import tempfile
import threading
import time
from collections import Counter

from ..cli_display import log
from ..llm.chat_types import Message
from .entry_point import (declared_entry, entry_problem, find_started,
                          name_clash)
from .plan_step import PlanStep

BUILD_TURNS = 40
REVIEW_TURNS = 12
FIX_TURNS = 10
FIX_ROUNDS = 2
READ_TURNS = 6

#: What `_main_impl` returns to ask for a second run with the planner.
FALLBACK = "checklist-fallback"

SYSTEM = """You are a coding agent. You agree a feature checklist, then build every item on it in one continuous session, using the tools provided.
- Keep the design small and direct: a few cohesive files, no unused code. Everything you write must be reachable by the user.
- Write several files in one turn when you can. Do not re-read files you just wrote.
- Work in the project folder itself, not in a new folder inside it.
- Any command you run must end by itself. Start a window or a server only in a headless mode or with a time limit.
- In a new project, include a short README, a dependency file if one is needed, and a focused test suite for the core logic. Write them for the framework's own test runner if it has one. The plain test command, run in the project folder with no path, must find them (plain `unittest` needs a tests/__init__.py).
- In an existing project, follow its structure and style. Do not edit its existing tests; add new ones beside them.
- Run the tests and start the app before finishing. Fix what fails. Delete any scratch files you made for checking.
- An outside address written from memory may be wrong. Request each image, script or font you link to once, and replace any that does not answer 200.
- Finish with a short plain-text summary and no tool calls."""

_ASK = """Reply with the checklist only: no code.

If the request is a question, a bug fix, a refactor, a change to a few lines, tests for existing code, a command to run, or work inside an external application, reply with exactly one line instead: SKIP: <reason>

LANGUAGE: the programming language, in one word.
FEATURES: numbered items, one line each, saying what the user sees or does. First everything the request asks for, keeping its exact numbers and names. {extras}
INTERFACE: the entry file, and for the core logic (usable without a display or a server) the file, class or function, arguments, methods and attributes with exact names, types and behaviour, precise enough for someone else to write tests from.
STAGES: one line per stage, as "1: items 1-6". Use a single stage unless there are more than 12 items or several separate parts such as a server and a web page. Each stage must work and be testable by itself.
CHECK: one shell command that builds the project if it has a build and runs every one of its own tests, including those later stages add: name their folder or a pattern such as tests/*.test.js, not single files. It must exit 0 only when they pass. If the request names a test command, use exactly that one; otherwise the framework's own, if it has one. It starts in the current folder, so begin with `cd <folder> &&` if the project is built inside another. Dependencies are already installed when it runs. It must not start the app, and only the command goes on this line."""

_EXTRAS_NEW = (
    "Then what makes this kind of product feel polished, at least one item "
    "for each of these that it can have: how it starts, what users can "
    "adjust, feedback on their actions (visual, and sound in a game), how it "
    "progresses or gets harder over time, what it saves, how it ends or "
    "restarts. Add nothing when the request is for a single function or a "
    "short script, or says simple, minimal or only. No accounts, paid "
    "services or extra frameworks unless the request asks, and nothing it "
    "rules out.")
_EXTRAS_FEATURE = (
    "Then only what this feature itself needs to feel finished, such as empty, "
    "loading and error states, a way to undo or clear, and keyboard use. Do "
    "not add other features, pages or settings, change behaviour the request "
    "does not mention, or add a framework. Nothing extra when the request "
    "says simple, minimal or only.")

_REVIEW = (
    "Now go through FEATURES items {items}. For each one, find where the "
    "running program does it and how the user reaches it, starting from "
    "launch. Build or connect anything missing or unreachable, and check that "
    "text fits inside the window or page. Work out every speed and delay in "
    "real time: a person must be able to follow it and react. Then drive the "
    "core logic without a window through long sessions of varied random input, "
    "until each way it can end has happened, and fix whatever crashes or gets "
    "stuck. Then reply with "
    "one line per item: number, file and function, how the user reaches it. "
    "Start an item's text with MISSING if any part of it is not built yet.")

# Measured 2027-01-02: 7 of 41 reviews named no item ("SKIP: requires extensive
# manual analysis"), and each counted as a review with nothing missing.
_NO_REVIEW = (
    "That is not a review, and SKIP is not an answer here: the project is in "
    "this folder and you can read and run it. These items were agreed:\n"
    "{items}\n\nRead the code, build every one that is missing, and connect "
    "it to the running program. Then reply with one line per item: number, "
    "file and function, how the user reaches it. Start an item's text with "
    "MISSING if any part of it is not built yet.")


def _names_an_item(review: str, items) -> bool:
    return any(int(n) in items for n in
               re.findall(r"(?m)^\W*(\d{1,3})\b", review or ""))


COMPLETE_ROUNDS = 2
_COMPLETE = (
    "These items are agreed but, by your own account, not finished:\n{items}\n\n"
    "Build them now, completely, and connect them to the running program. "
    "Generate any sound or image they need in code rather than relying on a "
    "file that is not there. Keep the tests passing. Then reply with one line "
    "for each of these items, as before.")
# What reviews said of features that were not there, over 23 small-model
# builds. Only ever costs a turn when it is wrong.
_UNFINISHED_RE = re.compile(
    r"\bMISSING\b|(?i:\(missing\)|\bplaceholder|\bno[- \u2011]op\b|\bunimplemented\b"
    r"|\bunreachable\b|\b(?:presently|currently) (?:missing|omitted)\b"
    r"|\bare missing\b|\bnot presented\b"
    r"|\b(?:could|can|would need to|needs to) be added\b"
    r"|\bnot (?:\w+ ){0,2}(?:implemented|wired|built|supported|connected)\b)")


def _unfinished(review: str, items) -> dict:
    """{item number: what the review says} for items it calls unfinished."""
    found = {}
    for line in (review or "").splitlines():
        line = line.strip()
        number = re.match(r"\W*(\d+)\b", line)
        if (number and int(number.group(1)) in items
                and _UNFINISHED_RE.search(line)):
            found[int(number.group(1))] = line[:300]
    return found


# ── State for one run ────────────────────────────────────────────────────

class _Run:
    """What `propose` leaves for the build and for a fallback."""

    def __init__(self) -> None:
        self.messages: list = []       # the checklist conversation
        self.files_before: set = set()
        self.snapshot = ""             # the copy taken before this run
        self.new_project = False
        self.contract: "threading.Thread | None" = None
        self.contract_dir = ""
        self.contract_digest = ""
        self.protected: set = set()
        self.entry = ""                # the file that starts the program
        self.unfinished: dict = {}     # agreed features never completed
        self.silent_check = ""         # a failed check that ran no test
        self.memory: dict = {}         # files of learned notes, as they were
        self.keep = ""                 # a fault not worth starting over for
        self.only_unverified = False   # nothing failed, nothing confirmed it


_run: "_Run | None" = None
_disabled = False
_set_aside_at = ""


def reset() -> None:
    """Forget the previous run; the next one may use a checklist again."""
    global _run, _disabled, _set_aside_at
    _run, _disabled, _set_aside_at = None, False, ""


def active() -> bool:
    return _run is not None


def promised_entry() -> str:
    """The entry file this run agreed to build, or ""."""
    return _run.entry if _run is not None else ""


def unfinished_features() -> tuple:
    """Agreed features the model itself still calls unfinished."""
    return tuple(f"{n}. {text}" for n, text in
                 sorted(_run.unfinished.items())) if _run is not None else ()


def kept_because() -> str:
    """Why a failed run keeps its build, as one sentence, or ""."""
    if _run is None:
        return ""
    if _run.keep:
        return f"{_run.keep}. The build is kept."
    if _run.only_unverified:
        return ("The build passed its own checks, but nothing independent "
                "verified it, and require_independent_evidence is set.")
    return ""


def keep_build(reason: str) -> None:
    """Fail the run without replacing what it built."""
    if _run is not None:
        _run.keep = reason


# ── Checklist ────────────────────────────────────────────────────────────

# `get_backend` resolves no aliases, so these must be the names it knows.
_LANGUAGE_NAMES = {"c++": "cpp", "c#": "csharp", "golang": "go",
                   "js": "javascript", "ts": "typescript", "node": "javascript",
                   "py": "python",
                   # A plain site: the shipped JavaScript contract judges it.
                   "html": "javascript", "css": "javascript"}
_HEADINGS = ("LANGUAGE", "FEATURES", "INTERFACE", "STAGES", "CHECK")
_HEADING_RE = re.compile(
    r"^[ \t]*[#*]*[ \t]*(" + "|".join(_HEADINGS) + r")[ \t]*[*]*[ \t]*:?[ \t]*"
    r"[*]*[ \t]*(.*)$", re.MULTILINE)
_ITEM_RE = re.compile(r"^\s*[*-]?\s*\**(\d+)[.):]\**\s+(.+)$", re.MULTILINE)
_STAGE_RE = re.compile(r"^\D{0,12}\d+\W+(.*)$")
_RANGE_RE = re.compile(r"(\d+)\s*(?:[-–—]|to|through)\s*(\d+)|(\d+)")


def _sections(text: str) -> dict:
    found = list(_HEADING_RE.finditer(text or ""))
    out: dict = {}
    for i, m in enumerate(found):
        end = found[i + 1].start() if i + 1 < len(found) else len(text)
        out.setdefault(m.group(1), (m.group(2) + text[m.end():end]).strip())
    return out


def _stages(text: str, items: list) -> list:
    """Item numbers per stage. Every item lands in exactly one stage."""
    stages, seen = [], set()
    for line in (text or "").splitlines():
        m = _STAGE_RE.match(line.strip())
        if not m:
            continue
        # Only the item list, not numbers in a description after it.
        listed = re.split(r"\s[-–—(]\s?|[;:]\s", re.sub(
            r"^.*?items?\s*:?\s*", "", m.group(1), flags=re.I))[0]
        chosen = []
        for a, b, one in _RANGE_RE.findall(listed):
            for n in (range(int(a), int(b) + 1) if a else [int(one)]):
                if n in items and n not in seen:
                    seen.add(n)
                    chosen.append(n)
        if chosen:
            stages.append(chosen)
    if len(stages) < 2:
        return [list(items)]
    stages[-1].extend(n for n in items if n not in seen)
    return stages


def _command(text: str) -> "str | None":
    for line in (text or "").splitlines():
        # "`pytest` in the project root" is a command and a remark.
        quoted = re.search(r"(?<!`)`([^`]+)`(?!`)", line)
        line = (quoted.group(1) if quoted else line).strip().strip("`").strip()
        if line and not line.lower().startswith(("bash", "sh", "powershell")):
            return line
    return None


def parse(text: str) -> "dict | None":
    """The checklist as data, or None when it cannot be used."""
    parts = _sections(text)
    features = {int(n): line.strip() for n, line in
                _ITEM_RE.findall(parts.get("FEATURES", ""))}
    if not features:                     # bulleted, or one plain line each
        lines = [re.sub(r"^[\s*•–-]+", "", line).strip()
                 for line in parts.get("FEATURES", "").splitlines()]
        features = dict(enumerate(filter(None, lines), 1))
    if not features or not parts.get("INTERFACE"):
        return None
    named = re.match(r"[A-Za-z+#]+", parts.get("LANGUAGE", "").strip("`* "))
    language = named.group(0).lower() if named else ""
    return {
        "features": features,
        "stages": _stages(parts.get("STAGES", ""), sorted(features)),
        "check": _command(parts.get("CHECK", "")),
        "language": _LANGUAGE_NAMES.get(language, language),
        "entry": declared_entry(parts["INTERFACE"]),
        "spec": text.strip(),
    }


def _complaint(text: str, found: "dict | None") -> str:
    """What to ask the model to correct in its checklist, or ""."""
    if found is None:
        return ("That could not be read as a checklist. Reply again with the "
                "headings LANGUAGE, FEATURES, INTERFACE, STAGES and CHECK, "
                "each on its own line followed by a colon, and the features "
                "numbered \"1.\", \"2.\". No code and no questions.")
    clash = name_clash(_sections(text)["INTERFACE"])
    if clash:
        return (f"`{clash}` and the folder `{clash[:-3]}/` cannot both exist: "
                "Python would have two modules with one name. Rename one of "
                "them everywhere and reply again with the whole checklist.")
    return ""


_AND_RE = re.compile(r'&&(?=(?:[^"]*"[^"]*")*[^"]*$)')
# A shell condition on the exit status `&&` already passes on, a message, or
# the app itself. A game never exits, so a check that starts it times out:
# measured 2027-01-02, the model then made the game quit when not in a
# terminal.
_NOT_A_CHECK_RE = re.compile(
    r"^(?:if\s*\[|echo\b"
    r"|(?:python3?|py)\s+(?!\S*(?:manage|test|check|build|setup|verify))"
    r"\S+\.py$)", re.I)


def _only_checks(cmd: "str | None", task: str) -> "str | None":
    """*cmd* without the parts that check nothing, unless the user wrote it."""
    if not cmd or cmd in task:
        return cmd
    parts = [p.strip() for p in _AND_RE.split(cmd)]
    kept = [p for p in parts if not _NOT_A_CHECK_RE.match(p)]
    if len(kept) == len(parts) or all(p.startswith("cd ") for p in kept):
        return cmd
    log.info("[Checklist] check shortened from: %s", cmd)
    return " && ".join(kept)


def _usable_check(cmd: "str | None", language: "str | None") -> "str | None":
    """The checklist's own check, unless it cannot run or is destructive."""
    from .gate_safety import destructive_reason
    from .plan_step import unrunnable_gate_reason
    if not cmd:
        return None
    why = destructive_reason(cmd) or unrunnable_gate_reason(cmd)
    if why:
        log.warning("[Checklist] not using its check (%s): %s", why, cmd)
        return None
    return cmd


def eligible(task: str, new_project: bool, cfg, llm_client) -> bool:
    """Whether to ask for a checklist at all. The model can still decline."""
    from ..agents.planner import _classify_task_intent
    from .agent_loop import agent_loop_enabled
    if _disabled or not agent_loop_enabled(cfg, llm_client):
        return False
    return new_project or _classify_task_intent(task) in ("feature", "general")


def propose(task: str, llm_client, *, new_project: bool,
            language: "str | None",
            project_context: str = "", external_tools: str = "",
            tools=None, root: str = ".", snapshot: "str | None" = None,
            ) -> "tuple[list[PlanStep], dict] | None":
    """Ask for the checklist and turn it into steps, or None to plan as usual."""
    global _run
    from .agent_loop import _READ_ONLY_TOOLS, _platform_note
    state = "This is a new project." if new_project else "This is an existing project."
    known = ("" if new_project and not project_context
             else f"\n\nProject files:\n{project_context}")
    messages = [
        Message(role="system", content=SYSTEM),
        Message(role="user", content=(
            f"Task: {task}\n\n{state} Language: "
            f"{language or 'not given; choose what suits it best'}\n"
            f"{_platform_note()}{known}"
            + (f"\n\n{external_tools}" if external_tools else "") + "\n\n"
            + _ASK.format(extras=_EXTRAS_NEW if new_project
                          else _EXTRAS_FEATURE)
            + ("" if new_project else
               "\n\nRead the code this feature touches first, then reply."))),
    ]
    reading = [] if new_project or tools is None else [
        d for d in tools.definitions() if d.name in _READ_ONLY_TOOLS]
    text = ""
    for turn in range(READ_TURNS + 1):
        offered = reading if reading and turn < READ_TURNS else None
        reply = llm_client.chat(messages, tools=offered)
        messages.append(reply.to_message())
        if reply.has_tool_calls and offered:
            messages.extend(tools.execute_all(
                reply.tool_calls, allowed={d.name for d in offered}))
            continue
        text = (reply.text or "").strip()
        break
    if re.match(r"\W*SKIP\b", text):
        log.info("[Checklist] not used: %s", text[:200])
        return None
    found = parse(text)
    complaint = _complaint(text, found)
    if complaint:
        log.info("[Checklist] asking once more: %s", complaint)
        messages.append(Message(role="user", content=complaint))
        reply = llm_client.chat(messages, tools=None)
        again = (reply.text or "").strip()
        if parse(again) is not None:
            messages.append(reply.to_message())
            text, found = again, parse(again)
        else:
            messages.pop()
    if found is None:
        log.warning("[Checklist] the reply was not a usable checklist "
                    "(%d chars) — planning as usual", len(text))
        log.debug("[Checklist] the reply:\n%s", text)
        return None

    from ..snapshot import _candidates
    _run = _Run()
    _run.messages = messages
    _run.new_project = new_project
    _run.files_before = set(_candidates(root)[0])
    _run.snapshot = snapshot or ""
    if new_project and (found["language"] or language) == "python":
        _run.entry = found["entry"]
    total = len(found["stages"])
    check = _usable_check(_only_checks(found["check"], task), found["language"] or language)
    from .acceptance_seed import SEED_BASENAME, seed_state
    if re.fullmatch(r"(?:python3? -m )?pytest(?: -q)?", check or "") and (
            not os.path.exists(os.path.join(root, SEED_BASENAME))
            or seed_state(os.path.join(root, SEED_BASENAME)) is not None):
        # The generated contract is written there later, and is not the
        # project's own test.
        check += f" --ignore={SEED_BASENAME}"
    steps = []
    for i, items in enumerate(found["stages"]):
        wanted = "\n".join(f"  {n}. {found['features'][n]}" for n in items)
        label = "Build" if total == 1 else f"Build stage {i + 1} of {total}"
        steps.append(PlanStep(
            id=f"{i + 1}.1", step_type="CODE", index=i,
            description=f"{label}:\n{wanted}",
            depends_on=[f"{i}.1"] if i else [],
            verify_cmd=check,
            checklist={"spec": found["spec"], "items": items, "stage": i + 1,
                       "features": {str(n): found["features"][n]
                                    for n in items},
                       "stages": total, "new_project": new_project}))
    log.info("[Checklist] %d feature(s) in %d stage(s), check: %s\n%s",
             len(found["features"]), total, check, found["spec"])
    return steps, found


# ── The independent test, written while the build runs ───────────────────

# Sampled 2027-01-01 against three finished games: 3 of 12 tests written
# without this set a scenario up wrongly and failed correct code, 0 of 12 with
# it, at a similar number of assertions.
_SCENARIOS = """

HOW TO WRITE THE SCENARIOS
The specification is exact, so a wrong expected value in your test fails correct code. Prefer short scenarios: reach a state in as few steps as possible, and compare with values read from the object just before the step instead of positions you worked out yourself. Before answering, trace every scenario step by step against the specification, including which cells or items are occupied after each step, and drop a scenario you cannot trace with certainty. Never search or replay a whole session to reach a rare state."""


def start_contract(task: str, root: str, llm_client, language: str,
                   identity_task: "str | None") -> bool:
    """Write the acceptance test in the background. Python only.

    It goes to a separate folder, so the build cannot read it and shape the
    code to it. Other languages have a shipped contract, which costs nothing
    and is seeded the ordinary way.
    """
    from . import acceptance_seed as seed
    if _run is None or (language or "").lower() not in ("python", "py"):
        return False
    path = os.path.join(root, seed.SEED_BASENAME)
    state = seed.seed_state(path)
    if (_run.new_project and state is not None
            and seed._fingerprint(state[2]) == state[1]):
        # Ours, unedited, and written for an earlier checklist whose names
        # this build will not use.
        os.remove(path)
    if not seed._should_seed(identity_task or task, root, path):
        return True                      # what is there already stands
    _run.contract_dir = tempfile.mkdtemp(prefix="agentchanti-contract-")
    task += _SCENARIOS
    client = copy.copy(llm_client)       # it keeps per-call state

    def write() -> None:
        try:
            seed.seed_acceptance_tests(task, _run.contract_dir, client,
                                       language=language,
                                       identity_task=identity_task)
        except Exception as exc:         # never fail a run over this
            log.warning("[AcceptanceSeed] skipped (%s: %s) — this run has no "
                        "seeded independent evidence", type(exc).__name__, exc)

    _run.contract = threading.Thread(target=write, name="contract",
                                     daemon=True)
    _run.contract.start()
    return True


def _install_contract(root: str) -> "str | None":
    """Copy the finished test into the project; its name, or None."""
    from . import acceptance_seed as seed
    from .evidence import _digest
    if _run is None or _run.contract is None:
        return None
    _run.contract.join()
    _run.contract = None
    written = os.path.join(_run.contract_dir, seed.SEED_BASENAME)
    if not os.path.isfile(written):
        shutil.rmtree(_run.contract_dir, ignore_errors=True)
        return None
    target = os.path.join(root, seed.SEED_BASENAME)
    shutil.copyfile(written, target)
    shutil.rmtree(_run.contract_dir, ignore_errors=True)
    seed._remember_seed_bytes(target)
    _run.contract_digest = _digest(target) or ""
    return seed.SEED_BASENAME


def record_contract(pre_existing: dict, root: str, last: bool) -> None:
    """Count the test as evidence the build did not write.

    Also called when the build failed before installing it, so a recovered
    step is still judged by it. Not before the *last* stage, or a later one
    could read it.
    """
    from .acceptance_seed import SEED_BASENAME
    if _run is None or not last:
        return
    _install_contract(root)
    if _run.contract_digest:
        pre_existing[SEED_BASENAME] = _run.contract_digest
        _run.contract_digest = ""


def protect_tests(paths) -> None:
    """Test files that were here before the run; the build may not edit them."""
    if _run is not None:
        _run.protected = set(paths or ())


# ── Building ─────────────────────────────────────────────────────────────

def protected_tests() -> set:
    return set(_run.protected) if _run else set()


def _opening(plan_step, step_text: str, task: str, tools) -> list:
    """The conversation to build in.

    The first stage continues the one that wrote the checklist. Later stages,
    and a resumed run, start clean: carrying every earlier stage would resend
    the whole project on each turn.
    """
    from .agent_loop import _platform_note, _preload_listing
    info = plan_step.checklist
    items = ", ".join(str(n) for n in info["items"])
    only = ("" if info["stages"] == 1 else
            f" Build only this stage now, items {items}, and leave the rest "
            "for later stages. Leave the project working and its check passing.")
    check = (f"\nThis must exit 0 when you are done: {plan_step.verify_cmd}"
             if plan_step.verify_cmd else "")
    if info["stage"] == 1 and _run is not None and _run.messages:
        messages, _run.messages = _run.messages, []
        messages.append(Message(role="user", content=(
            "Agreed. Build it now, following the interface exactly."
            f"{only}\n\n{step_text}{check}")))
        return messages
    return [
        Message(role="system", content=SYSTEM),
        Message(role="user", content=(
            f"Task: {task}\n\n{_platform_note()}\n\nThe agreed checklist:\n"
            f"{info['spec']}\n\n{_preload_listing(tools)}\n\n"
            "Read the existing files you need, then build, following the "
            f"interface exactly.{only}\n\n{step_text}{check}")),
    ]


def run_build_step(llm_client, tools, plan_step, step_text: str, task: str,
                   executor, *, display=None, step_idx: int = 0,
                   root: str = ".") -> "tuple[bool, str]":
    """Build one stage, go back through its items, then check it.

    Returns the `(success, error)` pair every step handler returns. A failure
    goes to the ordinary recovery loop, which can also escalate.
    """
    from .agent_loop import (_TOKEN_LIMIT_REASONS, GATE_STALLED_MARKER,
                             _record_loop_run, _verify_call, verify_passed)
    from .uncollected_tests import ran_no_tests, written_tests
    from .acceptance_seed import SEED_BASENAME
    from .evidence import ran_some_tests
    from .gate_directory import in_project_folder
    info = plan_step.checklist
    tools.protect_acceptance_files(
        [SEED_BASENAME, *(_run.protected if _run else ())])
    messages = _opening(plan_step, step_text, task, tools)
    used: Counter = Counter()
    turns = 0

    def talk(limit: int, phase: str) -> str:
        """Run until the model stops calling tools; its last reply."""
        nonlocal turns
        for turn in range(1, limit + 1):
            turns += 1
            reply = llm_client.chat(messages, tools=tools.definitions())
            if reply.has_tool_calls:
                names = ", ".join(c.name for c in reply.tool_calls)
                used.update(c.name for c in reply.tool_calls)
                log.info("[Checklist] step %d %s turn %d/%d: %s",
                         step_idx + 1, phase, turn, limit, names)
                if display is not None:
                    display.step_info(step_idx, f"{phase} {turn}/{limit}: {names}")
                messages.append(reply.to_message())
                messages.extend(tools.execute_all(reply.tool_calls))
                continue
            if (reply.stop_reason or "").lower() in _TOKEN_LIMIT_REASONS:
                messages.append(Message(role="assistant", content=(
                    (reply.text or "")[:400] + "\n[... cut off]")))
                messages.append(Message(role="user", content=(
                    "Your reply was cut off before you called a tool, so "
                    "nothing was written. Call write_file with the file's "
                    "content, one large file per turn.")))
                continue
            messages.append(reply.to_message())
            return (reply.text or "").strip()
        log.warning("[Checklist] step %d: %s used all %d turns",
                    step_idx + 1, phase, limit)
        return ""

    def finish(outcome: str, ok: bool, detail: str) -> "tuple[bool, str]":
        _record_loop_run(step_idx, turns, used, outcome, False)
        return ok, detail

    def acted() -> bool:
        return bool(used["write_file"] or used["edit_file"]
                    or used["run_command"])

    talk(BUILD_TURNS, "Building")
    if not acted():
        # Measured 2027-01-02: one reply of 45 tokens with no tool call ended
        # a build, and recovery then passed its check with a dummy test.
        log.info("[Checklist] step %d: nothing was written, asking again",
                 step_idx + 1)
        messages.append(Message(role="user", content=(
            "Nothing has been built yet. Do not describe the work: build it "
            "now by calling write_file, starting with the core logic, and "
            "continue until every item is done.")))
        talk(BUILD_TURNS, "Building")
    if not acted():
        return finish("no-tools", False,
                      "The build wrote no files and ran no commands.")
    messages.append(Message(role="user", content=_REVIEW.format(
        items=", ".join(str(n) for n in info["items"]))))
    review = talk(REVIEW_TURNS, "Reviewing")
    log.info("[Checklist] step %d review:\n%s", step_idx + 1, review)
    # Measured 2027-01-02: a review said that sound was a placeholder and the
    # settings and restart were "not implemented", and the run finished.
    if not _names_an_item(review, info["items"]):
        log.info("[Checklist] step %d: that review names no item, asking "
                 "once more", step_idx + 1)
        agreed = info.get("features", {})
        messages.append(Message(role="user", content=_NO_REVIEW.format(
            items="\n".join(f"{n}. {agreed.get(str(n), '')}".rstrip()
                            for n in info["items"]))))
        review = talk(BUILD_TURNS // 2, "Reviewing")
        log.info("[Checklist] step %d review:\n%s", step_idx + 1, review)
        if not _names_an_item(review, info["items"]) and _run is not None:
            log.warning("[Checklist] step %d: no feature was confirmed",
                        step_idx + 1)
            _run.unfinished.update(
                {n: f"{agreed.get(str(n), 'Item')} (never confirmed)"
                 for n in info["items"]})
    left = _unfinished(review, info["items"])
    for _ in range(COMPLETE_ROUNDS):
        if not left:
            break
        log.info("[Checklist] step %d: %d item(s) not finished, sent back: %s",
                 step_idx + 1, len(left), sorted(left))
        messages.append(Message(role="user", content=_COMPLETE.format(
            items="\n".join(left.values()))))
        review = talk(BUILD_TURNS // 2, "Completing")
        log.info("[Checklist] step %d review:\n%s", step_idx + 1, review)
        if review:                       # cut short: still not confirmed
            left = _unfinished(review, left)
    if left:
        log.warning("[Checklist] step %d: still not finished: %s",
                    step_idx + 1, " | ".join(left.values()))
        if _run is not None:
            _run.unfinished.update(
                {n: info.get("features", {}).get(str(n), left[n])
                 for n in left})

    last = info["stage"] == info["stages"]
    check, contract = "", ""
    shown = ""
    for attempt in range(FIX_ROUNDS + 1):
        problems = []
        check = ""
        if plan_step.verify_cmd:
            plan_step.verify_cmd = in_project_folder(
                plan_step.verify_cmd, root)
            check = tools.execute_all(
                [_verify_call(plan_step.verify_cmd)])[0].content or ""
            check = _run_the_tests(plan_step, check, tools, root)
            if verify_passed(check):
                check = ""
            else:
                problems.append(f"The project's check fails.\n"
                                f"{plan_step.verify_cmd}\n{_tail(check)}"
                                f"{_NO_TESTS if ran_no_tests(check) else ''}")
        missing = (entry_problem(root, promised_entry())
                   if last and promised_entry() else "")
        if missing:
            problems.append(
                f"{missing} Write it so that a user who runs it reaches every "
                "feature. If that name cannot be used, put the entry file "
                "beside it under another name, say so in the README, and make "
                "sure it really starts the program.")
            promised = find_started(root)
            if promised and os.path.isfile(
                    os.path.join(root, promised_entry())):
                # Measured 2027-01-02: `snake_game.py` held one import, the
                # game was in `game_core/core.py`, and the run said success.
                problems[-1] = (
                    f"{missing} `{promised}` does start the program, but the "
                    f"user was told to run `{promised_entry()}`. Make that "
                    "file start the same program.")
            elif promised and _run is not None:
                _run.entry = promised    # it is there, under another name
                problems.pop()
                missing = ""
        if last and promised_entry() and not missing:
            # Here rather than only at the end: the model that wrote it still
            # has the whole build in front of it.
            from .smoke_test import launch_problem
            broken = launch_problem(executor, root, promised_entry())
            if broken:
                problems.append(f"{broken}\nFix it so that it starts and "
                                "stays usable, without removing a feature.")
        contract = _contract_problem(executor, root) if last else ""
        if contract:
            problems.append(
                f"{SEED_BASENAME} was written separately, from the checklist, "
                "and is read-only for you. It fails. Fix the project where "
                "this shows a real problem; if the test itself is wrong, say "
                f"so and leave the project as it is.\n{_tail(contract)}")
        # Without timings, which differ between two identical failures.
        now = re.sub(r"\d+(\.\d+)?\s?m?s\b", "", "\n\n".join(problems))
        if not problems or attempt == FIX_ROUNDS or now == shown:
            break                        # unchanged: asking again won't help
        shown = now
        log.debug("[Checklist] step %d problems:\n%s", step_idx + 1,
                  "\n\n".join(problems))
        log.info("[Checklist] step %d: %d problem(s), fix round %d/%d",
                 step_idx + 1, len(problems), attempt + 1, FIX_ROUNDS)
        messages.append(Message(role="user", content="\n\n".join(problems)))
        talk(FIX_TURNS, "Fixing")
    if _run is not None:
        # Or it also ran the generated contract, which may not fail a build.
        _run.silent_check = (plan_step.verify_cmd if check and (
            not ran_some_tests(check)
            or SEED_BASENAME[:-3] in check) else "")
    if check and ran_no_tests(check) and written_tests(root):
        return finish("gate-stalled", False, (
            f"{GATE_STALLED_MARKER} the build's check finds none of the tests "
            f"that are there, so it says nothing about the build:\n"
            f"{plan_step.verify_cmd}\n{_tail(check)}"))
    if check:
        return finish("verify-failed", False, (
            f"The build's check still fails:\n{plan_step.verify_cmd}\n"
            f"{_tail(check)}{_NO_TESTS if ran_no_tests(check) else ''}"))
    if contract:
        # A test this run generated cannot convict the code by itself. The
        # evidence check reports it at the end, as for any seeded contract.
        log.warning("[Checklist] step %d: the generated acceptance test "
                    "still fails", step_idx + 1)
    if plan_step.verify_cmd:
        setattr(plan_step, "_verified_gate_cmd", plan_step.verify_cmd)
    return finish("verified" if plan_step.verify_cmd else "done", True, "")


_NO_TESTS = (
    "\nIf the project has no tests yet, write them now for its core logic, "
    "where this command finds them. Do not move or copy "
    "test_acceptance_contract.py to satisfy it.")


def _run_the_tests(plan_step, result: str, tools, root: str) -> str:
    """*result*, or that of a check which runs the project's own tests.

    Asked when a failed check ran none of them, or also collected the
    generated contract, which may not fail a build. Adopted even when it
    fails: that says more than a check that ran nothing.
    """
    from .acceptance_seed import SEED_BASENAME
    from .agent_loop import _verify_call, verify_passed
    from .evidence import ran_some_tests
    from .gate_integrity import record_gate_repair
    from .uncollected_tests import (collecting_commands, ran_no_tests,
                                    written_tests)
    # A hanging suite hangs under another command too. Measured 2027-01-02:
    # two fix rounds ran one three times each, 120 seconds a time.
    if verify_passed(result) or "Command timed out after" in result or (
            ran_some_tests(result) and not ran_no_tests(result)
            and SEED_BASENAME[:-3] not in result):
        return result
    for reason, cmd in collecting_commands(
            plan_step.verify_cmd, written_tests(root), root):
        other = tools.execute_all([_verify_call(cmd)])[0].content or ""
        if ran_some_tests(other) and not ran_no_tests(other):
            record_gate_repair(plan_step.verify_cmd, cmd, reason)
            plan_step.verify_cmd = cmd
            return other
    return result


def _tail(text: str, limit: int = 2500) -> str:
    """The end of *text*, where test runners put the failure."""
    text = text or ""
    return text if len(text) <= limit else "...\n" + text[-limit:]


def _contract_problem(executor, root: str) -> str:
    """Output of the generated test when it fails, else an empty string."""
    from .acceptance_seed import SEED_BASENAME, _run_contract, seed_state
    _install_contract(root)
    path = os.path.join(root, SEED_BASENAME)
    if not (os.path.isfile(path) and seed_state(path) is not None):
        return ""
    ok, output = _run_contract(executor, root)[:2]
    return "" if ok else (output or "it failed without output")


# ── Starting again with the planner ──────────────────────────────────────

def remember(path: str) -> None:
    """Undo what the run adds to *path* too, if its build is set aside.

    Notes about a build that is gone made the planner treat its files as
    existing, and once answer that the task was already done.
    """
    if _run is not None:
        try:
            with open(path, "rb") as fh:
                _run.memory[path] = fh.read()
        except OSError:
            _run.memory[path] = None


def only_unverified() -> None:
    """The run fails for want of independent evidence and nothing else."""
    if _run is not None:
        _run.only_unverified = True


def should_fall_back() -> bool:
    """Whether a failed run should be repeated with the ordinary planner."""
    from ..llm.base import out_of_credit_notice
    if (_run is None or out_of_credit_notice()
            or not (_run.snapshot or not _run.files_before)):
        return False
    if _run.keep:
        log.warning("[Checklist] keeping the build: %s", _run.keep)
        return False
    if _run.only_unverified:
        log.warning("[Checklist] keeping the build: it passed its own "
                    "checks, and only independent evidence is missing")
        return False
    if _run.silent_check and _says_nothing(_run.silent_check):
        log.warning("[Checklist] keeping the build: its check ran none of its "
                    "own tests, or they pass, so nothing showed the build to be wrong. It is NOT "
                    "verified. Check: %s", _run.silent_check)
        return False
    return True


def _says_nothing(cmd: str) -> bool:
    """Whether *cmd* finds no tests, or never gets to tests that pass.

    Asked again, because recovery may have fixed the check or the tests.
    """
    from ..agent_tools import _no_tests_collected
    from ..executor import Executor
    from .acceptance_seed import SEED_BASENAME
    from .evidence import ran_some_tests
    from .uncollected_tests import collecting_commands, written_tests
    executor = Executor()
    _, output = executor.run_command(cmd, timeout=180)
    if _no_tests_collected(cmd, executor.last_exit_code, output):
        return True
    if ran_some_tests(output) and SEED_BASENAME[:-3] not in output:
        return False
    for _, other in collecting_commands("python -m unittest",
                                        written_tests(".")):
        ok, output = executor.run_command(other, timeout=180)
        if ok and ran_some_tests(output):
            return True
    return False


def set_aside_notice() -> str:
    """Where an earlier build went, for the end of the run, or ""."""
    if not _set_aside_at:
        return ""
    return ("An earlier build of this task did not pass its checks and was "
            f"replaced by this one. It is kept in {_set_aside_at}")


def set_aside(root: str = ".") -> bool:
    """Put the project back as it was, keeping what was built elsewhere.

    Moved rather than deleted: the build may be mostly right, and a file the
    user saved during the run would otherwise be lost with it.
    """
    global _run, _disabled, _set_aside_at
    from ..snapshot import _candidates, project_data_dir, restore_snapshot
    if _run is None:
        return False
    before, snapshot, memory = _run.files_before, _run.snapshot, _run.memory
    _run, _disabled = None, True
    created = [f for f in _candidates(root)[0] if f not in before]
    dest = os.path.join(project_data_dir(root), "set-aside",
                        time.strftime("%Y%m%d_%H%M%S"))
    try:
        for rel in created:
            target = os.path.join(dest, rel)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            shutil.move(os.path.join(root, rel), target)
        for path, content in memory.items():
            if content is not None:
                with open(path, "wb") as fh:
                    fh.write(content)
            elif os.path.exists(path):
                os.remove(path)
        if before:
            ok, detail = restore_snapshot(root, snapshot)
            if not ok:
                log.error("[Checklist] could not restore the project: %s",
                          detail)
                return False
    except OSError as exc:
        log.error("[Checklist] could not undo the build (%s)", exc)
        return False
    if created:
        _set_aside_at = dest
    log.warning("[Checklist] the build did not pass its checks. Its %d "
                "file(s) were moved to %s, and the task starts again with a "
                "step-by-step plan", len(created), dest)
    return True
