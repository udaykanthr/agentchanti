"""One more go for a step that passed its own check by breaking another.

A step is only ever told about its own `verify:`. When its edit turns an
earlier step's check red, the wave is rolled back and the run ends, though
the model never learned what it broke. Measured 2026-12-30, django-webapp:
a view had to redirect to `/dashboard/`, the model changed
`LOGIN_REDIRECT_URL` to get there, and an earlier step had pinned that
setting. Redirecting in the view satisfied both.

The step is retried once, shown the check it broke. It has to pass that
check AND its own, so undoing its work is not a way out, and the caller then
re-runs every recorded check. Nothing is set aside here: a retry that does
not end with all of them green leaves the ordinary rollback in charge.
"""
from __future__ import annotations

import hashlib
import logging
import os
from typing import Callable, Dict, List, Optional

from .workaround_files import _TEST_CONFIG_RE, _TEST_PATH_RE, project_files

_logger = logging.getLogger(__name__)


def _own_gate(plan_step, gates: Dict[str, str]) -> Optional[str]:
    """The recorded check that holds *plan_step* to its work, if any."""
    from .gate_integrity import effective_gate
    for cmd in (getattr(plan_step, "_verified_gate_cmd", None),
                getattr(plan_step, "verify_cmd", None)):
        if cmd and effective_gate(cmd) in gates:
            return effective_gate(cmd)
    # Recorded in another form (a `cd` prefix): the ledger keeps the step id.
    step_id = getattr(plan_step, "id", "") or ""
    return next((c for c, label in gates.items()
                 if step_id and label == step_id), None)


def _test_digests(root: str) -> Optional[Dict[str, str]]:
    """Digest of every test and test-config file, or None if git cannot say."""
    names = project_files(root)
    if names is None:
        return None
    found = {}
    for rel in names:
        if not (_TEST_PATH_RE.search(rel) or _TEST_CONFIG_RE.search(rel)):
            continue
        try:
            with open(os.path.join(root, rel), "rb") as fh:
                found[rel] = hashlib.sha256(fh.read()).hexdigest()
        except OSError:
            continue
    return found


def _error_text(regressions, own: List[str]) -> str:
    parts = ["Your work on this step passed its own check, but it broke "
             "check(s) that an earlier step had already passed:"]
    for cmd, label, out in regressions:
        parts.append(f"Step {label or '?'}: `{cmd}`\nOutput:\n"
                     f"{(out or '(no output)').strip()}")
    parts.append(
        "Make those pass again WITHOUT losing this step's work: all of these "
        "must hold together. Usually that means keeping what the earlier step "
        "set up and meeting this step's requirement another way.\n"
        "This step's own check(s):\n" + "\n".join(f"`{c}`" for c in own))
    parts.append("Do not edit existing tests or test configuration; a retry "
                 "that does is discarded.")
    return "\n\n".join(parts)


def retry_wave(regressions, *, plan_steps, step_texts: List[str],
               ledger, root: str, llm_client, tools, task: str,
               language: Optional[str], max_turns: int) -> bool:
    """Run the retry. True when its result is worth re-checking.

    *plan_steps* and *step_texts* are the steps of the wave that has just
    run. False means nothing changed the verdict, so the caller rolls back.
    """
    from .agent_loop import run_recovery_loop

    gates = ledger.gates()
    red = [cmd for cmd, _label, _out in regressions]
    own: List[str] = []
    for ps in plan_steps:
        gate = _own_gate(ps, gates)
        if gate is None:
            # Without one, undoing the step's work would read as a repair.
            _logger.info("[GateRetry] step %s has no recorded check of its "
                         "own — not retrying", getattr(ps, "id", "?") or "?")
            return False
        if gate not in own:
            own.append(gate)
    if not own:
        return False

    before = _test_digests(root)
    if before is None:
        return False
    targets = {t for ps in plan_steps
               for t in (getattr(ps, "target_files", None) or ())}
    ids = ", ".join(getattr(ps, "id", "") or "?" for ps in plan_steps)
    _logger.warning(
        "[GateRetry] step(s) %s broke %d earlier check(s) — one retry, held "
        "to those and to their own", ids, len(red))
    try:
        ok, info = run_recovery_loop(
            llm_client, tools, "\n\n".join(step_texts), task,
            _error_text(regressions, own),
            step_idx=getattr(plan_steps[0], "index", 0) or 0,
            language=language, max_turns=max_turns,
            verify_cmd=red[0],
            also_verify=[c for c in red[1:] + own if c != red[0]],
            required_files=targets)
    except Exception as exc:        # a retry must never cost the rollback
        _logger.warning("[GateRetry] retry raised %s: %s",
                        type(exc).__name__, exc)
        return False
    if not ok:
        _logger.warning("[GateRetry] retry failed: %s", (info or "")[:300])
        return False

    after = _test_digests(root)
    changed = [p for p, d in before.items() if (after or {}).get(p) != d]
    if changed:
        _logger.warning("[GateRetry] the retry changed %s — discarding it",
                        ", ".join(sorted(changed)))
        return False
    return True


def make_retry(**kwargs) -> Callable[[list], bool]:
    return lambda regressions: retry_wave(regressions, **kwargs)
