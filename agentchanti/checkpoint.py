"""
Checkpoint & resume — saves and restores pipeline state so interrupted
runs can pick up where they left off.
"""

import json
import os

DEFAULT_CHECKPOINT_FILE = ".agentchanti_checkpoint.json"


def save_checkpoint(filepath: str, task: str, steps: list[str],
                    completed_step: int, file_memory_dict: dict[str, str],
                    step_results: dict[int, str], language: str,
                    display_state: dict | None = None,
                    dependencies: dict[int, set[int]] | None = None,
                    plan_steps: list | None = None,
                    project_context=None,
                    raw_task: str | None = None) -> None:
    """Persist current pipeline state to *filepath* as JSON.

    *plan_steps*, if provided, should be a list of PlanStep objects (or
    anything with a ``.to_dict()`` method).  They are serialised so that
    on resume the full structured metadata (step_type, target_files,
    exports, imports_from, command, status) is preserved.

    *project_context*, if provided, should be a ProjectContext object
    (or anything with a ``.to_dict()`` method) so that the analysis
    phase can be skipped on resume.

    *raw_task* is what the user typed. *task* has the plan's own analysis
    added, so it cannot say whether a later request is the same one.
    """
    state = {
        "task": task,
        "steps": steps,
        "completed_step": completed_step,
        "file_memory": file_memory_dict,
        "step_results": {str(k): v for k, v in step_results.items()},
        "language": language,
    }
    if raw_task is not None:
        state["raw_task"] = raw_task
    if dependencies is not None:
        state["dependencies"] = {str(k): list(v) for k, v in dependencies.items()}
    if display_state is not None:
        state["display_state"] = display_state
    if plan_steps is not None:
        state["plan_steps"] = [s.to_dict() for s in plan_steps]
    if project_context is not None and hasattr(project_context, "to_dict"):
        state["project_context"] = project_context.to_dict()
    tmp = filepath + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    # Atomic-ish rename (Windows: replaces if exists on Python 3.3+)
    if os.path.exists(filepath):
        os.remove(filepath)
    os.rename(tmp, filepath)


def load_checkpoint(filepath: str) -> dict | None:
    """Load checkpoint state from *filepath*.

    Returns the state dict, or ``None`` if the file is missing or invalid.

    If the checkpoint contains ``plan_steps`` (list of PlanStep dicts),
    they are left as raw dicts — the caller should reconstruct PlanStep
    objects via ``PlanStep.from_dict()``.
    """
    if not os.path.isfile(filepath):
        return None
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            state = json.load(f)
        # Validate required keys
        required = {"task", "steps", "completed_step", "file_memory",
                     "step_results", "language"}
        if not required.issubset(state.keys()):
            return None
        # Convert step_results keys back to int
        state["step_results"] = {int(k): v for k, v in state["step_results"].items()}
        return state
    except (json.JSONDecodeError, OSError, ValueError):
        return None


def clear_checkpoint(filepath: str) -> None:
    """Remove the checkpoint file after a successful run."""
    try:
        if os.path.isfile(filepath):
            os.remove(filepath)
    except OSError:
        pass


def same_request(state: dict, task: str | None) -> bool:
    """Whether *state* was saved by a run of this request.

    True when it cannot be told: no task given, or an older checkpoint.
    """
    saved = state.get("raw_task")
    if not (saved and task):
        return True
    return " ".join(saved.split()) == " ".join(task.split())


def _on_disk(rel: str) -> str | None:
    try:
        with open(rel, encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except OSError:
        return None


def refresh_files(files: dict[str, str]) -> dict[str, str]:
    """The saved files as they are on disk now, without any since removed."""
    now = {rel: _on_disk(rel) for rel in files}
    return {rel: text for rel, text in now.items() if text is not None}


def first_undone_step(plan_steps: list, start_from: int,
                      saved_files: dict[str, str], gate_passes) -> int:
    """The step to resume at, at most *start_from*.

    "Completed" was true of the files as they were then. Measured 2027-01-01:
    a failed run was undone with `--restore` and the request typed again. The
    resume skipped the step that changes the colour, every test passed over
    the original file, and the run reported success having changed nothing.

    A step is redone when a file it wrote is gone, or has changed since and
    its check (`gate_passes(cmd)`) no longer passes. An edit that keeps the
    check green is the user's own and is left alone.
    """
    from .paths import norm_rel_path
    saved = {norm_rel_path(k): v for k, v in (saved_files or {}).items()}
    for step in sorted(plan_steps or (), key=lambda s: s.index):
        if not 0 <= step.index < start_from:
            continue
        # A target never saved was never written, so it proves nothing.
        written = [t for t in map(norm_rel_path, step.target_files or ())
                   if t in saved]
        now = {t: _on_disk(t) for t in written}
        if any(text is None for text in now.values()):
            return step.index
        if (step.verify_cmd
                and any(now[t].splitlines() != saved[t].splitlines() for t in written)
                and not gate_passes(step.verify_cmd)):
            return step.index
    return start_from
