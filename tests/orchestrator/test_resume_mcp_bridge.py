"""A resumed run must reach its first step.

Measured 2026-11-22: after a config change the user re-ran a task that had
a checkpoint. The run auto-resumed, built its waves, and died with

    UnboundLocalError: cannot access local variable '_mcp'

at the external-state capture, before a single step ran. `_mcp` was
assigned only on the fresh-planning path (beside `pre_analyze`), which a
resume skips. The console showed nothing — the live display had the
terminal — so the run looked like it had exited silently.

Read from the source, as the other wiring tests here do: the defect is an
assignment missing on one path, and no behavioural test of a function can
see a call that was never made.
"""

import ast
import inspect

from agentchanti.orchestrator import cli


def _main_impl_body():
    tree = ast.parse(inspect.getsource(cli._main_impl))
    return tree.body[0].body


def _is_mcp_capture(stmt):
    return (isinstance(stmt, ast.If)
            and isinstance(stmt.test, ast.Compare)
            and isinstance(stmt.test.left, ast.Name)
            and stmt.test.left.id == "_mcp")


def _assigns_mcp(stmt):
    return (isinstance(stmt, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "_mcp"
                    for t in stmt.targets))


def test_the_capture_reads_a_bridge_assigned_on_every_path():
    body = _main_impl_body()
    capture = [i for i, s in enumerate(body) if _is_mcp_capture(s)]
    assert capture, "external-state capture on `_mcp` not found"
    # Assigned at the TOP LEVEL of the function before the capture — not
    # inside a branch, which is what let the resume path skip it.
    assert any(_assigns_mcp(s) for s in body[:capture[0]]), (
        "`_mcp` is read by the external-state capture but is not assigned "
        "unconditionally before it; a --resume run would crash there")


def test_the_capture_uses_the_bridge_the_run_already_started():
    """Not a second start: both paths have called `attach_to` by then, and
    `test_mcp_bridge` pins a single `ensure_started` call site."""
    body = _main_impl_body()
    capture = next(i for i, s in enumerate(body) if _is_mcp_capture(s))
    assign = next(s for s in reversed(body[:capture]) if _assigns_mcp(s))
    call = assign.value
    assert isinstance(call, ast.Call)
    assert ast.unparse(call.func).endswith("active_bridge")


def test_both_paths_attach_the_bridge_before_the_capture():
    """`active_bridge()` is only right if every path started it first."""
    src = inspect.getsource(cli._main_impl)
    capture = src.index("_mcp = _mcp_bridge.active_bridge()")
    attaches = [i for i in range(len(src))
                if src.startswith("_mcp_bridge.attach_to(memory, cfg)", i)]
    assert len(attaches) >= 2, "resume and fresh paths each attach the bridge"
    assert all(i < capture for i in attaches)


def test_active_bridge_is_none_without_servers(monkeypatch):
    from agentchanti import mcp_bridge
    monkeypatch.setattr(mcp_bridge, "_ACTIVE", None)
    assert mcp_bridge.active_bridge() is None
