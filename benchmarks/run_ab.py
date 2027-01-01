"""A/B benchmark harness: agent_loop on/off × plan_mode content/intent.

Runs each benchmark task through the full agentchanti CLI once per mode
combination in isolated work directories, then measures:

  ground truth   — do the task's success_cmds pass? (primary metric)
  pipeline claim — did the pipeline report success?
  tokens         — total LLM tokens (parsed from the run log)
  wall time      — end-to-end seconds
  loop stats     — [AgentLoop] session line from the log, when present

Usage (from the repo root):
  python benchmarks/run_ab.py --config path/to/.agentchanti.yaml
  python benchmarks/run_ab.py --config cfg.yaml --tasks bugfix,cmd-recovery
  python benchmarks/run_ab.py --config cfg.yaml --modes on --truststore

  # The Phase-4 decision run — intent vs content planning, loop on:
  python benchmarks/run_ab.py --config cfg.yaml --modes on \\
      --plan-modes content,intent --truststore

The config file supplies provider/model/API keys; the harness overrides
only the agent_loop / plan_mode flags. Results are written to
benchmarks/results/ab_<timestamp>.json and printed as a table.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from benchmarks.tasks import TASKS  # noqa: E402

# Default wall-clock cap for one run. A task may raise it with its own
# `timeout_s`, because one number cannot serve a 60-second bugfix and a
# twenty-step Django build at once.
#
# Measured 2026-09-16: `django-webapp` completed in 575.9s against this
# 600s cap — a 4% margin — and then produced NO verdict in three of the
# next four attempts. Two died in planning having written no file at all;
# one wrote a complete application and was killed mid-flight. A cap that
# tight is not measuring the pipeline, it is measuring the API's latency
# that afternoon, and three of the five defects fixed in 0.8.4 went
# without live confirmation because this task could not finish.
RUN_TIMEOUT_S = 600


def _timeout_for(task: dict) -> int:
    return int(task.get("timeout_s") or RUN_TIMEOUT_S)

_TOKENS_RE = re.compile(r"Total tokens:\s*([\d,]+)")
_LOOP_STATS_RE = re.compile(r"\[AgentLoop\] session: (.+)")
_FAILED_RE = re.compile(r"Pipeline failed")
_FINISHED_RE = re.compile(r"Finished\. Total tokens")
# orchestrator/evidence.py: "Evidence: independent (kind) — detail".
# The claim column alone was misleading — two runs showed claim=True
# for artifacts that failed every behavioural probe, because the only
# thing that had agreed with them was a suite they wrote themselves.
_EVIDENCE_RE = re.compile(r"Evidence: (independent|self-authored) \((\S+)\)")

# The final summary line, emitted on BOTH the success and failure paths:
#   Total tokens: N (sent=S [cached=C (P%), full-price=F], recv=R)
# The bracketed cache detail is absent when nothing was cached, so it is
# optional here and `cached` reports 0 rather than None in that case.
_SENT_RE = re.compile(r"Total tokens:\s*[\d,]+\s*\(sent=([\d,]+)")
_CACHED_RE = re.compile(r"cached=([\d,]+)\s*\(\d+%\)")
_FULL_PRICE_RE = re.compile(r"full-price=([\d,]+)")
_RECV_RE = re.compile(r"recv=([\d,]+)")


def _last_int(pattern: re.Pattern, log_text: str) -> int | None:
    matches = pattern.findall(log_text)
    if not matches:
        return None
    return int(matches[-1].replace(",", ""))


def parse_total_tokens(log_text: str) -> int | None:
    """Last 'Total tokens: N' in the log (final summary line)."""
    return _last_int(_TOKENS_RE, log_text)


def parse_token_breakdown(log_text: str) -> dict:
    """Sent / cached / full-price / received split from the summary line.

    Totals alone hide the thing that actually moves cost: a run can send
    far more tokens than another and still be cheaper if the prompt cache
    absorbed them. Cached tokens bill at a discount, so `full_price` is
    the number to compare across runs, and `recv` (completion) is billed
    highest of all — a reasoning burn shows up there and nowhere else.
    """
    sent = _last_int(_SENT_RE, log_text)
    cached = _last_int(_CACHED_RE, log_text)
    full_price = _last_int(_FULL_PRICE_RE, log_text)
    if sent is not None and cached is None:
        # No bracketed detail => the run had no cache hits at all.
        cached, full_price = 0, sent
    pct = (cached * 100 // sent) if sent else None
    return {
        "sent": sent,
        "cached": cached,
        "cached_pct": pct,
        "full_price": full_price,
        "recv": _last_int(_RECV_RE, log_text),
    }


def parse_pipeline_claim(log_text: str) -> bool | None:
    """True/False for the pipeline's own verdict, None if undetermined."""
    if _FAILED_RE.search(log_text):
        return False
    if _FINISHED_RE.search(log_text):
        return True
    return None


def parse_evidence(log_text: str) -> str | None:
    """"indep:<kind>" / "self:<kind>" for the run's evidence provenance."""
    m = _EVIDENCE_RE.search(log_text)
    if not m:
        return None
    return ("indep" if m.group(1) == "independent" else "self") + ":" + m.group(2)


def parse_loop_stats(log_text: str) -> str | None:
    m = _LOOP_STATS_RE.search(log_text)
    return m.group(1) if m else None


def parse_model_spec(spec: str) -> tuple[str, str]:
    """``provider:model`` -> ``(provider, model)``, splitting ONCE.

    Ollama tags carry their own colon (`glm-5.3:cloud`,
    `gpt-oss:120b-cloud`), so a greedy split would hand the provider a
    model named `glm-5.3` and silently benchmark something that does not
    exist. Only the first colon separates.
    """
    provider, _, model = spec.partition(":")
    provider, model = provider.strip(), model.strip()
    if not provider or not model:
        raise ValueError(
            f"--models entry {spec!r} is not 'provider:model' "
            "(e.g. openai:gpt-5.6-terra, ollama:glm-5.3:cloud)")
    return provider, model


def _build_config(base_config: str, agent_loop: bool,
                  plan_mode: str | None = None,
                  model_spec: str | None = None) -> str:
    """Base yaml with harness overrides applied.

    Loaded and re-dumped rather than line-filtered, because the model
    axis has to reach `models.escalation`, which is nested — and a
    nested key is exactly what appending a top-level line cannot touch.
    Comments and key order are lost, which costs nothing: the file is
    written into a throwaway workdir and never read by a person.
    """
    cfg = yaml.safe_load(base_config) or {}
    cfg["agent_loop"] = bool(agent_loop)
    cfg["agent_loop_max_turns"] = 8
    if plan_mode:
        cfg["plan_mode"] = plan_mode

    if model_spec:
        provider, model = parse_model_spec(model_spec)
        cfg["provider"] = provider
        cfg["model"] = model
        # The escalation model moves WITH the arm, deliberately. Left
        # pointing at the config's own model, every arm that reaches
        # `_run_diagnosis_loop`'s third attempt would finish its hardest
        # step on one shared strong model, and the column would be
        # measuring that model rather than the arm's. The run would
        # still "pass"; it just would not be the comparison asked for.
        models = dict(cfg.get("models") or {})
        models["escalation"] = model
        models["escalation_provider"] = provider
        cfg["models"] = models
        # Embeddings are the KB's, not the agent's, and are held
        # constant across arms for the same single-variable reason.

    return yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)


# Clears VERIFY_X509_STRICT on urllib3's SSL contexts. Python 3.13-era
# strictness rejects the TLS-interception root on this class of machine
# ("Basic Constraints of CA cert not marked critical") even when the CA
# bundle contains it — Windows' own verifier (and truststore) tolerate
# the same cert. Patching both binding sites: urllib3.connection
# from-imports the factory at import time.
_LAX_TLS_SNIPPET = """\
import ssl as _ssl
try:
    import urllib3.util.ssl_ as _u1
    import urllib3.connection as _u2
    _orig_cuc = _u1.create_urllib3_context
    def _lax_cuc(*a, **k):
        _c = _orig_cuc(*a, **k)
        try:
            _c.verify_flags &= ~_ssl.VERIFY_X509_STRICT
        except Exception:
            pass
        return _c
    _u1.create_urllib3_context = _lax_cuc
    if getattr(_u2, 'create_urllib3_context', None) is _orig_cuc:
        _u2.create_urllib3_context = _lax_cuc
except Exception:
    pass
"""


def _bootstrap_code(task_text: str, use_truststore: bool,
                    lax_tls: bool = False) -> str:
    ts = ("import truststore; truststore.inject_into_ssl()\n"
          if use_truststore else "")
    lax = _LAX_TLS_SNIPPET if lax_tls else ""
    return (
        f"import sys\nsys.path.insert(0, {str(REPO_ROOT)!r})\n{ts}{lax}"
        f"sys.argv = ['agentchanti', {task_text!r}, '--auto', '--no-report']\n"
        f"from agentchanti.orchestrator.cli import main\nmain()"
    )


def _build_ca_bundle() -> str | None:
    """Combined certifi + Windows system-store CA bundle for child runs.

    Replaces ``truststore.inject_into_ssl()`` in the child process: the
    injected verification hooks race under concurrent SSL from worker
    threads (KB embedder + main-thread LLM call) and intermittently
    hard-abort the whole process with 0xC0000409 — observed as 4-6s
    "failures" with empty output. A plain CA file handed to `requests`
    via REQUESTS_CA_BUNDLE trusts the same interception certs with no
    native hooks in the verification path. Returns the bundle path, or
    None to fall back to injection.
    """
    try:
        import ssl

        import certifi
        parts = [Path(certifi.where()).read_text(encoding="utf-8",
                                                 errors="replace")]
        if sys.platform == "win32":
            for store in ("ROOT", "CA"):
                for cert, enc, _trust in ssl.enum_certificates(store):
                    if enc == "x509_asn":
                        parts.append(ssl.DER_cert_to_PEM_cert(cert))
        out = REPO_ROOT / "benchmarks" / "results" / "ca_bundle.pem"
        out.parent.mkdir(parents=True, exist_ok=True)
        text = "\n".join(parts)
        # Runs started together share this file. Rewriting it while another
        # one reads it gives that run a broken certificate.
        fresh = out.with_name(f"{out.name}.{os.getpid()}")
        fresh.write_text(text, encoding="utf-8")
        try:
            os.replace(fresh, out)
        except OSError:             # open in another run, so it is usable
            fresh.unlink()
        return str(out)
    except Exception as exc:  # pragma: no cover - environment dependent
        print(f"  (CA bundle build failed: {exc} — falling back to "
              f"truststore injection)", flush=True)
        return None


def _read_run_log(workdir: Path) -> str:
    log_dir = workdir / ".agentchanti" / "logs"
    if not log_dir.is_dir():
        return ""
    logs = sorted(log_dir.glob("agent_*.log"))
    return "\n".join(p.read_text(encoding="utf-8", errors="replace")
                     for p in logs)


def _seed_workdir(workdir: Path, task: dict, config_text: str) -> None:
    """(Re)create a pristine workdir: task seed files + harness config.

    Called again before each crash retry — a crashed attempt leaves a
    partially built project behind, and retrying on top of it produces
    resume-flavoured results whose tokens/loop stats measure only the
    finishing attempt (observed: an 'intent PASS' at 25k tokens that
    was really attempt 3 completing attempts 1-2's leftovers).
    """
    shutil.rmtree(workdir, ignore_errors=True)
    workdir.mkdir(parents=True, exist_ok=True)
    for rel, content in task["files"].items():
        dest = workdir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
    (workdir / ".agentchanti.yaml").write_text(config_text, encoding="utf-8")


# Suffix for a pipeline-seeded contract set aside while ground truth runs.
_HIDDEN_SUFFIX = ".hidden-by-harness"


def _hide_seeded_contracts(workdir: Path) -> list[tuple[Path, Path]]:
    """Set aside every root file the PIPELINE seeded, for ground truth.

    Ground truth is the external probes plus the agent's own tests. A
    contract the pipeline wrote is neither, and root-level discovery
    collects it anyway: `python -m unittest -v` imports
    `test_acceptance_contract.py`, and vitest's default include matches
    `acceptance.contract.test.mjs`. Measured 2026-12-28, snake-strict on
    glm-5.3: all six probes passed and the row read FAIL, because the
    seeded contract drove the snake straight for 4 s on a 20-wide grid at
    0.12 s a tile and asserted it was still alive. The pipeline had
    correctly refused to let that contract convict; the harness let it.

    Decided by the seed header, never by name, so a test file the agent
    happened to call the same thing is still judged.
    """
    from agentchanti.orchestrator.acceptance_seed import seed_state
    hidden: list[tuple[Path, Path]] = []
    for path in sorted(workdir.iterdir()):
        if not path.is_file() or seed_state(str(path)) is None:
            continue
        aside = path.with_name(path.name + _HIDDEN_SUFFIX)
        try:
            path.rename(aside)
        except OSError:
            continue
        hidden.append((path, aside))
    return hidden


def _restore_hidden(hidden: list[tuple[Path, Path]]) -> None:
    for original, aside in hidden:
        try:
            aside.rename(original)
        except OSError as exc:
            print(f"  WARNING: could not restore {original.name}: {exc}",
                  flush=True)


def run_one(task: dict, agent_loop: bool, base_config: str,
            use_truststore: bool, keep_workdirs: bool,
            plan_mode: str | None = None,
            ca_bundle: str | None = None,
            model_spec: str | None = None) -> dict:
    mode = "on" if agent_loop else "off"
    model_slug = (re.sub(r"[^A-Za-z0-9.-]+", "-", model_spec)
                  if model_spec else "")
    label = (mode
             + (f"-{plan_mode}" if plan_mode else "")
             + (f"-{model_slug}" if model_slug else ""))
    workdir = Path(tempfile.mkdtemp(
        prefix=f"ab_{task['id']}_{label}_"))
    config_text = _build_config(base_config, agent_loop, plan_mode,
                                model_spec)
    _seed_workdir(workdir, task, config_text)

    print(f"  [{task['id']} / loop={mode}"
          f"{f' / plan={plan_mode}' if plan_mode else ''}"
          f"{f' / model={model_spec}' if model_spec else ''}] "
          f"running in {workdir} ...",
          flush=True)
    started = time.monotonic()
    timed_out = False
    crash_retries = 0
    returncode = None
    child_env = {**__import__("os").environ,
                 "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    inject_truststore = use_truststore
    if use_truststore and ca_bundle:
        # Env-var CA bundle instead of in-process injection (see
        # _build_ca_bundle for why injection is not thread-safe here).
        inject_truststore = False
        child_env["REQUESTS_CA_BUNDLE"] = ca_bundle
        child_env["SSL_CERT_FILE"] = ca_bundle
        child_env["CURL_CA_BUNDLE"] = ca_bundle
    while True:
        try:
            proc = subprocess.run(
                [sys.executable, "-X", "utf8", "-c",
                 _bootstrap_code(task["task"], inject_truststore,
                                 lax_tls=not inject_truststore
                                 and ca_bundle is not None)],
                cwd=workdir, capture_output=True, text=True,
                encoding="utf-8", errors="replace",
                stdin=subprocess.DEVNULL,
                timeout=_timeout_for(task),
                env=child_env,
            )
            returncode = proc.returncode
            stdout_tail = (proc.stdout or "")[-2000:]
            stderr_tail = (proc.stderr or "")[-2000:]
        except subprocess.TimeoutExpired:
            timed_out = True
            stdout_tail = f"(timed out after {_timeout_for(task)}s)"
            stderr_tail = ""

        log_text = _read_run_log(workdir)

        # A native hard abort (observed: intermittent 0xC0000409
        # STATUS_STACK_BUFFER_OVERRUN during KB startup — empty stdout
        # AND stderr, seconds of wall time, no pipeline verdict in the
        # log) is an infrastructure flake, not a task result. One retry
        # keeps the benchmark honest; a repeat is reported as-is.
        crashed = (not timed_out
                   and returncode not in (0, 1)
                   and parse_pipeline_claim(log_text) is None)
        if crashed and crash_retries < 2:
            crash_retries += 1
            print(f"    native crash (rc={returncode:#x}) — "
                  f"retry {crash_retries}/2 in a fresh workdir ...",
                  flush=True)
            _seed_workdir(workdir, task, config_text)
            continue
        break
    wall_s = round(time.monotonic() - started, 1)

    # Ground truth: every success command must pass in the workdir.
    #
    # A run we KILLED is not a verdict about the pipeline. Its commands are
    # judged anyway — a half-built tree is worth seeing — but the table
    # reports TIMEOUT rather than FAIL, the same distinction
    # `verify_dt_invariance` draws with its exit code 2: a refusal must
    # never be recorded as a failure. Measured 2026-09-16, when three
    # `django-webapp` runs in a row were recorded as FAIL having been shot
    # mid-flight, two of them before they had written a single file.
    ground_truth = True
    check_outputs = []
    hidden = _hide_seeded_contracts(workdir)
    try:
        for cmd in task["success_cmds"]:
            try:
                chk = subprocess.run(cmd, shell=True, cwd=workdir,
                                     capture_output=True, text=True,
                                     encoding="utf-8", errors="replace",
                                     stdin=subprocess.DEVNULL, timeout=120)
                check_outputs.append(
                    f"$ {cmd}\n(exit {chk.returncode}) "
                    f"{(chk.stdout + chk.stderr)[-300:].strip()}")
                if chk.returncode != 0:
                    ground_truth = False
            except subprocess.TimeoutExpired:
                check_outputs.append(f"$ {cmd}\n(timed out after 120s)")
                ground_truth = False
    finally:
        _restore_hidden(hidden)

    result = {
        "task": task["id"],
        "agent_loop": agent_loop,
        "model": model_spec or "(config default)",
        "plan_mode": plan_mode or "(config default)",
        "ground_truth": ground_truth,
        "seeded_hidden": [o.name for o, _a in hidden],
        "pipeline_claim": parse_pipeline_claim(log_text),
        "evidence": parse_evidence(log_text),
        "tokens": parse_total_tokens(log_text),
        **parse_token_breakdown(log_text),
        "wall_s": wall_s,
        "timed_out": timed_out,
        "returncode": returncode,
        "crash_retries": crash_retries,
        "loop_stats": parse_loop_stats(log_text),
        "workdir": str(workdir),
        "check_outputs": check_outputs,
        "stdout_tail": stdout_tail,
        "stderr_tail": stderr_tail,
    }
    if not keep_workdirs:
        # The run's undo copies live under the user's home, not in the
        # workdir, so they need removing too. Resolved before the workdir
        # goes, because the directory is keyed by its real path.
        try:
            from agentchanti.snapshot import project_data_dir
            shutil.rmtree(project_data_dir(str(workdir)), ignore_errors=True)
        except ImportError:  # an install older than the home store
            pass
        shutil.rmtree(workdir, ignore_errors=True)
        result["workdir"] = "(removed)"
    return result


def _fmt(n) -> str:
    return f"{n:,}" if isinstance(n, int) else "-"


def print_table(results: list[dict]) -> None:
    hdr = (f"{'task':<20} {'model':<24} {'loop':<5} {'plan':<9} "
           f"{'truth':<7} {'claim':<6} "
           f"{'evidence':<22} "
           f"{'total':>9} {'sent':>9} {'cached':>9} {'cch%':>5} "
           f"{'fullpr':>9} {'recv':>8} {'time_s':>7}  loop_stats")
    print("\n" + hdr)
    print("-" * len(hdr))
    for r in results:
        plan = r.get("plan_mode") or "-"
        if plan == "(config default)":
            plan = "-"
        model = r.get("model") or "-"
        if model == "(config default)":
            model = "-"
        pct = r.get("cached_pct")
        truth = ("TIMEOUT" if r.get("timed_out")
                 else "PASS" if r["ground_truth"] else "FAIL")
        print(f"{r['task']:<20} {model[:24]:<24} "
              f"{'on' if r['agent_loop'] else 'off':<5} "
              f"{plan:<9} "
              f"{truth:<7} "
              f"{str(r['pipeline_claim']):<6} "
              f"{str(r.get('evidence') or '-'):<22} "
              f"{_fmt(r['tokens']):>9} {_fmt(r.get('sent')):>9} "
              f"{_fmt(r.get('cached')):>9} "
              f"{(f'{pct}%' if isinstance(pct, int) else '-'):>5} "
              f"{_fmt(r.get('full_price')):>9} {_fmt(r.get('recv')):>8} "
              f"{r['wall_s']:>7}  "
              f"{(r['loop_stats'] or '-')[:40]}")


def _write_results(results: list[dict], out_path: Path) -> None:
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True,
                    help="Path to a .agentchanti.yaml with provider/keys")
    ap.add_argument("--tasks", default="",
                    help="Comma-separated task ids (default: all)")
    ap.add_argument("--modes", default="on,off",
                    help="Which agent_loop modes to run: on, off, or on,off")
    ap.add_argument("--models", default="",
                    help="Optional model axis: comma-separated "
                         "provider:model specs, e.g. "
                         "'openai:gpt-5.6-terra,ollama:glm-5.3:cloud'. "
                         "Empty = use the config's own provider/model. "
                         "models.escalation moves with each arm.")
    ap.add_argument("--plan-modes", default="",
                    help="Optional plan_mode axis: content, intent, or "
                         "content,intent (empty = use the config's value)")
    ap.add_argument("--truststore", action="store_true",
                    help="Inject truststore into child runs (TLS-intercepted "
                         "environments)")
    ap.add_argument("--keep-workdirs", action="store_true",
                    help="Keep per-run work directories for inspection")
    args = ap.parse_args()

    base_config = Path(args.config).read_text(encoding="utf-8")
    wanted = {t.strip() for t in args.tasks.split(",") if t.strip()}
    tasks = [t for t in TASKS if not wanted or t["id"] in wanted]
    modes = [m.strip() == "on" for m in args.modes.split(",") if m.strip()]
    plan_modes: list[str | None] = [
        p.strip() for p in args.plan_modes.split(",") if p.strip()
    ] or [None]
    for p in plan_modes:
        if p is not None and p not in ("content", "intent"):
            ap.error(f"invalid --plan-modes value: {p}")
    model_specs: list[str | None] = [
        m.strip() for m in args.models.split(",") if m.strip()
    ] or [None]
    for m in model_specs:
        if m is not None:
            try:
                parse_model_spec(m)
            except ValueError as exc:
                ap.error(str(exc))

    ca_bundle = _build_ca_bundle() if args.truststore else None
    if ca_bundle:
        print(f"TLS via CA bundle: {ca_bundle}")

    out_dir = REPO_ROOT / "benchmarks" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"ab_{time.strftime('%Y%m%d_%H%M%S')}.json"

    total_runs = (len(tasks) * len(modes) * len(plan_modes)
                  * len(model_specs))
    print(f"Running {len(tasks)} task(s) x {len(modes)} loop mode(s) x "
          f"{len(plan_modes)} plan mode(s) x {len(model_specs)} model(s) "
          f"= {total_runs} run(s)")
    results = []
    for task in tasks:
        for model_spec in model_specs:
            for agent_loop in modes:
                for plan_mode in plan_modes:
                    results.append(run_one(
                        task, agent_loop, base_config,
                        args.truststore, args.keep_workdirs,
                        plan_mode=plan_mode,
                        ca_bundle=ca_bundle,
                        model_spec=model_spec))
                    # Written after every run, not only at the end: a
                    # model axis makes this a multi-hour job, and a
                    # crash four arms in must not discard the three
                    # that finished.
                    _write_results(results, out_path)

    print_table(results)
    print(f"\nResults written to {out_path}")


if __name__ == "__main__":
    main()
