#!/usr/bin/env python3
"""Two-stage incident responder — the SDK pattern, with no cloud in it.

Stage 1 asks AgentChanti to EXPLAIN the code path a log signature came
from.  Stage 2 asks it to FIX the cause, in a clone, with the stage-1
explanation handed forward as context.  A pull request is opened only
when something the model did not write agreed that the fix works.

WHY TWO STAGES

The two halves are judged by completely different machinery.  Stage 2
runs against a real tree, so gates, ghost postconditions and
``evidence.py`` all apply and ``TaskResult.verified`` carries a meaning.
Stage 1 produces prose, which nothing in the pipeline can verify — a run
with no file ``target:`` trips ``plan-declares-no-targets`` and reaches
the verdict with evidence weight 0.  So its output is treated as a hint
for the next prompt and for the human reading the PR, and never as a
result.

WHAT IS UNMEASURED HERE, AND MUST BE MEASURED FIRST

Whether stage 1 classifies as QUESTION.  ``IntentAgent`` deliberately
routes "why is this not working?" to BUG_FIX even when it is phrased as
a question, so the wording below asks how the code path WORKS rather
than why it failed.  If it classifies as BUG_FIX anyway, stage 1 runs a
full pipeline and costs roughly what stage 2 costs, which changes the
economics of the whole design.  Run this once by hand and read the log
before wiring it to anything that fires on its own.

Usage:
    python responder.py --repo ../some-project --logs incident.txt
    python responder.py --repo ../some-project --logs incident.txt --open-pr
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from agentchanti import TaskResult, run_task


EXPLAIN = """\
Explain how the code path below works, and what inputs or states would
produce this log output. Do not change any code — I want the explanation
only.

Observed log output:
{logs}
"""

FIX = """\
Fix the root cause of the failure described below, and add a regression
test that fails against the current code and passes after your fix.

Observed log output:
{logs}

An earlier analysis of this code path said:
{analysis}
"""


def clone(repo: str, dest: Path) -> Path:
    """Copy *repo* into *dest* so the run never touches the original.

    ``git clone`` rather than ``copytree``: it leaves out untracked build
    output, and the result is a real repository, so ``no_git=False`` can
    take its checkpoint branch and ``git diff`` below has something to
    compare against.
    """
    work = dest / Path(repo).name
    subprocess.run(["git", "clone", "--quiet", str(Path(repo).resolve()), str(work)],
                   check=True)
    return work


def open_pr(work: Path, title: str, body: str) -> None:
    """Open a DRAFT pull request, or say why it could not be opened.

    Draft, always.  Measured ground truth on this project's own benchmark
    is 4/18 for multi-file framework wiring, so a fix from this pipeline
    is a proposal for a reviewer and never a merge candidate.

    ``git_utils`` has ``create_checkpoint_branch`` and ``commit_changes``
    and no PR support of any kind, so this shells out to ``gh``.
    """
    if not shutil.which("gh"):
        print("gh is not on PATH — the branch is committed, open the PR by hand.")
        return
    result = subprocess.run(
        ["gh", "pr", "create", "--draft", "--title", title, "--body", body],
        cwd=work, capture_output=True, text=True,
    )
    print(result.stdout.strip() or result.stderr.strip())


def report(stage: str, result: TaskResult) -> None:
    print(f"\n── {stage} " + "─" * (56 - len(stage)))
    print(f"  success  {result.success}")
    print(f"  verified {result.verified}")
    print(f"  evidence {result.evidence or '(none)'}")
    print(f"  log      {result.log_file}")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Explain an incident, fix it, and open a draft PR "
                    "only when something the model did not write agrees.")
    ap.add_argument("--repo", required=True, help="path to the project to fix")
    ap.add_argument("--logs", required=True, help="file holding the log bundle")
    ap.add_argument("--provider", default="anthropic")
    ap.add_argument("--model", default=None)
    ap.add_argument("--open-pr", action="store_true",
                    help="open a draft PR when the fix is independently verified")
    ap.add_argument("--skip-rca", action="store_true",
                    help="go straight to the fix — use this to price stage 1")
    args = ap.parse_args()

    logs = Path(args.logs).read_text(encoding="utf-8-sig")

    with tempfile.TemporaryDirectory(prefix="responder-") as tmp:
        work = clone(args.repo, Path(tmp))

        analysis = "(no prior analysis)"
        if not args.skip_rca:
            # no_git=True: stage 1 is not supposed to produce a commit, and
            # if it misclassifies as BUG_FIX and writes anyway, stage 2
            # continues in the same clone and the diff is reviewed as one.
            rca = run_task(task=EXPLAIN.format(logs=logs), working_dir=str(work),
                           provider=args.provider, model=args.model,
                           auto=True, no_git=True)
            report("stage 1 — explain", rca)
            if rca.answer:
                analysis = rca.answer
                print(f"\n{rca.answer}\n")
            else:
                # Classified as something other than QUESTION. Worth knowing:
                # it means this stage cost a full pipeline run.
                print("\nNo QUESTION answer returned — stage 1 ran as a code task.\n")

        fix = run_task(task=FIX.format(logs=logs, analysis=analysis),
                       working_dir=str(work), provider=args.provider,
                       model=args.model, auto=True, no_git=False)
        report("stage 2 — fix", fix)

        diff = subprocess.run(["git", "diff", "HEAD~1", "--stat"], cwd=work,
                              capture_output=True, text=True).stdout
        print(f"\n{diff}")

        # `success` means the plan ran to the end. `verified` means an
        # instrument this run did not author agreed with it. Only the
        # second is a reason to show the change to anybody.
        if not (fix.success and fix.verified):
            print(f"NOT opening a PR — {fix.evidence or 'the run did not complete'}")
            return 1

        if args.open_pr:
            open_pr(work, title="fix: " + logs.splitlines()[0][:60],
                    body=f"{analysis}\n\n---\nEvidence: {fix.evidence}")
        else:
            print("Verified. Re-run with --open-pr to open a draft PR.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
