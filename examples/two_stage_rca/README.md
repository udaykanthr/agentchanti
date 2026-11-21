# Two-stage RCA → fix → verified PR

The SDK pattern behind an automated incident responder, with no cloud in
it. It runs against any local git repository, so it can be measured
before anything is deployed.

```bash
python responder.py --repo ../some-project --logs incident.txt
python responder.py --repo ../some-project --logs incident.txt --open-pr
```

## What it demonstrates

**`success` and `verified` are different answers.** `TaskResult.success`
means the plan ran to the end without a step failing. `TaskResult.verified`
means an instrument this run did not author agreed with it. A responder
that opens pull requests must gate on the second — the first is satisfied
by a run that wrote its own tests and passed them.

**The acceptance command is the instrument.** `.agentchanti.yaml` here
names a regression test as `acceptance_cmds`, which makes it read-only to
the agent for the whole run. For an incident fix this is the natural
shape: the check that reproduces the incident is exactly the check that
must not be editable by whatever is trying to make it pass.

**Stage 1 cannot be verified, so it is not trusted.** A run with no file
`target:` reaches the verdict with evidence weight 0 — there is no
artifact for a gate to measure. Its prose is handed to stage 2 as context
and printed in the PR body for a human, and nothing downstream treats it
as a result.

## The thing to measure first

Whether stage 1 classifies as `QUESTION`. `IntentAgent` deliberately
routes *"why is this not working?"* to `BUG_FIX` even when phrased as a
question (`agents/intent.py`), so the prompt asks how the code path
**works** rather than why it failed. If it classifies as `BUG_FIX`
anyway, stage 1 runs a full pipeline and costs roughly what stage 2
costs — which removes most of the reason for splitting them.

This is unmeasured. Run it once with `--skip-rca` and once without, and
compare the token totals in the two logs before building anything on top.

## Why the PR is a draft

Measured ground truth on this project's own benchmark set is 4/18 for
multi-file framework wiring and 4/18 for a Django build. A fix produced
this way is a proposal for a reviewer. `git_utils` has
`create_checkpoint_branch` and `commit_changes` and no PR support at all,
so the PR step shells out to `gh`.

## Scaling this to AWS

Everything above is the back half: diagnose, fix, prove. The front half —
CloudWatch alarms, EventBridge, alert dedup, an SQS worker, a read-only
CloudWatch MCP server — belongs in its own repository, because none of it
can be exercised by this project's CI and all of it pulls in a deployment
toolchain agentchanti does not need. See the companion plan at
`agentchanti-incident-responder/docs/plan.md`.
