"""Saved progress is believed only while the work it describes is there."""
import inspect
import json
import sys

import pytest

from agentchanti import checkpoint as cp
from agentchanti.orchestrator.plan_step import PlanStep


@pytest.fixture(autouse=True)
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "main.py").write_text("COLOR = 'green'\n")
    return tmp_path


def steps():
    return [PlanStep(id="1.1", step_type="CODE", target_files=["main.py"],
                     verify_cmd="check", index=0),
            PlanStep(id="2.1", step_type="CMD", command="test", index=1)]


SAVED = {"main.py": "COLOR = 'red'\r\n"}


def test_a_step_whose_work_was_undone_is_done_again():
    assert cp.first_undone_step(steps(), 1, SAVED, lambda c: False) == 0


def test_an_edit_that_keeps_the_check_green_is_the_users_own():
    assert cp.first_undone_step(steps(), 1, SAVED, lambda c: True) == 1


def test_unchanged_files_are_not_checked_again(project):
    (project / "main.py").write_text("COLOR = 'red'\n")
    assert cp.first_undone_step(
        steps(), 1, SAVED, lambda c: pytest.fail("ran the check")) == 1


def test_a_file_since_deleted_is_written_again(project):
    (project / "main.py").unlink()
    assert cp.first_undone_step(steps(), 1, SAVED, lambda c: True) == 0
    assert cp.refresh_files(SAVED) == {}


def test_memory_holds_what_is_on_disk_now():
    assert cp.refresh_files(SAVED) == {"main.py": "COLOR = 'green'\n"}


def test_steps_not_reached_yet_are_not_judged():
    assert cp.first_undone_step(steps(), 0, SAVED, lambda c: False) == 0


@pytest.mark.parametrize("saved,typed,same", [
    ("make it red", "make it  red\n", True), ("make it red", "add sound", False),
    (None, "add sound", True), ("make it red", None, True)])
def test_progress_belongs_to_one_request(saved, typed, same):
    assert cp.same_request({"raw_task": saved}, typed) is same


def test_what_the_user_typed_is_saved(project):
    cp.save_checkpoint("c.json", "enriched", ["s"], 0, {}, {}, "python",
                       raw_task="make it red")
    assert cp.load_checkpoint("c.json")["raw_task"] == "make it red"


def test_every_save_in_the_cli_records_it():
    from agentchanti.orchestrator import cli
    source = inspect.getsource(cli._main_impl)
    assert source.count("save_checkpoint(checkpoint_file") == \
        source.count("raw_task=_user_request")


@pytest.mark.parametrize("ok", [True, False])
def test_restore_drops_progress_only_when_it_restored(project, monkeypatch, ok):
    from agentchanti.orchestrator import cli
    saved = project / cp.DEFAULT_CHECKPOINT_FILE
    saved.write_text(json.dumps({}))
    monkeypatch.setattr("agentchanti.snapshot.restore_snapshot",
                        lambda root=".": (ok, "detail"))
    monkeypatch.setattr(cli.Config, "load", staticmethod(
        lambda *_a: cli.Config()))
    monkeypatch.setattr(sys, "argv", ["agentchanti", "--restore"])
    cli._main_impl()
    assert saved.exists() is not ok
