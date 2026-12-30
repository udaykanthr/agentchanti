"""Whatever existed before the run can be restored afterwards.

Measured 2026-09-17. A user created a Next.js + TypeScript application in
`my-app/` by hand, never committed it, and asked for a home page. The
project scan counted only git-tracked files, reported `0 files detected`,
and the planner — handed what looked like an empty directory — wrote
`rmdir /s /q my-app && npm create next-app@latest my-app`. Nineteen files
of real work were deleted.

Both causes are fixed elsewhere: the scan sees untracked files now, and
`command_destructive_reason` refuses the command. This module exists
because neither is a guarantee. The recovery that day worked by luck —
`create_checkpoint_branch` is gated on the directory already being a git
repository, and in `cli.py` it ran 324 lines AFTER the scan that formed
the wrong premise. In a plain folder there was no snapshot at all.

Guards decide what is allowed to happen. This decides what can be undone.
"""
import json
import os
import shutil
from pathlib import Path

from agentchanti import snapshot
from agentchanti.snapshot import (
    MANIFEST_NAME,
    project_data_dir,
    latest_snapshot,
    restore_snapshot,
    take_snapshot,
)


def _project(root, with_deps=True):
    """A stock create-next-app layout, as the incident had it."""
    os.makedirs(os.path.join(root, "my-app", "app"))
    files = {
        "my-app/app/page.tsx": "export default function Home() { return null }\n",
        "my-app/app/layout.tsx": "export default function L() { return null }\n",
        "my-app/package.json": '{"name": "my-app"}\n',
        "README.md": "# project\n",
    }
    for rel, body in files.items():
        path = os.path.join(root, *rel.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(body)
    if with_deps:
        dep = os.path.join(root, "my-app", "node_modules", "react")
        os.makedirs(dep)
        with open(os.path.join(dep, "index.js"), "w") as fh:
            fh.write("module.exports = {}\n")
    return files


class TestTheMeasuredIncident:

    def test_a_deleted_project_comes_back(self, tmp_path):
        root = str(tmp_path)
        files = _project(root)

        take_snapshot(root)
        shutil.rmtree(os.path.join(root, "my-app"))     # the rmdir /s /q
        ok, detail = restore_snapshot(root)

        assert ok, detail
        for rel, body in files.items():
            path = os.path.join(root, *rel.split("/"))
            assert os.path.isfile(path), rel
            assert open(path, encoding="utf-8").read() == body

    def test_it_works_without_git(self, tmp_path):
        """The gap that made the incident unrecoverable in a plain folder."""
        root = str(tmp_path)
        assert not os.path.exists(os.path.join(root, ".git"))
        _project(root)

        assert take_snapshot(root) is not None
        shutil.rmtree(os.path.join(root, "my-app"))
        assert restore_snapshot(root)[0]


class TestWhatItCopies:

    def test_dependency_trees_are_not_copied(self, tmp_path):
        """Large, reproducible, and not what anyone mourns."""
        root = str(tmp_path)
        _project(root)

        snap = take_snapshot(root)

        manifest = json.load(open(os.path.join(snap, MANIFEST_NAME),
                                  encoding="utf-8"))
        assert not any("node_modules" in f for f in manifest["files"])
        assert "my-app/app/page.tsx" in manifest["files"]

    def test_its_own_directory_is_not_copied(self, tmp_path):
        """A snapshot of the snapshots grows without bound."""
        root = str(tmp_path)
        _project(root)
        take_snapshot(root)

        snap2 = take_snapshot(root)

        manifest = json.load(open(os.path.join(snap2, MANIFEST_NAME),
                                  encoding="utf-8"))
        assert not any(f.startswith(".agentchanti") for f in manifest["files"])

    def test_an_empty_project_snapshots_nothing(self, tmp_path):
        assert take_snapshot(str(tmp_path)) is None


class TestBounds:

    def test_a_huge_tree_is_refused_not_half_copied(self, tmp_path, monkeypatch):
        """A partial snapshot that looks complete is worse than none."""
        import agentchanti.snapshot as snap
        monkeypatch.setattr(snap, "MAX_FILES", 2)
        root = str(tmp_path)
        _project(root)

        assert snap.take_snapshot(root) is None
        assert snap.latest_snapshot(root) is None

    def test_the_size_bound_is_honoured(self, tmp_path, monkeypatch):
        import agentchanti.snapshot as snap
        monkeypatch.setattr(snap, "MAX_BYTES", 10)
        root = str(tmp_path)
        _project(root)

        assert snap.take_snapshot(root) is None


class TestRestoreIsNotItselfDestructive:

    def test_files_the_run_added_are_kept(self, tmp_path):
        """Undo must not destroy work either — the new file is the user's."""
        root = str(tmp_path)
        _project(root)
        take_snapshot(root)
        added = os.path.join(root, "my-app", "app", "about.tsx")
        with open(added, "w", encoding="utf-8") as fh:
            fh.write("export default function A() { return null }\n")

        restore_snapshot(root)

        assert os.path.isfile(added), "restore must not delete new work"

    def test_a_modified_file_is_put_back(self, tmp_path):
        root = str(tmp_path)
        _project(root)
        take_snapshot(root)
        page = os.path.join(root, "my-app", "app", "page.tsx")
        with open(page, "w", encoding="utf-8") as fh:
            fh.write("BROKEN\n")

        restore_snapshot(root)

        assert "export default" in open(page, encoding="utf-8").read()

    def test_restoring_with_no_snapshot_says_so(self, tmp_path):
        ok, detail = restore_snapshot(str(tmp_path))
        assert not ok and "no snapshot" in detail


class TestLatest:

    def test_the_most_recent_snapshot_is_chosen(self, tmp_path):
        root = str(tmp_path)
        _project(root)
        first = take_snapshot(root)
        # a second snapshot taken later in the same second still sorts last
        second = os.path.join(project_data_dir(root), "snapshots",
                              "29990101_000000")
        os.makedirs(second)
        with open(os.path.join(second, MANIFEST_NAME), "w") as fh:
            json.dump({"files": []}, fh)

        assert latest_snapshot(root) == second
        assert first != second


# ─── an undo that overwrote work done after the snapshot ─────────────


class TestRestoreKeepsWhatItOverwrites:
    """Measured 2026-10-07, on the second real use of this module.

    The undo had just put a live Blender scene back correctly — and
    `shutil.copy2` overwrote `acceptance_check_caseC.py` with the pre-run
    version, silently discarding edits made to it AFTER the snapshot. The
    log said `restored 8 file(s)`, which reads identically whether a
    restore changed nothing or threw away an afternoon.

    The module's promise was "additive", and it was true about EXISTENCE
    and never about CONTENT. Overwriting is the point of an undo; doing it
    irreversibly is not, because this module's whole argument is that an
    undo which destroys work is the behaviour it exists to prevent.
    """

    def _project(self, tmp_path):
        (tmp_path / "check.py").write_text("original\n", encoding="utf-8")
        (tmp_path / "keep.py").write_text("untouched\n", encoding="utf-8")
        assert snapshot.take_snapshot(str(tmp_path))
        return tmp_path

    def test_the_newer_content_is_kept(self, tmp_path):
        root = self._project(tmp_path)
        (root / "check.py").write_text("an afternoon of work\n",
                                       encoding="utf-8")

        ok, detail = snapshot.restore_snapshot(str(root))
        assert ok
        assert (root / "check.py").read_text(encoding="utf-8") == "original\n"

        kept = Path(snapshot.project_data_dir(str(root))) / "pre-restore"
        copies = [p for p in kept.rglob("check.py")]
        assert len(copies) == 1
        assert copies[0].read_text(encoding="utf-8") == "an afternoon of work\n"

    def test_the_detail_names_what_it_overwrote(self, tmp_path):
        root = self._project(tmp_path)
        (root / "check.py").write_text("newer\n", encoding="utf-8")
        ok, detail = snapshot.restore_snapshot(str(root))
        assert ok
        assert "check.py" in detail
        assert "had changed" in detail
        assert os.path.join(snapshot.project_data_dir(str(root)),
                            "pre-restore") in detail

    def test_only_the_files_that_differ_are_copied(self, tmp_path):
        """An ordinary restore must write nothing extra."""
        root = self._project(tmp_path)
        (root / "check.py").write_text("newer\n", encoding="utf-8")
        snapshot.restore_snapshot(str(root))
        kept = Path(snapshot.project_data_dir(str(root))) / "pre-restore"
        names = sorted(p.name for p in kept.rglob("*") if p.is_file())
        assert names == ["check.py", snapshot.MANIFEST_NAME]

    def test_an_unchanged_project_leaves_no_copy_at_all(self, tmp_path):
        root = self._project(tmp_path)
        ok, detail = snapshot.restore_snapshot(str(root))
        assert ok
        assert "had changed" not in detail
        assert not os.path.exists(os.path.join(
            snapshot.project_data_dir(str(root)), "pre-restore"))

    def test_the_copy_does_not_become_the_latest_snapshot(self, tmp_path):
        """Otherwise the next `--restore` would undo the undo.

        `latest_snapshot` sorts the snapshot directory's names, and
        `pre-restore...` sorts after any digit-led timestamp — so keeping
        the copy there would make a second restore return the state from
        just before the first one.
        """
        root = self._project(tmp_path)
        before = snapshot.latest_snapshot(str(root))
        (root / "check.py").write_text("newer\n", encoding="utf-8")
        snapshot.restore_snapshot(str(root))
        assert snapshot.latest_snapshot(str(root)) == before

    def test_a_file_the_run_added_is_still_never_deleted(self, tmp_path):
        """The original promise, unchanged."""
        root = self._project(tmp_path)
        (root / "added_by_the_run.py").write_text("new\n", encoding="utf-8")
        snapshot.restore_snapshot(str(root))
        assert (root / "added_by_the_run.py").is_file()


# ─── the undo must survive the folder it protects being emptied ──────


class TestTheUndoLivesOutsideTheProject:
    """Measured 2026-12-29: `npm create vite@latest . --overwrite` empties
    the folder it is given, keeping only `.git`. The snapshot sat in
    `.agentchanti/` inside it, so one command removed the user's files and
    the means of getting them back.
    """

    def _root(self, tmp_path, name="app"):
        root = tmp_path / name
        root.mkdir()
        (root / "main.py").write_text("original\n", encoding="utf-8")
        return root

    def test_emptying_the_folder_can_be_undone(self, tmp_path):
        root = self._root(tmp_path)
        assert take_snapshot(str(root))
        for item in list(root.iterdir()):
            shutil.rmtree(item) if item.is_dir() else item.unlink()

        ok, detail = restore_snapshot(str(root))
        assert ok, detail
        assert (root / "main.py").read_text(encoding="utf-8") == "original\n"

    def test_nothing_is_written_into_the_project(self, tmp_path):
        root = self._root(tmp_path)
        take_snapshot(str(root))
        (root / "main.py").write_text("newer\n", encoding="utf-8")
        restore_snapshot(str(root))
        assert [p.name for p in root.iterdir()] == ["main.py"]

    def test_two_projects_of_one_name_do_not_share_an_undo(self, tmp_path):
        (tmp_path / "a").mkdir()
        (tmp_path / "b").mkdir()
        one = self._root(tmp_path / "a")
        two = self._root(tmp_path / "b")
        assert take_snapshot(str(one))
        assert latest_snapshot(str(two)) is None

    def _legacy(self, root, stamp):
        old = root / snapshot.LEGACY_SNAPSHOT_ROOT / stamp
        old.mkdir(parents=True)
        (old / "main.py").write_text(f"from {stamp}\n", encoding="utf-8")
        (old / MANIFEST_NAME).write_text(
            json.dumps({"files": ["main.py"]}), encoding="utf-8")
        return old

    def test_a_snapshot_from_an_earlier_version_still_restores(self, tmp_path):
        root = self._root(tmp_path)
        self._legacy(root, "20260101_000000")
        ok, detail = restore_snapshot(str(root))
        assert ok, detail
        assert "from 20260101" in (root / "main.py").read_text(
            encoding="utf-8")

    def test_the_newest_wins_wherever_it_is(self, tmp_path):
        root = self._root(tmp_path)
        self._legacy(root, "20200101_000000")
        new = take_snapshot(str(root))
        assert latest_snapshot(str(root)) == new
        future = self._legacy(root, "29990101_000000")
        assert latest_snapshot(str(root)) == str(future)

    def test_an_unwritable_home_falls_back_into_the_project(
            self, tmp_path, monkeypatch):
        root = self._root(tmp_path)
        blocker = tmp_path / "a-file"
        blocker.write_text("", encoding="utf-8")
        monkeypatch.setattr(snapshot, "project_data_dir",
                            lambda _root=".": str(blocker / "x"))
        dest = take_snapshot(str(root))
        assert dest and dest.startswith(
            str(root / snapshot.LEGACY_SNAPSHOT_ROOT))
        assert restore_snapshot(str(root))[0]

    def test_a_copy_that_fails_part_way_leaves_nothing_behind(
            self, tmp_path, monkeypatch):
        root = self._root(tmp_path)

        def full(*_a, **_k):
            raise OSError("disk full")
        monkeypatch.setattr(snapshot.shutil, "copy2", full)
        assert take_snapshot(str(root)) is None
        assert latest_snapshot(str(root)) is None
        base = os.path.join(project_data_dir(str(root)), "snapshots")
        assert os.listdir(base) == []

    def test_only_the_newest_are_kept(self, tmp_path):
        root = self._root(tmp_path)
        base = Path(project_data_dir(str(root))) / "snapshots"
        for n in range(snapshot.MAX_SNAPSHOTS + 3):
            old = base / f"20200101_0000{n:02d}"
            old.mkdir(parents=True)
            (old / MANIFEST_NAME).write_text('{"files": []}',
                                             encoding="utf-8")
        new = take_snapshot(str(root))
        left = sorted(p.name for p in base.iterdir())
        assert len(left) == snapshot.MAX_SNAPSHOTS
        assert left[-1] == os.path.basename(new)
        assert "20200101_000000" not in left

    def test_the_failure_says_where_it_looked(self, tmp_path):
        ok, detail = restore_snapshot(str(tmp_path))
        assert not ok
        assert project_data_dir(str(tmp_path)) in detail
