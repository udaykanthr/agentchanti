"""Two copies of a template the run wrote: either may be the one loaded."""
import json
import subprocess
import sys

import pytest

from agentchanti.orchestrator.smoke_test import (_DJANGO_PROBE,
                                                 _any_created_copy)

from agentchanti.orchestrator.workaround_files import _key

pytest.importorskip("django")
NAME = "Mail/Reset.html"
SETTINGS = """
from pathlib import Path
BASE = Path(__file__).parent
SECRET_KEY = "x"
ROOT_URLCONF = "urls"
TEMPLATES = [{"BACKEND": "django.template.backends.django.DjangoTemplates",
              "DIRS": [BASE / "one/templates", BASE / "two/templates"]}]
"""


def _probe(root, monkeypatch, before, delete=()):
    monkeypatch.chdir(root)
    (root / "settings.py").write_text(SETTINGS)
    (root / "urls.py").write_text("urlpatterns = []\n")
    (root / "probe.py").write_text(_DJANGO_PROBE, encoding="utf-8")
    paths = [root / d / "templates" / NAME for d in ("one", "two")]
    for p in paths:
        p.parent.mkdir(parents=True)
        p.write_text("hi")
    checks = _any_created_copy([(NAME, str(p)) for p in paths], before)
    (root / "checks.json").write_text(json.dumps(checks))
    for i in delete:
        paths[i].unlink()
    out = subprocess.run(
        [sys.executable, "probe.py", "settings", "checks.json", ""],
        cwd=root, capture_output=True, text=True, timeout=60)
    assert "DJANGO_PROBE_DONE" in out.stdout, out.stderr
    return out.stdout


@pytest.mark.parametrize("delete", [(), (0,), (1,)])
def test_either_copy_the_run_wrote_will_do(tmp_path, monkeypatch, delete):
    assert "template" not in _probe(tmp_path, monkeypatch, set(), delete)


def test_removing_every_copy_still_fails(tmp_path, monkeypatch):
    assert "UNREACHABLE" in _probe(tmp_path, monkeypatch, set(), (0, 1))


@pytest.mark.parametrize("before", [
    {_key("one/templates/" + NAME)}, None])
def test_an_older_file_in_the_way_still_fails(tmp_path, monkeypatch, before):
    assert "SHADOWED" in _probe(tmp_path, monkeypatch, before)
