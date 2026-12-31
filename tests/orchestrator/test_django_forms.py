"""The end-of-run check that submits a Django site's forgot-password form."""

import ast
import re
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agentchanti.orchestrator import agent_loop, smoke_test
from agentchanti.orchestrator.django_forms import DONE_MARKER, FORMS_PROBE

SETTINGS = '''
SECRET_KEY = "x"
ALLOWED_HOSTS = []
ROOT_URLCONF = "site_urls"
USE_TZ = True
INSTALLED_APPS = ["django.contrib.auth", "django.contrib.contenttypes",
                  "django.contrib.sessions"]
MIDDLEWARE = ["django.contrib.sessions.middleware.SessionMiddleware"]
DATABASES = {"default": {"ENGINE": "django.db.backends.sqlite3",
                         "NAME": "db.sqlite3"}}
TEMPLATES = [{"BACKEND": "django.template.backends.django.DjangoTemplates",
    "OPTIONS": {"loaders": [("django.template.loaders.locmem.Loader", {
        "form.html": "<form method='post'>{{ form.as_p }}</form>",
        "text.html": "ok",
        "mail.html": "http://{{ domain }}{% url 'password_reset_confirm' "
                     "uidb64=uid token=token %}"})]}}]
'''

URLS = '''
from django.contrib.auth import views as v
from django.http import HttpResponse
from django.urls import path
def page(html, status=200):
    return lambda request, **kw: HttpResponse(html, status=status)
def crash(request, **kw):
    raise RuntimeError("boom")
def on_post(result):
    def view(request, **kw):
        return result() if request.method == "POST" else HttpResponse(FORM)
    return view
def offline():
    raise ConnectionRefusedError("no mail relay here")
def wrapped_offline():
    try:
        offline()
    except OSError as exc:
        raise RuntimeError("queue down") from exc
FORM = "<form method='post'><input name='email' type='email'></form>"
ASK = path("forgot/", v.PasswordResetView.as_view(
    template_name="form.html", email_template_name="mail.html",
    subject_template_name="text.html"), name="password_reset")
DONE = path("forgot/done/", page("sent"), name="password_reset_done")
CONFIRM = path("set/<uidb64>/<token>/", v.PasswordResetConfirmView.as_view(
    template_name="form.html"), name="password_reset_confirm")
'''


def _probe(tmp_path, urls, settings=SETTINGS):
    pytest.importorskip("django")
    site = tmp_path / "site"
    site.mkdir()
    (site / "site_settings.py").write_text(settings, encoding="utf-8")
    (site / "site_urls.py").write_text(URLS + urls, encoding="utf-8")
    script = tmp_path / "probe.py"
    script.write_text(FORMS_PROBE, encoding="ascii")
    return subprocess.run([sys.executable, str(script), "site_settings"],
                          cwd=site, capture_output=True, text=True,
                          timeout=120)


@pytest.mark.parametrize("urls, reason", [
    ("urlpatterns = [ASK, DONE]", "password_reset_confirm"),
    ('urlpatterns = [ASK, DONE, path("set/<uidb64>/<token>/", crash, '
     'name="password_reset_confirm")]', "link emailed by the form"),
    ('urlpatterns = [path("forgot/", on_post(lambda: '
     'HttpResponse("x", status=500)))]', "HTTP 500"),
])
def test_a_form_that_crashes_is_reported(tmp_path, urls, reason):
    done = _probe(tmp_path, urls)
    assert done.returncode == 1, done.stdout + done.stderr
    assert "FORM_CRASH" in done.stdout and reason in done.stdout
    assert DONE_MARKER in done.stdout


@pytest.mark.parametrize("urls", [
    "urlpatterns = [ASK, DONE, CONFIRM]",
    # Sends no email.
    'urlpatterns = [path("forgot/", page(FORM))]',
    # Rejects the data.
    'urlpatterns = [path("forgot/", on_post(lambda: '
    'HttpResponse("no", status=403)))]',
    # No such form at all.
    'urlpatterns = [path("", page("home"))]',
    # This machine cannot reach a service the site uses.
    'urlpatterns = [path("forgot/", on_post(offline))]',
    'urlpatterns = [path("forgot/", on_post(wrapped_offline))]',
    # Crashes, but nothing says it is a reset form, so it is not submitted.
    'urlpatterns = [path("donate/", on_post(lambda: 1 / 0))]',
])
def test_a_site_that_did_not_crash_is_not_accused(tmp_path, urls):
    done = _probe(tmp_path, urls)
    assert done.returncode == 0, done.stdout + done.stderr
    assert DONE_MARKER in done.stdout


@pytest.mark.parametrize("old, new", [
    ("django.db.backends.sqlite3", "django.db.backends.postgresql"),
    ('"NAME": "db.sqlite3"',
     '"NAME": "db.sqlite3", "TEST": {"NAME": "keep.sqlite3"}'),
])
def test_only_a_throwaway_database_is_used(tmp_path, old, new):
    settings = SETTINGS.replace(old, new)
    assert settings != SETTINGS
    done = _probe(tmp_path, "urlpatterns = [ASK, DONE]", settings)
    # Django imports the database driver during setup, so a machine without
    # one stops earlier. Neither outcome is a finding.
    assert "FORM_CRASH" not in done.stdout


def test_the_projects_own_database_is_not_touched(tmp_path):
    done = _probe(tmp_path, "urlpatterns = [ASK, DONE, CONFIRM]")
    assert "submitted: /forgot/" in done.stdout
    assert not (tmp_path / "site" / "db.sqlite3").exists()


def test_the_probe_is_plain_ascii_python():
    FORMS_PROBE.encode("ascii")
    ast.parse(FORMS_PROBE)


class TestWiring:
    """The page check hands over to the form check, and a crash is repaired."""

    @pytest.fixture
    def run(self, tmp_path, monkeypatch):
        (tmp_path / "site" / "config").mkdir(parents=True)
        (tmp_path / "site" / "config" / "settings.py").write_text("")
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(agent_loop, "agent_loop_enabled",
                            lambda *a: True)
        monkeypatch.setattr(agent_loop, "build_step_tools", lambda *a: None)

        def go(forms, pages=(True, "DJANGO_PROBE_DONE"), recover=(True, "")):
            seen = SimpleNamespace(commands=[], repairs=[])

            def run_command(cmd, **_kw):
                seen.commands.append(cmd)
                return forms if "django_forms_probe" in cmd else pages

            def recovery(*_a, **kw):
                seen.repairs.append(kw)
                return recover
            monkeypatch.setattr(agent_loop, "run_recovery_loop", recovery)
            memory = MagicMock(_task_briefing="")
            memory.all_files.return_value = {}
            executor = MagicMock()
            executor.run_command.side_effect = run_command
            seen.result = smoke_test._run_django_verification(
                memory, executor, MagicMock(), MagicMock(), "task", "python",
                None, "site")
            return seen
        return go

    CRASH = (False, f"FORM_CRASH: boom\n{DONE_MARKER}")

    def test_a_crash_is_repaired_without_breaking_the_pages(self, run):
        seen = run(self.CRASH)
        assert seen.result == (True, "")
        [repair] = seen.repairs
        assert "FORM_CRASH: boom" in repair["error_info"]
        assert re.match(r"cd site && python .*django_forms_probe",
                        repair["verify_cmd"])
        [pages] = repair["also_verify"]
        assert "django_probe.py" in pages

    def test_a_crash_nobody_could_repair_fails_the_check(self, run):
        ok, why = run(self.CRASH, recover=(False, "still broken")).result
        assert not ok and "still broken" in why

    def test_a_clean_form_costs_no_model_call(self, run):
        seen = run((True, f"submitted: /forgot/\n{DONE_MARKER}"))
        assert seen.result == (True, "") and not seen.repairs

    def test_a_check_that_could_not_run_is_not_a_failure(self, run):
        seen = run((False, "ImportError: no django"))
        assert seen.result == (True, "") and not seen.repairs

    def test_it_runs_after_repaired_pages_too(self, run):
        seen = run((True, DONE_MARKER),
                   pages=(False, "RENDER_CRASH\nDJANGO_PROBE_DONE"))
        assert len(seen.repairs) == 1
        assert "django_forms_probe" in seen.commands[-1]
