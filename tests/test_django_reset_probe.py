"""The benchmark's password reset probe, on sites it must tell apart.

A probe that has never passed a correct site and never failed a broken one
is not evidence, so each case is a real one-file Django site run in its own
process.
"""

import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("django")

PROBE = (Path(__file__).resolve().parents[1] / "benchmarks" / "probes"
         / "django_password_reset.py")

MANAGE = '''
import os
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "site_settings")
'''

SETTINGS = '''
SECRET_KEY = "x"
DEBUG = False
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

HEAD = '''
from django.contrib.auth import views as v
from django.http import HttpResponse
from django.urls import path
def page(html):
    return lambda request, **kw: HttpResponse(html)
def crash(request, **kw):
    raise RuntimeError("template missing")
ASK = path("forgot/", v.PasswordResetView.as_view(
    template_name="form.html", email_template_name="mail.html",
    subject_template_name="text.html"), name="password_reset")
DONE = path("forgot/done/", page("sent"), name="password_reset_done")
CONFIRM = path("set/<uidb64>/<token>/", v.PasswordResetConfirmView.as_view(
    template_name="form.html"), name="password_reset_confirm")
'''

FORM = "<form method='post'><input name='email' type='email'></form>"


def _run(tmp_path, urls: str) -> subprocess.CompletedProcess:
    (tmp_path / "manage.py").write_text(MANAGE, encoding="utf-8")
    (tmp_path / "site_settings.py").write_text(SETTINGS, encoding="utf-8")
    (tmp_path / "site_urls.py").write_text(HEAD + urls, encoding="utf-8")
    return subprocess.run([sys.executable, str(PROBE)], cwd=tmp_path,
                          capture_output=True, text=True, timeout=120)


@pytest.mark.parametrize("urls", [
    # Django's own flow, complete.
    "urlpatterns = [ASK, DONE, CONFIRM]",
    # A screen that sends nothing: all the task asked for.
    f'urlpatterns = [path("recover/", page("{FORM}"))]',
    # A route named nothing like a reset, found through the login page.
    f'''urlpatterns = [
        path("login/", page("<a href='/help/?x=1'>x</a>"
                            "<a href='/lost-password/'>Forgot?</a>")),
        path("<slug:any>/", page("{FORM}"))]''',
])
def test_a_working_flow_passes(tmp_path, urls):
    done = _run(tmp_path, urls)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "PASS" in done.stdout


@pytest.mark.parametrize("urls, reason", [
    # The measured defect: the email links to a route nobody wrote.
    ("urlpatterns = [ASK, DONE]", "password_reset_confirm"),
    # The link exists and its page is broken.
    ('urlpatterns = [ASK, DONE, path("set/<uidb64>/<token>/", crash, '
     'name="password_reset_confirm")]', "emailed link"),
    ('urlpatterns = [path("forgot/", crash)]', "did not open"),
    ('urlpatterns = [path("", page("home"))]', "no forgot-password page"),
])
def test_a_broken_flow_fails_and_says_why(tmp_path, urls, reason):
    done = _run(tmp_path, urls)
    assert done.returncode == 1, done.stdout + done.stderr
    assert reason in done.stdout


def test_the_projects_own_database_is_not_touched(tmp_path):
    (tmp_path / "db.sqlite3").write_bytes(b"")
    _run(tmp_path, "urlpatterns = [ASK, DONE, CONFIRM]")
    assert (tmp_path / "db.sqlite3").read_bytes() == b""
