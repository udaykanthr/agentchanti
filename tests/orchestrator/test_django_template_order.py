"""The first app in INSTALLED_APPS that has a template provides it."""
import pytest

from agentchanti.orchestrator.django_lint import (_check_template_order,
                                                  check_django_project)

EMAIL = "site/pages/templates/registration/password_reset_email.html"
ADMIN, OURS = "django.contrib.admin", "pages.apps.PagesConfig"


@pytest.fixture
def lint(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def run(apps, dirs="[]", path=EMAIL, check=_check_template_order):
        for p, text in (
            (path, "hi"), ("site/conf/settings.py",
                           f"INSTALLED_APPS = {apps}\nTEMPLATES = "
                           f"[{{'DIRS': {dirs}, 'APP_DIRS': True}}]\n"),
            ("site/venv/Lib/site-packages/django/contrib/admin/templates/"
             "registration/password_reset_email.html", "admin's")):
            (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / p).write_text(text)
        return check({path: "hi"})
    return run


def test_the_measured_site_is_told_what_to_move(lint):
    error, = lint([ADMIN, OURS], check=check_django_project)
    assert EMAIL in error
    assert f"Move '{OURS}' above '{ADMIN}'" in error


@pytest.mark.parametrize("apps, dirs, path", [
    ([OURS, ADMIN], "[]", EMAIL),                          # already first
    ([ADMIN], "[]", EMAIL),                                # not installed yet
    ([ADMIN, OURS], "[BASE / 'pages' / 'templates']", EMAIL),
    ([ADMIN, OURS], "[]", "site/pages/templates/pages/home.html"),
    ([ADMIN, OURS], "[]",
     "site/templates/registration/password_reset_email.html"),
])
def test_silent_otherwise(lint, apps, dirs, path):
    assert lint(apps, dirs, path) == []


def test_a_list_it_cannot_read_is_left_alone(lint):
    assert lint(f"['{ADMIN}'] + ['{OURS}']") == []
