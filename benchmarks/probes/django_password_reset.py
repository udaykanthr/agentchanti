"""Ground-truth probe for the `django-webapp` task's forgot-password flow.

Run from the directory holding `manage.py`:

    python <this file>

Exit codes are **0 PASS, 1 FAIL**. The task asks for a "forgot password"
screen, so a site without one has failed rather than been misread.

Measured 2026-12-29: a site passed every ground-truth check while asking
for a reset with a REGISTERED address returned a 500. Django's own view
builds the email from `{% url 'password_reset_confirm' %}` and nothing had
defined that route. An unknown address sends no email, so it looked fine,
which is why this check creates a user first. The older checks only ever
opened `/` and `/dashboard/`.

The task pins no URL or name, so the page is found rather than assumed:
from the site's own routes, and from links on `/` and the login page. What
is judged is only what any working version does:

1. a forgot-password page opens and asks for an email or username;
2. submitting a registered user does not crash;
3. if an email was sent and it links to this site, the link opens.

A site that accepts the form and sends nothing passes. The task asks for
the screen, not for delivery, and says nothing about email.

Everything runs in a test database with email captured in memory, so the
project's own database is never touched and nothing is sent.
"""

from __future__ import annotations

import os
import re
import sys
from html import unescape
from html.parser import HTMLParser
from typing import TYPE_CHECKING
from urllib.parse import urljoin, urlsplit

if TYPE_CHECKING:
    from typing import NoReturn

sys.path.insert(0, os.getcwd())

EMAIL = "probe-user@example.com"
USERNAME = "probe-user"
PASSWORD = "Pr0be-pass-phrase!"

_RESET_RE = re.compile(r"forgot|recover|reset|lost[-_ ]?pass", re.I)
_LOGIN_RE = re.compile(r"log[-_ ]?in|sign[-_ ]?in", re.I)
# Later pages of the same flow, which take no address.
_LATER_RE = re.compile(r"confirm|done|complete|sent|success|admin", re.I)


def fail(msg: str) -> "NoReturn":
    print(f"FAIL: {msg}")
    raise SystemExit(1)


class _Page(HTMLParser):
    """Links, and every form with its action, method and fields."""

    def __init__(self, html: str) -> None:
        super().__init__()
        self.links: list[str] = []
        self.forms: list[dict] = []
        self._open: dict | None = None
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        a = {k: v or "" for k, v in attrs}
        if tag == "a" and a.get("href"):
            self.links.append(a["href"])
        elif tag == "form":
            self._open = {"action": a.get("action", ""),
                          "method": a.get("method", "get").lower(),
                          "fields": {}}
            self.forms.append(self._open)
        elif tag == "input" and self._open is not None and a.get("name"):
            self._open["fields"][a["name"]] = (
                a.get("type", "text").lower(), a.get("value", ""))

    def handle_endtag(self, tag):
        if tag == "form":
            self._open = None


def _settings_module() -> str:
    try:
        with open("manage.py", encoding="utf-8") as fh:
            found = re.search(
                r"DJANGO_SETTINGS_MODULE['\"]\s*,\s*['\"]([\w.]+)", fh.read())
    except OSError:
        fail("no manage.py here")
    if not found:
        fail("manage.py names no settings module")
    return found.group(1)


def _routes(patterns, prefix: str = "", label: str = ""):
    """`(path, text to match)` for every route that takes no argument."""
    from django.urls.resolvers import URLResolver
    for p in patterns:
        raw = str(p.pattern)
        path = prefix + re.sub(r"\\[AZ]|[\^$?]", "", raw).replace("\\", "")
        if isinstance(p, URLResolver):
            if str(p.app_name) == "admin":
                continue
            yield from _routes(p.url_patterns, path, label)
        elif not re.search(r"[<>()\[\]*+]", path):
            yield "/" + path.lstrip("/"), f"{path} {p.name or ''}"


def _get(client, path: str):
    """Follow redirects; None for anything that is not an opened page."""
    try:
        response = client.get(path, follow=True)
    except Exception as exc:  # a view that raises is a page that is broken
        return None, f"{type(exc).__name__}: {exc}"
    if response.status_code != 200:
        return None, f"status {response.status_code}"
    return response, ""


def _html(response) -> str:
    if getattr(response, "streaming", False):
        return ""
    return response.content.decode("utf-8", "replace")


def _reset_form(html: str) -> dict | None:
    """A POST form asking who you are, and not for a password."""
    for form in _Page(html).forms:
        if form["method"] != "post":
            continue
        kinds = [kind for kind, _v in form["fields"].values()]
        asks = any(kind == "email" or re.search(r"mail|user", name, re.I)
                   for name, (kind, _v) in form["fields"].items()
                   if kind != "hidden")
        if asks and "password" not in kinds:
            return form
    return None


def _candidates(client) -> list[str]:
    from django.urls import get_resolver
    routes = list(_routes(get_resolver().url_patterns))
    found = [path for path, text in routes
             if _RESET_RE.search(text) and not _LATER_RE.search(text)]
    pages = ["/"] + [path for path, text in routes if _LOGIN_RE.search(text)
                     and "admin" not in text]
    for page in pages:
        response, _why = _get(client, page)
        if response is None:
            continue
        base = response.request["PATH_INFO"]
        for href in _Page(_html(response)).links:
            path = urlsplit(urljoin(base, href)).path
            if _RESET_RE.search(path) and not _LATER_RE.search(path):
                found.append(path)
    return list(dict.fromkeys(found))


def _make_user() -> None:
    from django.contrib.auth import get_user_model
    model = get_user_model()
    fields = {f.name for f in model._meta.get_fields()}
    values = {model.USERNAME_FIELD: USERNAME}
    if "email" in fields:
        values["email"] = EMAIL
    if model.USERNAME_FIELD == "email":
        values = {"email": EMAIL}
    user = model(**values)
    user.set_password(PASSWORD)
    user.save()


def _check(client, mail) -> str:
    _make_user()
    candidates = _candidates(client)
    broken = []
    for path in candidates:
        response, why = _get(client, path)
        if response is None:
            broken.append(f"{path} did not open ({why})")
            continue
        form = _reset_form(_html(response))
        if form is None:
            continue
        opened = response.request["PATH_INFO"]
        target = urlsplit(urljoin(opened, form["action"])).path or opened
        data = {}
        for name, (kind, value) in form["fields"].items():
            if kind == "hidden":
                data[name] = value
            elif kind == "email" or re.search(r"mail", name, re.I):
                data[name] = EMAIL
            elif kind == "text":
                data[name] = USERNAME
        try:
            result = client.post(target, data, follow=True)
        except Exception as exc:
            fail(f"asking for a reset at {path} with a registered user "
                 f"crashed: {type(exc).__name__}: {str(exc)[:200]}")
        if result.status_code >= 400:
            fail(f"asking for a reset at {path} with a registered user "
                 f"returned {result.status_code}")
        if not mail.outbox:
            return f"{path} accepts a registered user (no email was sent)"
        body = mail.outbox[0].body + "".join(
            str(part[0]) for part in
            getattr(mail.outbox[0], "alternatives", []))
        links = [unescape(u) for u in
                 re.findall(r"https?://[^\s\"'<>]+", body)]
        for link in links:
            parts = urlsplit(link)
            if parts.hostname not in ("testserver", "localhost",
                                      "127.0.0.1", "example.com"):
                continue
            url = parts.path + (f"?{parts.query}" if parts.query else "")
            page, why = _get(client, url or "/")
            if page is None:
                fail(f"the emailed link {parts.path} did not open ({why})")
        return (f"{path} accepts a registered user and "
                f"{len(links)} emailed link(s) open")
    if broken:
        fail("; ".join(broken))
    fail("no forgot-password page found"
         + (f" (looked at {', '.join(candidates)})" if candidates else ""))


def main() -> None:
    os.environ["DJANGO_SETTINGS_MODULE"] = _settings_module()
    import django
    django.setup()
    from django.conf import settings
    from django.core import mail
    from django.test import Client
    from django.test.utils import get_runner, setup_test_environment, teardown_test_environment

    setup_test_environment()
    runner = get_runner(settings)(verbosity=0, interactive=False)
    databases = runner.setup_databases()
    try:
        message = _check(Client(), mail)
    finally:
        runner.teardown_databases(databases)
        teardown_test_environment()
    print(f"PASS: {message}")


if __name__ == "__main__":
    main()
