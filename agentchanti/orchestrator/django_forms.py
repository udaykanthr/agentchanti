"""Submit a Django site's forgot-password form, as a registered user.

The page check in `smoke_test` opens every page and never submits one.
Measured 2026-12-30, django-webapp: a site passed every gate, its own suite
and its seeded contract, and crashed for any registered address, because
Django builds the reset email from a `password_reset_confirm` route nobody
had written. An unknown address sends no email, so the form looks fine
until a real user needs it.

Asking the seeded contract to submit forms was tried first and not kept: 13
of 20 contracts caught this crash against 9 of 20 without the instruction,
and two of them failed every working site.

What keeps this from accusing a correct site:

- field names and hidden values are read from the page, never guessed;
- only a crash or a 5xx counts. A form that rejects the data, sends no
  email, or a site with no such form, is not a finding;
- a failed connection is this machine's, not the site's;
- anything that stops the check from running means "not checked".

It runs in Django's own test database with email captured in memory, and
only when every database is SQLite: `setup_databases` on a server would
create, and may drop, a `test_*` database there. Only forms asking for an
email or username at a reset-like address are submitted, since submitting
every form could trigger something real, such as a payment.
"""

from __future__ import annotations

DONE_MARKER = "DJANGO_FORMS_DONE"

# Run by the project's interpreter from the folder holding manage.py.
# argv: 1=settings module. Exits 1 only when a submitted form crashed, so it
# doubles as the recovery loop's verify command. ASCII-only, as the page
# probe is.
FORMS_PROBE = r'''
import os
import re
import sys
from html import unescape
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

sys.path.insert(0, os.getcwd())
EMAIL = "probe-user@example.com"
USERNAME = "probe-user"
RESET = re.compile(r"forgot|recover|reset|lost[-_ ]?pass", re.I)
LOGIN = re.compile(r"log[-_ ]?in|sign[-_ ]?in", re.I)
LATER = re.compile(r"confirm|done|complete|sent|success|admin", re.I)


class Page(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.links, self.forms, self.form = [], [], None
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        a = {k: v or "" for k, v in attrs}
        if tag == "a" and a.get("href"):
            self.links.append(a["href"])
        elif tag == "form":
            self.form = {"action": a.get("action", ""),
                         "method": a.get("method", "get").lower(),
                         "fields": {}}
            self.forms.append(self.form)
        elif tag == "input" and self.form is not None and a.get("name"):
            self.form["fields"][a["name"]] = (
                a.get("type", "text").lower(), a.get("value", ""))

    def handle_endtag(self, tag):
        if tag == "form":
            self.form = None


def finish(code, line):
    print(line)
    print("DJANGO_FORMS_DONE")
    return code


def routes(patterns, prefix=""):
    from django.urls.resolvers import URLResolver
    for p in patterns:
        path = prefix + re.sub(r"\\[AZ]|[\^$?]", "",
                               str(p.pattern)).replace("\\", "")
        if isinstance(p, URLResolver):
            if str(p.app_name) != "admin":
                yield from routes(p.url_patterns, path)
        elif not re.search(r"[<>()\[\]*+]", path):
            yield "/" + path.lstrip("/"), "%s %s" % (path, p.name or "")


def is_connection(exc):
    seen = set()
    while exc is not None and id(exc) not in seen:
        if isinstance(exc, (ConnectionError, TimeoutError)):
            return True
        seen.add(id(exc))
        exc = exc.__cause__ or exc.__context__
    return False


def request(call, what):
    """(response, crash text). Both None when it says nothing about the site."""
    try:
        response = call()
    except Exception as exc:
        if is_connection(exc):
            return None, None
        return None, "%s crashed: %s: %s" % (
            what, type(exc).__name__, str(exc)[:400])
    if response.status_code >= 500:
        return None, "%s returned HTTP %s" % (what, response.status_code)
    return response, None


def html_of(response):
    if response is None or getattr(response, "streaming", False):
        return ""
    return response.content.decode("utf-8", "replace")


def reset_form(html):
    for form in Page(html).forms:
        shown = {n: k for n, (k, _v) in form["fields"].items()
                 if k != "hidden"}
        if (form["method"] == "post" and "password" not in shown.values()
                and any(k == "email" or re.search("mail|user", n, re.I)
                        for n, k in shown.items())):
            return form
    return None


def find_pages(client):
    from django.urls import get_resolver
    known = list(routes(get_resolver().url_patterns))
    found = [p for p, text in known
             if RESET.search(text) and not LATER.search(text)]
    for page in ["/"] + [p for p, text in known if LOGIN.search(text)]:
        response, _ = request(lambda: client.get(page, follow=True), page)
        if response is None:
            continue
        for href in Page(html_of(response)).links:
            path = urlsplit(urljoin(response.request["PATH_INFO"], href)).path
            if RESET.search(path) and not LATER.search(path):
                found.append(path)
    return list(dict.fromkeys(found))


def make_user():
    from django.contrib.auth import get_user_model
    model = get_user_model()
    values = {model.USERNAME_FIELD: USERNAME}
    if "email" in {f.name for f in model._meta.get_fields()}:
        values["email"] = EMAIL
    user = model(**values)
    user.set_password("Pr0be-pass-phrase!")
    user.save()


def check(client, mail):
    make_user()
    done = []
    for path in find_pages(client)[:5]:
        # A page that will not open is the page check's finding.
        page, _ = request(lambda: client.get(path, follow=True), path)
        form = reset_form(html_of(page))
        if form is None:
            continue
        opened = page.request["PATH_INFO"]
        target = urlsplit(urljoin(opened, form["action"])).path or opened
        data = {}
        for name, (kind, value) in form["fields"].items():
            if kind == "hidden":
                data[name] = value
            elif kind == "email" or re.search("mail", name, re.I):
                data[name] = EMAIL
            elif kind == "text":
                data[name] = USERNAME
        del mail.outbox[:]
        _, crash = request(
            lambda: client.post(target, data, follow=True),
            "submitting the form at %s for a REGISTERED user" % path)
        if crash:
            return crash, done
        for message in mail.outbox:
            body = message.body + "".join(
                str(part[0]) for part in getattr(message, "alternatives", []))
            for link in re.findall(r"https?://[^\s\"'<>]+", body):
                parts = urlsplit(unescape(link))
                if parts.hostname not in ("testserver", "example.com"):
                    continue
                url = (parts.path or "/") + (
                    "?" + parts.query if parts.query else "")
                _, crash = request(
                    lambda: client.get(url, follow=True),
                    "opening the link emailed by the form at %s" % path)
                if crash:
                    return crash, done
        done.append(path)
    return None, done


def main():
    os.environ["DJANGO_SETTINGS_MODULE"] = sys.argv[1]
    import django
    django.setup()
    from django.apps import apps
    from django.conf import settings
    if not apps.is_installed("django.contrib.auth"):
        return finish(0, "not checked: the site has no user accounts")
    for db in settings.DATABASES.values():
        if (not db.get("ENGINE", "").endswith("sqlite3")
                or (db.get("TEST") or {}).get("NAME")):
            return finish(0, "not checked: needs a throwaway SQLite database")
    settings.SECURE_SSL_REDIRECT = False
    from django.core import mail
    from django.test import Client
    from django.test.utils import (get_runner, setup_test_environment,
                                   teardown_test_environment)
    setup_test_environment()
    runner = get_runner(settings)(verbosity=0, interactive=False)
    databases = runner.setup_databases()
    try:
        crash, done = check(Client(), mail)
    finally:
        runner.teardown_databases(databases)
        teardown_test_environment()
    if crash:
        return finish(1, "FORM_CRASH: " + crash)
    return finish(0, "submitted: " + (", ".join(done) or "no such form"))


if __name__ == "__main__":
    sys.exit(main())
'''
