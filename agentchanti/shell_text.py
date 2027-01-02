"""Rewrite command text that the platform's shell reads differently.

Measured 2027-01-01 on one run, all three over correct work:

* ``python -m unittest discover -s tests -p '*test.py'``: cmd.exe does not
  treat ``'`` as a quote, so no file matched and the check could never pass.
  The run escalated, then threw away a working build.
* ``set SDL_VIDEODRIVER=dummy && python ...``: cmd.exe keeps the space, so
  SDL was asked for a driver named ``"dummy "``.
* ``pip install pygame>=2.5.0``: every shell reads ``>`` as a redirect, which
  dropped the version limit and left a file named ``2.5.0``.

These run before the destructive-command screen, so that screen judges the
command that will really run.
"""
from __future__ import annotations

import re

_METACHARS = frozenset("><|&^\n")
#: These print or store their argument, quotes included.
_LITERAL_COMMANDS = frozenset({"echo", "rem", "set", "title", "prompt"})
#: These have their own quoting, where ``'`` already works.
_OTHER_SHELL_RE = re.compile(
    r"\b(?:powershell|pwsh)(?:\.exe)?\b|\bfor\s+/f\b", re.IGNORECASE)


def _spans(cmd: str) -> "list[tuple[bool, str]]":
    """*cmd* as (inside double quotes, text) pieces, in order."""
    out: list[tuple[bool, str]] = []
    quoted, start, i = False, 0, 0
    while i < len(cmd):
        if quoted and cmd[i] == "\\" and cmd[i + 1:i + 2] == '"':
            i += 2
            continue
        if cmd[i] == '"':
            end = i + 1 if quoted else i
            if end > start:
                out.append((quoted, cmd[start:end]))
            quoted, start = not quoted, end
        i += 1
    if start < len(cmd):
        out.append((quoted, cmd[start:]))
    return out


def _double_quoted(text: str) -> str:
    """*text* as one double-quoted Windows argument."""
    text = re.sub(r'(\\*)"', r'\1\1\\"', text)
    return '"' + re.sub(r"(\\+)$", r"\1\1", text) + '"'


def double_quote_arguments(cmd: str) -> "tuple[str, bool]":
    """*cmd* with ``'argument'`` written as ``"argument"`` for cmd.exe.

    Only a whole argument is changed: an apostrophe inside a word or inside
    double quotes is left alone, and so is the command when quotes are joined
    together (``'it'"'"'s'``). The flag says an argument holds both a double
    quote and a shell operator, which cmd.exe cannot be trusted to keep
    together, so the caller must run it without the shell or not at all.
    """
    if "'" not in cmd or _OTHER_SHELL_RE.search(cmd):
        return cmd, False
    out: list[str] = []
    risky = quoted = False
    segment = 0                      # where the current command begins in out
    i = 0
    while i < len(cmd):
        ch = cmd[i]
        if quoted:
            if ch == "\\" and cmd[i + 1:i + 2] == '"':
                out.append('\\"')
                i += 2
                continue
            quoted = ch != '"'
        elif ch == '"':
            quoted = True
        elif ch in "&|":
            segment = len(out) + 1
        elif ch == "'" and (not out or out[-1][-1] in " \t=&|"):
            word = "".join(out[segment:]).split()
            end = cmd.find("'", i + 1)
            if end != -1 and not (word and word[0].lstrip("@").lower()
                                  in _LITERAL_COMMANDS):
                if cmd[end + 1:end + 2] not in ("", *" \t\r\n&|<>);"):
                    return cmd, False
                body = cmd[i + 1:end]
                risky = risky or ('"' in body
                                  and not _METACHARS.isdisjoint(body))
                out.append(_double_quoted(body))
                i = end + 1
                continue
        out.append(ch)
        i += 1
    return "".join(out), risky


_SET_RE = re.compile(
    r"(?P<pre>^\s*|&\s*)set\s+(?P<name>\w+)=(?P<value>[^\"&|<>^\r\n]*?)"
    r"[ \t]+(?=&)", re.IGNORECASE)


def trim_set_values(cmd: str) -> str:
    """``set X=value && y`` with the value closed before the space."""
    if "set" not in cmd.lower() or "&" not in cmd:
        return cmd
    return "".join(
        text if quoted else _SET_RE.sub(
            lambda m: f'{m["pre"]}set "{m["name"]}={m["value"]}" ', text)
        for quoted, text in _spans(cmd))


_VERSION = r"\d+(?:\.(?:\d+|\*))*(?:(?:a|b|rc|\.post|\.dev)\d+)?"
_REQUIREMENT_RE = re.compile(
    r"(?<![^\s])(?P<req>[A-Za-z][\w.-]*(?:\[[\w,.-]+\])?"
    rf"(?:[<>=!~]=|[<>]){_VERSION}(?:,(?:[<>=!~]=|[<>]){_VERSION})*)"
    r"(?=\s|$|&|\||;)")
_INSTALL_RE = re.compile(
    r"\bpip3?(?:\.exe)?\"?\s+(?:install|download|wheel)\b"
    r"|\b(?:uv|poetry|pdm)\s+add\b", re.IGNORECASE)


def quote_requirements(cmd: str) -> str:
    """``pip install x>=1`` with the requirement quoted, on every platform."""
    if not (("<" in cmd or ">" in cmd) and _INSTALL_RE.search(cmd)):
        return cmd
    if "'" in cmd:                   # may already be quoted, for sh
        return cmd
    out: list[str] = []
    installing = False
    for quoted, text in _spans(cmd):
        if quoted:
            out.append(text)
            continue
        for part in re.split(r"(&&?|\|\|?|;)", text):
            if re.fullmatch(r"&&?|\|\|?|;", part):
                installing = False
            elif installing or _INSTALL_RE.search(part):
                installing = True
                part = _REQUIREMENT_RE.sub(
                    lambda m: (f'"{m["req"]}"' if set("<>") & set(m["req"])
                               else m["req"]), part)
            out.append(part)
    return "".join(out)


def for_this_shell(cmd: str, windows: bool, bypasses_shell) -> str:
    """*cmd* as this platform's shell has to be given it.

    *bypasses_shell* says whether a command is run without the shell, where
    an operator inside an argument is only text.
    """
    if windows:
        quoted, risky = double_quote_arguments(cmd)
        if quoted != cmd and (not risky or bypasses_shell(quoted)):
            cmd = quoted
        cmd = trim_set_values(cmd)
    return quote_requirements(cmd)
