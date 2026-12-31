"""A command that made the right folder in the wrong place.

Measured 2026-12-31: a CMD step declared `produces: site/pages/views.py`
and ran `python site/manage.py startapp pages` from the project root. That
writes into the current folder, so it made `pages/`, exited 0, and later
steps wrote a second, incomplete copy at `site/pages/`. The leftover won
every import made from the root, so the acceptance test judged the wrong
code and a working site ended the run unverified.

The plan's own paths say where the output belongs, so no tool is named here.
"""
from __future__ import annotations

import logging
import os
import time
from typing import Iterable, List, Set, Tuple

_logger = logging.getLogger(__name__)

# Both record absolute paths, or links, when they are created.
_IMMOVABLE = ("pyvenv.cfg", "node_modules")


def relocate_misplaced_output(produced: Iterable[str], before: Set[str],
                              declared: Iterable[str] = (),
                              root: str = ".") -> List[Tuple[str, str]]:
    """Move folders this command created to where the plan put them.

    *before* is the root's listing before the command ran and *declared* is
    every path the plan names. A folder moves only when it is new, the place
    the plan gave it is free, everything the plan expects there is in it, and
    no step wants it where it is.
    """
    produced = [p.replace("\\", "/").strip("/") for p in produced]
    declared = [d.replace("\\", "/").strip("/") for d in declared]
    moved: List[Tuple[str, str]] = []

    def at(*parts: str) -> str:
        return os.path.join(root, *parts)

    for path in produced:
        parts = path.split("/")
        if ".." in parts or os.path.exists(at(path)):
            continue
        for k in range(1, len(parts) - 1):
            lead, top = "/".join(parts[:k]), parts[k]
            dest = f"{lead}/{top}"
            if (top in before or not os.path.isdir(at(top))
                    or os.path.islink(at(top)) or not os.path.isdir(at(lead))
                    or os.path.exists(at(dest))):
                continue
            expected = [p[len(lead) + 1:] for p in produced
                        if p.startswith(dest + "/")]
            if (not all(os.path.exists(at(p)) for p in expected)
                    or any(d == top or d.startswith(top + "/")
                           for d in declared)
                    or any(os.path.exists(at(top, n)) for n in _IMMOVABLE)):
                continue
            for wait in (0.2, 0.5, None):
                try:
                    os.rename(at(top), at(dest))
                    moved.append((top, dest))
                    _logger.warning(
                        "[Misplaced] the command created %s/ but the plan "
                        "puts it at %s/ — moved it there", top, dest)
                    break
                except OSError as exc:  # an indexer may hold a file open
                    if wait is None:
                        _logger.warning("[Misplaced] %s/ belongs at %s/ but "
                                        "could not be moved: %s",
                                        top, dest, exc)
                    else:
                        time.sleep(wait)
            break
    return moved
