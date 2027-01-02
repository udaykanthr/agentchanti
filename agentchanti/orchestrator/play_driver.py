"""Run a pygame program and press random keys (see play_check.py).

Started by path with the project's own interpreter, so it may import nothing
from agentchanti. `play_driver.py <seconds> <entry> <copy> [<copy> ...]`: one
session for each copy, at the same time. Exit code 3 means one crashed, 4 that
the screen hardly changed in any of them.
"""
import os
import random
import subprocess
import sys
import threading
import time
import zlib


STILL = 3                                    # a menu, a board, a last screen
_frames = {"seen": set(), "shown": 0, "next": 0.0}


def _watch(pygame):
    """Count the different pictures shown. Read as each one is finished."""
    def counted(show):
        def shown(*args, **kwargs):
            result = show(*args, **kwargs)
            now = time.monotonic()
            if now >= _frames["next"]:
                _frames["next"] = now + 0.05
                try:
                    surface = pygame.display.get_surface()
                    if not surface.get_flags() & pygame.OPENGL:
                        _frames["seen"].add(zlib.crc32(
                            surface.get_buffer().raw))
                        _frames["shown"] += 1
                except (pygame.error, AttributeError, TypeError):
                    pass                     # no verdict without pictures
            return result
        return shown
    for name in ("flip", "update"):
        setattr(pygame.display, name, counted(getattr(pygame.display, name)))


def _press(pygame, seconds, rng):
    keys = [pygame.K_UP, pygame.K_DOWN, pygame.K_LEFT, pygame.K_RIGHT] * 4 + [
        pygame.K_w, pygame.K_a, pygame.K_s, pygame.K_d, pygame.K_RETURN,
        pygame.K_RETURN, pygame.K_SPACE, pygame.K_SPACE, pygame.K_r,
        pygame.K_p, pygame.K_1, pygame.K_2, pygame.K_3]
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        time.sleep(rng.uniform(0.05, 0.4))
        try:
            surface = pygame.display.get_surface()
            if surface is None:
                continue
            if rng.random() < 0.15:
                where = (rng.randrange(surface.get_width()),
                         rng.randrange(surface.get_height()))
                events = [(kind, {"pos": where, "button": 1}) for kind in
                          (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP)]
            else:
                key = rng.choice(keys)
                text = chr(key) if 32 <= key < 127 else ""
                events = [(kind, {"key": key, "mod": 0, "unicode": text,
                                  "scancode": 0})
                          for kind in (pygame.KEYDOWN, pygame.KEYUP)]
            for kind, values in events:
                pygame.event.post(pygame.event.Event(kind, values))
        except pygame.error:
            continue                         # between two windows, or closing
    still = _frames["shown"] >= 20 and len(_frames["seen"]) <= STILL
    os._exit(4 if still else 0)              # survived


def play(seconds, entry, folder, seed):
    import runpy
    import traceback
    del sys.path[0]                          # agentchanti's folder, not theirs
    import pygame
    os.chdir(folder)
    sys.argv = [entry]
    parts = entry.split("/")
    package = len(parts) > 1 and os.path.isfile(
        os.path.join(*parts[:-1], "__init__.py"))
    sys.path.insert(0, folder if package else
                    os.path.join(folder, *parts[:-1]))
    _watch(pygame)
    threading.Thread(target=_press, daemon=True, args=(
        pygame, seconds, random.Random(seed))).start()
    try:
        if package:
            runpy.run_module(".".join(parts)[:-3], run_name="__main__",
                             alter_sys=True)
        else:
            runpy.run_path(os.path.join(folder, entry), run_name="__main__")
    except (SystemExit, KeyboardInterrupt):
        os._exit(0)                          # closed by a key or a click
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(3)
    os._exit(0)


def main():
    seconds, entry, *folders = sys.argv[1:]
    if os.environ.get("PLAY_SEED"):
        play(float(seconds), entry, folders[0], int(os.environ["PLAY_SEED"]))
    running = []
    for seed, folder in enumerate(folders, 1):
        env = dict(os.environ, SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy",
                   PLAY_SEED=str(seed), PYTHONIOENCODING="utf-8")
        running.append(subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), seconds, entry, folder],
            env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE))
    codes = []
    for process in running:
        try:
            _, err = process.communicate(timeout=float(seconds) + 20)
        except subprocess.TimeoutExpired:
            process.kill()
            codes.append(None)
            continue
        codes.append(process.returncode)
        if process.returncode == 3:
            for other in running:
                other.kill()
            sys.stdout.buffer.write(err[-4000:])
            sys.stdout.flush()
            sys.exit(3)
    if codes and set(codes) == {4}:
        sys.stdout.write("SCREEN HARDLY CHANGED")
        sys.stdout.flush()
        sys.exit(4)


if __name__ == "__main__":
    main()
