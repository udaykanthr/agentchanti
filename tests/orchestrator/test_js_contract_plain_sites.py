"""The shipped JavaScript contract on projects that have no build step."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

import agentchanti

CONTRACT = (Path(agentchanti.__file__).parent / "contracts"
            / "js_build_contract.mjs")
pytestmark = pytest.mark.skipif(not shutil.which("node"),
                                reason="needs Node")

COPY = ("Fresh sourdough bread every morning, baked by hand in a stone oven. "
        "Open from seven until four, Tuesday to Sunday, on Mill Lane.")
CANVAS = ("const c=document.querySelector('canvas').getContext('2d');"
          "let x=0;function draw(){c.clearRect(0,0,400,400);"
          "c.fillRect(x,10,20,20);x=(x+4)%400;requestAnimationFrame(draw)}"
          "document.addEventListener('keydown',e=>{x=e.key==='a'?0:x});draw();")


def page(body, title="Site"):
    return (f"<!doctype html><html><head><title>{title}</title></head>"
            f"<body>{body}</body></html>")


def run(root, files):
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    shutil.copy(CONTRACT, root / "acceptance.contract.test.mjs")
    done = subprocess.run(["node", "acceptance.contract.test.mjs"], cwd=root,
                          capture_output=True, text=True, timeout=60)
    return done.returncode, done.stdout + done.stderr


@pytest.mark.parametrize("files", [
    {"index.html": page(f"<main><h1>Bakery</h1><p>{COPY}</p></main>")},
    {"site/index.html": page(f"<main><h1>Bakery</h1><p>{COPY}</p></main>")},
    # Built by its own script, through a module it imports.
    {"index.html": page('<div id="a"></div><script type="module" '
                        'src="app.js"></script>'),
     "app.js": "import {t} from './text.js'; document.body.append(t);",
     "text.js": f"export const t = '{COPY} {COPY}';".replace(
         COPY + " " + COPY, COPY + "' + '" + COPY)},
    # A canvas game has almost no text to count.
    {"index.html": page('<canvas width="400" height="400"></canvas>'
                        '<script src="game.js"></script>'),
     "game.js": CANVAS},
    {"index.html": page(f"<canvas></canvas><script>{CANVAS}</script>")},
    # Tests alone do not make it a program.
    {"package.json": json.dumps({"scripts": {"test": "node --test"}}),
     "index.html": page(f"<main><h1>Bakery</h1><p>{COPY}</p></main>")},
], ids=["html", "subfolder", "modules", "canvas", "inline", "with-tests"])
def test_a_working_plain_site_passes(tmp_path, files):
    code, out = run(tmp_path, files)
    assert code == 0, out


@pytest.mark.parametrize("files", [
    {"index.html": page("")},
    {"index.html": page('<div id="root"></div>')},
    {"index.html": page('<div id="root"></div><script src="gone.js">'
                        "</script>")},
    {"index.html": page('<canvas></canvas><script src="gone.js"></script>')},
    {"README.md": "nothing here"},
], ids=["empty", "shell", "missing-script", "missing-game", "no-page"])
def test_an_empty_one_still_fails(tmp_path, files):
    assert run(tmp_path, files)[0] != 0


def test_a_server_is_judged_by_the_program_its_start_script_names(tmp_path):
    server = ("const http = require('http');\nfunction handler(req, res) "
              "{\n  res.end('hello from the server');\n}\n" + "// notes\n" * 20
              + "http.createServer(handler).listen(3000);\n")
    code, out = run(tmp_path, {
        "package.json": json.dumps(
            {"scripts": {"start": "node backend/run.js"}}),
        "backend/run.js": server, "public/index.html": page("x")})
    assert code == 0 and "CLI/library" in out, out
    (tmp_path / "backend/run.js").write_text("function (")
    assert run(tmp_path, {})[0] != 0
