"""The agent's run_command refuses to start a server that never exits.

Measured 2026-09-22: five dev-server attempts in one step, each burning the
full 120s timeout, the last of which hung the pipeline for four hours.
"""
import pytest

from agentchanti.agent_tools import dev_server_reason


@pytest.mark.parametrize("cmd", [
    "cd my-app && npm run dev",
    "cd my-app && npm run dev &",
    'cd my-app && start /b npm run dev && timeout /t 6 /nobreak >nul && '
    'node -e "fetch(\'http://localhost:3000\')"',
    "npx next dev",
    "npx vite",
    "npx vite --port 3000",
    # Measured 2027-01-02: let through, and 120 seconds lost.
    "npm run build && npx vite preview --port 4173 --strictPort",
    "python manage.py runserver",
])
def test_measured_and_sibling_servers_are_refused(cmd):
    assert "build" in dev_server_reason(cmd)


@pytest.mark.parametrize("cmd", [
    "npm --prefix my-app run build",
    "cd my-app && npx next build",
    "npx vite build",
    "npx vite --version",
    "npx create-vite --template react",
    "npm create vite@latest . -- --template react",
    "npx vitest run",
    "npm test",
    "npm start",                      # a CLI's start script exits
    "node -e \"console.log('npm run dev is refused')\"",
])
def test_commands_that_exit_are_left_alone(cmd):
    assert dev_server_reason(cmd) is None


# Measured 2026-11-20, verbatim from the run's log: a gate asserting the
# README documents `npm run dev` was refused 8 times and the run failed.
README_GATE = (
    "node -e \"const a=require('node:assert/strict'),s=require('node:fs')"
    ".readFileSync('README.md','utf8'); for(const value of ['npm install',"
    "'npm run dev','npm run build','npm test','demo@example.com',"
    "'demo-password','sessionStorage']) a.ok(s.includes(value),value)\"")


@pytest.mark.parametrize("cmd", [
    README_GATE,
    "node --input-type=module -e \"import fs from 'node:fs'; "
    "if (!fs.readFileSync('README.md','utf8').includes('npx vite')) "
    "process.exit(1)\"",
    "python -c \"assert 'uvicorn app:app' in open('README.md').read()\"",
    "node -e \"console.log(\\\"npm run dev\\\")\"",       # cmd.exe \" escapes
    "npm run build && node -e \"require('fs').readFileSync('README.md')"
    ".includes('npm run preview')\"",
])
def test_a_server_named_inside_a_script_is_not_a_server(cmd):
    assert dev_server_reason(cmd) is None


@pytest.mark.parametrize("cmd", [
    'cmd /c "npm run dev"',                    # a shell payload IS a command
    'bash -c "cd my-app && npm run dev"',
    "node -e \"console.log(1)\" && npm run dev",  # outside the payload
    "npm run dev && node -e \"fetch('http://localhost:5173')\"",
])
def test_a_server_outside_the_script_is_still_refused(cmd):
    assert dev_server_reason(cmd) is not None


@pytest.mark.parametrize("command", [
    "npm install react react-dom && npm install --save-dev vite",
    "npm i -D nodemon", "yarn add vite", "pnpm add -D vite && npm run build"])
def test_installing_a_server_is_not_starting_one(command):
    from agentchanti.agent_tools import dev_server_reason
    assert dev_server_reason(command) is None


@pytest.mark.parametrize("command", [
    "npm install && vite", "npm install vite && npx vite",
    "npm ci; npm run dev"])
def test_starting_one_after_an_install_is_still_refused(command):
    from agentchanti.agent_tools import dev_server_reason
    assert dev_server_reason(command)
