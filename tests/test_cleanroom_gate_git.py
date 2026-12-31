"""Slice 2 clean-room gate, live entrypoint: a real `git commit`.

The gate's live caller is git itself, through `core.hooksPath tools/hooks`.
These tests point a throwaway repo's hooksPath at this repo's tools/hooks and
run real `git commit` calls, so git (not the test) decides whether the
pre-commit and commit-msg hooks run and whether the commit lands. Planted terms
are invented nonsense words, built into a hash file kept in pytest's tmp_path.

Run with `pytest -s` to see exit codes and HEAD counts.
"""
import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
GATE = os.path.join(ROOT, "tools", "cleanroom_gate.py")
HOOKS = os.path.join(ROOT, "tools", "hooks")
TERMS = ["Zorblaxium", "quux_vortel"]


def _git(repo, *args, env=None, check=True):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True,
                          text=True, check=check, env=env)


def _commit_count(repo):
    r = _git(repo, "rev-list", "--count", "HEAD", check=False)
    return int(r.stdout.strip()) if r.returncode == 0 else 0


@pytest.fixture
def hooked(tmp_path):
    """A repo with one clean commit whose hooksPath is this repo's tools/hooks."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.invalid")
    _git(repo, "config", "user.name", "t")
    _git(repo, "config", "commit.gpgsign", "false")
    (repo / "dsp.py").write_text("def biquad(x):\n    return x\n")
    _git(repo, "add", "dsp.py")
    _git(repo, "commit", "-q", "-m", "add biquad")  # before hooks are on
    terms = tmp_path / "private_terms.txt"
    terms.write_text("\n".join(TERMS) + "\n")
    hashes = tmp_path / "blocklist.json"
    r = subprocess.run([sys.executable, GATE, "build", "--terms", str(terms),
                        "--out", str(hashes), "--repo", str(repo)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    _git(repo, "config", "core.hooksPath", HOOKS.replace("\\", "/"))
    env = dict(os.environ, PYTHON=sys.executable.replace("\\", "/"),
               CLEANROOM_GATE=GATE.replace("\\", "/"),
               CLEANROOM_HASHES=str(hashes).replace("\\", "/"))
    return repo, env


def _only_hook(repo, tmp_path, name):
    """Point hooksPath at a dir holding a copy of just one of the real hooks."""
    d = tmp_path / f"only-{name}"
    d.mkdir()
    shutil.copy2(os.path.join(HOOKS, name), d / name)
    _git(repo, "config", "core.hooksPath", str(d).replace("\\", "/"))


def _try_commit(repo, env, name, body, msg):
    (repo / name).write_text(body)
    _git(repo, "add", name, env=env)
    before = _commit_count(repo)
    r = _git(repo, "commit", "-m", msg, env=env, check=False)
    after = _commit_count(repo)
    print(f"[git commit {name!r} msg={msg!r}] exit={r.returncode} "
          f"commits {before}->{after}\n{r.stdout}{r.stderr}")
    return r, before, after


def test_git_commit_with_leaked_file_is_rejected(hooked):
    repo, env = hooked
    r, before, after = _try_commit(repo, env, "leak.py", "x = Zorblaxium()\n", "add helper")
    assert r.returncode != 0
    assert after == before == 1
    assert "1 hits" in r.stdout + r.stderr


def test_git_commit_with_leaked_message_is_rejected(hooked):
    repo, env = hooked
    r, before, after = _try_commit(repo, env, "ok.py", "y = 1\n", "port the quux-vortel filter")
    assert r.returncode != 0
    assert after == before == 1
    assert "pending message line 1" in r.stdout + r.stderr


def test_clean_git_commit_lands(hooked):
    repo, env = hooked
    r, before, after = _try_commit(repo, env, "ok.py", "y = 1\n", "add constant")
    assert r.returncode == 0, r.stderr
    assert after == before + 1 == 2
    assert "0 hits" in r.stdout + r.stderr


@pytest.mark.parametrize("hook", ["pre-commit", "commit-msg"])
def test_each_hook_alone_rejects_leaked_file(hooked, tmp_path, hook):
    """Either hook on its own stops a leaked file (commit-msg rescans the tree)."""
    repo, env = hooked
    _only_hook(repo, tmp_path, hook)
    r, before, after = _try_commit(repo, env, "leak.py", "x = Zorblaxium()\n", "add helper")
    assert r.returncode != 0
    assert after == before == 1


def test_commit_msg_hook_alone_rejects_leaked_message(hooked, tmp_path):
    repo, env = hooked
    _only_hook(repo, tmp_path, "commit-msg")
    r, before, after = _try_commit(repo, env, "ok.py", "y = 1\n", "wire quux vortel in")
    assert r.returncode != 0
    assert after == before == 1


@pytest.mark.parametrize("hook", ["pre-commit", "commit-msg"])
def test_hook_is_committed_executable(hook):
    """git skips a non-executable hook on Linux and macOS without a word."""
    r = _git(ROOT, "ls-files", "-s", f"tools/hooks/{hook}", check=False)
    mode = r.stdout.split()[0] if r.stdout.strip() else "absent"
    print(f"[index mode] tools/hooks/{hook} = {mode}")
    assert mode == "100755"
