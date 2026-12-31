"""Slice 2 clean-room gate, wired as shipped: documented install, default paths.

test_cleanroom_gate_git.py drives real commits but overrides every path the
hooks resolve (absolute hooksPath, CLEANROOM_GATE, CLEANROOM_HASHES). This file
drives the gate the way a clone of this repo actually gets it:

1. Clone this repo (a fresh repo holding a snapshot of the tree under test,
   so an uncommitted CI merge result is what gets tested), run the one
   documented install step
   (`git config core.hooksPath tools/hooks`, relative), and leave
   CLEANROOM_GATE / CLEANROOM_HASHES unset so the hooks resolve
   `$top/tools/cleanroom_gate.py` and `$top/tools/cleanroom_blocklist.json`
   on their own. The clone's blocklist is rebuilt in place (same default path)
   from invented nonsense words, so a planted leak can be tested without
   knowing the real private terms.
2. Run the gate with no arguments on this repo itself, so every suite run
   fails closed if the real tree or history carries a blocked term.

Only PYTHON is passed, because a bare `python` may not be on PATH (Windows
venv shells); the hooks' own default for it is untouched.

Run with `pytest -s` to see exit codes and commit counts.
"""
import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
GATE = os.path.join(ROOT, "tools", "cleanroom_gate.py")
# Built at runtime: the clone ships this very file, so a literal term here
# would make the clone's own tree trip its rebuilt blocklist on every commit.
LEAK_WORD = "Blorp" + "tane"
LEAK_PHRASE = "wexel " + "quan" + "dry"  # tokens are [a-z0-9]+: keep no two adjacent
TERMS = [LEAK_WORD, LEAK_PHRASE.replace(" ", "_")]


def _git(repo, *args, env=None, check=True):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True,
                          text=True, check=check, env=env)


def _count(repo):
    r = _git(repo, "rev-list", "--count", "HEAD", check=False)
    return int(r.stdout.strip()) if r.returncode == 0 else 0


def _hook_env():
    env = {k: v for k, v in os.environ.items()
           if k not in ("CLEANROOM_GATE", "CLEANROOM_HASHES")}
    env["PYTHON"] = sys.executable.replace("\\", "/")
    return env


def _snapshot_tree(dst, root=ROOT):
    """Commit this checkout's tracked files, as they are on disk, into a fresh
    repo at dst. A plain `git clone ROOT` only carries ROOT's committed HEAD; a
    CI merge result (`git merge --no-commit`) or a dirty tree would then test
    a clone without the gate files and fail for the wrong reason."""
    ls = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "--cached"],
                        check=True, capture_output=True)
    rels = sorted({p.decode("utf-8") for p in ls.stdout.split(b"\0") if p})
    subprocess.run(["git", "init", "-q", str(dst)], check=True, capture_output=True)
    for rel in rels:
        src = os.path.join(str(root), rel)
        if not os.path.isfile(src):  # staged deletion or submodule: not in the tree
            continue
        out = os.path.join(str(dst), rel)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        shutil.copy2(src, out)  # keeps the hooks' exec bit where the OS has one
    _git(dst, "config", "user.email", "t@example.invalid")
    _git(dst, "config", "user.name", "t")
    _git(dst, "config", "commit.gpgsign", "false")
    _git(dst, "add", "-A")
    _git(dst, "commit", "-q", "--no-verify", "-m", "snapshot of the tree under test")



def test_snapshot_carries_the_uncommitted_tree(tmp_path):
    """CI tests a `git merge --no-commit` result: the gate is staged, not
    committed, and a tracked file differs from HEAD. A plain `git clone` of
    that checkout drops both; the snapshot must carry the tree as it is on disk."""
    src = tmp_path / "src"
    _git(tmp_path, "init", "-q", str(src))
    for k, v in (("user.email", "t@example.invalid"), ("user.name", "t"),
                 ("commit.gpgsign", "false")):
        _git(src, "config", k, v)
    (src / "kept.txt").write_text("head\n")
    _git(src, "add", "kept.txt")
    _git(src, "commit", "-q", "--no-verify", "-m", "base")
    (src / "tools").mkdir()
    (src / "tools" / "staged_gate.py").write_text("print('gate')\n")
    (src / "kept.txt").write_text("merge result\n")
    _git(src, "add", "tools/staged_gate.py", "kept.txt")  # staged, never committed
    dst = tmp_path / "snap"
    _snapshot_tree(dst, root=src)
    staged = dst / "tools" / "staged_gate.py"
    kept = (dst / "kept.txt").read_text() if (dst / "kept.txt").is_file() else None
    print(f"[snapshot] staged_gate shipped={staged.is_file()} kept.txt={kept!r} "
          f"commits={_count(dst)}")
    assert staged.is_file(), "staged-but-uncommitted file missing from the snapshot"
    assert kept == "merge result\n", "snapshot carried HEAD, not the tree on disk"
    assert _git(dst, "status", "--porcelain").stdout == "", "snapshot left dirty"
    assert _count(dst) == 1


@pytest.fixture
def clone(tmp_path):
    """A clone of this repo's tree under test with the hooks installed as the docs say."""
    dst = tmp_path / "clone"
    _snapshot_tree(dst)
    _git(dst, "config", "core.hooksPath", "tools/hooks")  # documented install
    terms = tmp_path / "private_terms.txt"
    terms.write_text("\n".join(TERMS) + "\n")
    gate = dst / "tools" / "cleanroom_gate.py"
    blocklist = dst / "tools" / "cleanroom_blocklist.json"
    assert gate.is_file() and blocklist.is_file(), "gate not shipped in the clone"
    r = subprocess.run([sys.executable, str(gate), "build", "--terms", str(terms),
                        "--out", str(blocklist), "--repo", str(dst)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return dst


def _commit(repo, name, body, msg):
    (repo / name).write_text(body)
    _git(repo, "add", name)
    before = _count(repo)
    r = _git(repo, "commit", "-m", msg, env=_hook_env(), check=False)
    after = _count(repo)
    out = r.stdout + r.stderr
    print(f"[clone commit {name!r} msg={msg!r}] exit={r.returncode} "
          f"commits {before}->{after}\n{out}")
    return r.returncode, before, after, out


def test_documented_install_rejects_leaked_file(clone):
    rc, before, after, out = _commit(clone, "leak.py", f"x = {LEAK_WORD}()\n", "add helper")
    assert "cleanroom gate:" in out, "hooks did not run from relative hooksPath"
    assert rc != 0
    assert after == before
    assert "leak.py:1: blocked term" in out


def test_documented_install_rejects_leaked_message(clone):
    rc, before, after, out = _commit(clone, "ok.py", "y = 1\n", f"port the {LEAK_PHRASE}")
    assert rc != 0
    assert after == before
    assert "pending message line 1" in out


def test_documented_install_clean_commit_lands(clone):
    rc, before, after, out = _commit(clone, "ok.py", "y = 1\n", "add constant")
    assert rc == 0, out
    assert after == before + 1
    assert out.count(", 0 hits") == 2, "expected pre-commit and commit-msg both clean"


def test_this_repo_passes_its_own_gate():
    """No arguments: the hook's defaults, against the real blocklist."""
    assert os.path.isfile(GATE), "tools/cleanroom_gate.py missing"
    r = subprocess.run([sys.executable, GATE, "check"], capture_output=True, text=True,
                       cwd=ROOT)
    print(f"[self check] exit={r.returncode}\n{r.stdout}{r.stderr}")
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.rstrip().endswith(" 0 hits")
    assert " 0 blocked terms" not in r.stdout, "real blocklist is empty"
