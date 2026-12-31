"""Slice 2 clean-room gate tests.

Every test builds its own throwaway git repo and its own synthetic term list in
pytest's tmp_path, so no real blocklisted term is ever written into this
repository. The planted terms below are invented nonsense words.

Run with `pytest -s` to see the printed exit codes and hit counts.
"""
import json
import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
GATE = os.path.join(ROOT, "tools", "cleanroom_gate.py")

# Invented terms: one single token, one snake_case pair, one camelCase name,
# one private-looking path. None of them mean anything.
TERMS = ["Zorblaxium", "quux_vortel", "FrobnicateHeader", r"Q:\Hidden\Plinth_Vaultz"]


def _git(repo, *args, check=True):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True,
                          text=True, check=check)


def _posix_sh():
    """The sh git itself uses for hooks. A venv launched from PowerShell (as CI
    is) has no `sh` on PATH, so fall back to Git for Windows' bundled sh."""
    found = shutil.which("sh")
    if found:
        return found
    exec_path = subprocess.run(["git", "--exec-path"], capture_output=True,
                               text=True, check=True).stdout.strip()
    git_root = os.path.normpath(os.path.join(exec_path, "..", "..", ".."))
    for rel in (("bin", "sh.exe"), ("usr", "bin", "sh.exe")):
        cand = os.path.join(git_root, *rel)
        if os.path.isfile(cand):
            return cand
    raise RuntimeError(f"no POSIX sh on PATH or under {git_root}")


def _gate(*args, cwd=None):
    r = subprocess.run([sys.executable, GATE, *map(str, args)], capture_output=True,
                       text=True, cwd=cwd)
    print(f"[gate {' '.join(map(str, args[:1]))}] exit={r.returncode}\n{r.stdout}{r.stderr}")
    return r


@pytest.fixture
def setup(tmp_path):
    """A clean repo with one commit plus a hash file built from TERMS kept outside it."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.invalid")
    _git(repo, "config", "user.name", "t")
    (repo / "dsp.py").write_text("def biquad(x):\n    return x  # RBJ cookbook\n")
    _git(repo, "add", "dsp.py")
    _git(repo, "commit", "-q", "-m", "add biquad")
    private = tmp_path / "private"
    private.mkdir()
    terms = private / "terms.txt"
    terms.write_text("# comment line\n" + "\n".join(TERMS) + "\n\n")
    hashes = repo / "tools" / "cleanroom_blocklist.json"
    r = _gate("build", "--terms", terms, "--out", hashes, "--repo", repo)
    assert r.returncode == 0, r.stderr
    return repo, terms, hashes


def _check(repo, hashes, *extra):
    return _gate("check", "--repo", repo, "--hashes", hashes, *extra)


def test_clean_tree_passes(setup):
    repo, _, hashes = setup
    r = _check(repo, hashes)
    assert r.returncode == 0
    assert "0 hits" in r.stdout


@pytest.mark.parametrize("planted", [
    "x = Zorblaxium()\n",                     # single token, other case
    "from quux_vortel import thing\n",        # snake_case pair
    "#include \"FrobnicateHeader.h\"\n",      # header name
    "see q:/hidden/plinth_vaultz/src\n",        # path, other separators and case
    "QUUX-VORTEL\n",                          # pair with a different separator
])
def test_planted_term_in_file_fails(setup, planted):
    repo, _, hashes = setup
    (repo / "leak.txt").write_text("harmless line\n" + planted)
    r = _check(repo, hashes)
    assert r.returncode == 1
    assert "leak.txt:2" in r.stdout


def test_planted_term_in_path_fails(setup):
    repo, _, hashes = setup
    (repo / "zorblaxium_notes.md").write_text("nothing here\n")
    r = _check(repo, hashes)
    assert r.returncode == 1
    assert "zorblaxium_notes.md" in r.stdout


def test_planted_term_in_commit_message_fails(setup):
    repo, _, hashes = setup
    (repo / "b.txt").write_text("ok\n")
    _git(repo, "add", "b.txt")
    _git(repo, "commit", "-q", "-m", "port the Zorblaxium filter")
    r = _check(repo, hashes)
    assert r.returncode == 1
    assert "commit " in r.stdout


def test_pending_message_file_fails(setup, tmp_path):
    repo, _, hashes = setup
    msg = tmp_path / "COMMIT_EDITMSG"
    msg.write_text("wire quux vortel in\n")
    r = _check(repo, hashes, "--message-file", msg)
    assert r.returncode == 1


def test_hash_file_contains_no_plaintext(setup):
    _, _, hashes = setup
    text = hashes.read_text().lower()
    data = json.loads(text)
    leaked = [w for t in TERMS for w in t.lower().replace("\\", " ").replace(":", " ")
              .replace("_", " ").split() if len(w) > 2 and w in text]
    print(f"hash entries={len(data['hashes'])} leaked_fragments={leaked}")
    assert leaked == []
    assert len(data["hashes"]) == len(TERMS)
    assert all(len(h) == 64 and all(c in "0123456789abcdef" for c in h) for h in data["hashes"])
    assert len(data["salt"]) >= 32


def test_salt_changes_every_hash(setup, tmp_path):
    repo, terms, hashes = setup
    other = tmp_path / "other.json"
    assert _gate("build", "--terms", terms, "--out", other, "--repo", repo).returncode == 0
    a, b = json.loads(hashes.read_text()), json.loads(other.read_text())
    assert a["salt"] != b["salt"]
    assert set(a["hashes"]).isdisjoint(b["hashes"])


def test_missing_or_broken_hash_file_fails_closed(setup, tmp_path):
    repo, _, hashes = setup
    assert _check(repo, tmp_path / "nope.json").returncode == 1
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert _check(repo, bad).returncode == 1
    empty = tmp_path / "empty.json"
    empty.write_text(json.dumps({"salt": "ab" * 16, "max_ngram": 1, "hashes": []}))
    assert _check(repo, empty).returncode == 1


def test_build_refuses_term_list_inside_repo(setup):
    repo, terms, hashes = setup
    inside = repo / "terms.txt"
    inside.write_text(terms.read_text())
    r = _gate("build", "--terms", inside, "--out", hashes, "--repo", repo)
    assert r.returncode == 1


def test_this_repo_passes_its_own_gate():
    hashes = os.path.join(ROOT, "tools", "cleanroom_blocklist.json")
    r = _gate("check", "--repo", ROOT, "--hashes", hashes)
    assert r.returncode == 0


def test_pre_commit_hook_runs_the_gate(setup):
    repo, _, hashes = setup
    hook = os.path.join(ROOT, "tools", "hooks", "pre-commit")
    assert os.path.isfile(hook)
    (repo / "leak.txt").write_text("Zorblaxium\n")
    # PYTHON pins the hook to this interpreter (forward slashes for MSYS sh): CI runs
    # pytest from a venv whose PATH may have no bare `python`, and the hook would
    # then exit 127. _posix_sh() finds Git for Windows' sh when sh is not on PATH.
    env = dict(os.environ, PYTHON=sys.executable.replace("\\", "/"),
               CLEANROOM_GATE=GATE, CLEANROOM_HASHES=str(hashes))
    r = subprocess.run([_posix_sh(), hook], cwd=repo, capture_output=True, text=True, env=env)
    print(f"[hook] exit={r.returncode}\n{r.stdout}{r.stderr}")
    assert r.returncode == 1
    assert "leak.txt:1" in r.stdout  # the gate itself blocked it, not a hook/shell error
