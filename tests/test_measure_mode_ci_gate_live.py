"""Live-caller test for the Mode 03 MEASURE CI gate (card expose-v1-mode03-measure-glue-1216-ci1-wire).

test_measure_mode_live.py skips under pytest only when no JUCE build tree is configured
(EXPOSE_BUILD_DIR unset and no ExposeMeasureTest under <repo>/build/plugin, as in a fresh CI
merge worktree); EXPOSE_BUILD_DIR set but the exe missing must still FAIL, and script mode must
still fail without a build.

The live caller of that gate is pytest itself (what CI runs in a merge worktree), so this
test copies the real tests/test_measure_mode_live.py into a hermetic temp repo (so a developer's
own build/plugin can never leak in) and drives it through a real `python -m pytest` subprocess,
reading the outcome from pytest's summary line.

MEASURE_GATE_TARGET overrides the file under test (used for teeth runs on the pre-fix file).
"""
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TARGET = os.environ.get("MEASURE_GATE_TARGET", os.path.join(HERE, "test_measure_mode_live.py"))
SKIP_REASON = "no JUCE build tree"


def _fake_repo(tmp_path):
    tests = tmp_path / "repo" / "tests"
    tests.mkdir(parents=True)
    shutil.copy(TARGET, tests / "test_measure_mode_live.py")
    return tmp_path / "repo"


def _env(**extra):
    env = {k: v for k, v in os.environ.items() if k not in ("EXPOSE_BUILD_DIR", "PYTEST_ADDOPTS")}
    env.update(extra)
    return env


def _pytest(repo, env):
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_measure_mode_live.py", "-rs", "-q", "-p", "no:cacheprovider"],
        cwd=str(repo), env=env, capture_output=True, text=True, timeout=300,
    )
    out = r.stdout + r.stderr
    lines = [ln for ln in r.stdout.splitlines() if re.search(r"\bin [\d.]+s\b", ln)]
    summary = lines[-1] if lines else ""  # pytest's final "N failed, M skipped in X.XXs" line only
    counts = {k: int(n) for n, k in re.findall(r"(\d+) (passed|failed|skipped|errors?)", summary)}
    print("rc=%d counts=%s\n%s" % (r.returncode, counts, out[-1500:]))
    return r.returncode, counts, out


def test_no_build_tree_skips_with_reason(tmp_path):
    """Fresh CI merge worktree: no EXPOSE_BUILD_DIR, no build/plugin -> 1 skipped, rc 0, reason shown."""
    repo = _fake_repo(tmp_path)
    rc, counts, out = _pytest(repo, _env())
    assert counts.get("skipped") == 1 and not counts.get("failed"), counts
    assert rc == 0, rc
    assert SKIP_REASON in out


def test_build_dir_set_but_exe_missing_still_fails(tmp_path):
    """EXPOSE_BUILD_DIR points at an empty build dir -> the test must FAIL (0/34), never skip."""
    repo = _fake_repo(tmp_path)
    empty = tmp_path / "empty_build"
    empty.mkdir()
    rc, counts, out = _pytest(repo, _env(EXPOSE_BUILD_DIR=str(empty)))
    assert counts.get("failed") == 1 and not counts.get("skipped"), counts
    assert rc == 1, rc
    assert "MEASURE live: 0/34 passed" in out


def test_script_mode_without_build_still_fails(tmp_path):
    """`python tests/test_measure_mode_live.py` with no build exits non-zero (script mode unchanged)."""
    repo = _fake_repo(tmp_path)
    r = subprocess.run([sys.executable, "tests/test_measure_mode_live.py"], cwd=str(repo), env=_env(),
                       capture_output=True, text=True, timeout=300)
    print("rc=%d\n%s" % (r.returncode, r.stdout[-600:]))
    assert r.returncode == 1
    assert "MEASURE live: 0/34 passed" in r.stdout
