"""Live test for the funnel validator card: pluginval strictness 10 on the VST3 builds and
clap-validator on the CLAP builds of EXPOSE Send and EXPOSE Return.

Build first (plugin/CMakeLists.txt), then point EXPOSE_BUILD_DIR at the build directory
(default <repo>/build/plugin). Tools come from PLUGINVAL_EXE and CLAP_VALIDATOR_EXE, else PATH.

    python tests/test_plugin_validators_live.py

Rules the checks enforce:
  * a missing binary or validator is a FAIL, not a skip;
  * pluginval must exit 0 at strictness 10 with the GUI tests on;
  * clap-validator must report zero failed or crashed tests, except the one known validator
    bug (param-conversions divides by zero on a plugin with no parameters, see KNOWN_VALIDATOR_BUG);
    that case is printed as INFO and never counted as a pass;
  * teeth: pluginval on a truncated copy of the Send DLL must exit non-zero, so a green run is not
    a validator that cannot fail.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BUILD = os.environ.get("EXPOSE_BUILD_DIR", os.path.join(ROOT, "build", "plugin"))
PLUGINVAL = os.environ.get("PLUGINVAL_EXE") or shutil.which("pluginval") or "pluginval.exe"
CLAPVAL = os.environ.get("CLAP_VALIDATOR_EXE") or shutil.which("clap-validator") or "clap-validator.exe"
PLUGINS = [("ExposeSend", "EXPOSE Send"), ("ExposeReturn", "EXPOSE Return")]
# clap-validator src/tests/plugin_instance/params.rs:82 divides by zero when the plugin has no
# parameters (EXPOSE has none). A validator bug, not a plugin defect; reported, never a pass.
KNOWN_VALIDATOR_BUG = "param-conversions"

_results = []


def check(name, ok, detail=""):
    _results.append(bool(ok))
    print("%s  %s  %s" % ("PASS" if ok else "FAIL", name, detail))
    return ok


def vst3_dir(target, product):
    return os.path.join(BUILD, target + "_artefacts", "Release", "VST3", product + ".vst3")


def clap_path(target, product):
    return os.path.join(BUILD, target + "_artefacts", "Release", "CLAP", product + ".clap")


def run_pluginval(bundle, timeout_ms=120000):
    p = subprocess.run([PLUGINVAL, "--strictness-level", "10", "--timeout-ms", str(timeout_ms), bundle],
                       capture_output=True, text=True, errors="replace", timeout=600)
    return p.returncode, p.stdout + p.stderr


def main():
    check("pluginval.exe present", os.path.isfile(PLUGINVAL), PLUGINVAL)
    check("clap-validator.exe present", os.path.isfile(CLAPVAL), CLAPVAL)
    if not all(_results):
        return finish()

    for target, product in PLUGINS:
        bundle = vst3_dir(target, product)
        if not check("%s VST3 built" % product, os.path.isdir(bundle), bundle):
            continue
        rc, out = run_pluginval(bundle)
        check("%s pluginval strictness 10 exit 0" % product, rc == 0 and "Strictness level: 10" in out,
              "exit=%d" % rc)

    # Teeth: a truncated Send DLL must fail pluginval.
    src = vst3_dir("ExposeSend", "EXPOSE Send")
    if os.path.isdir(src):
        tmp = tempfile.mkdtemp(prefix="expose_pv_teeth_")
        try:
            dst = os.path.join(tmp, "EXPOSE Send.vst3")
            shutil.copytree(src, dst)
            dll = os.path.join(dst, "Contents", "x86_64-win", "EXPOSE Send.vst3")
            full = os.path.getsize(dll)
            with open(dll, "r+b") as f:
                f.truncate(100000)
            rc, out = run_pluginval(dst, 60000)
            check("teeth: truncated Send DLL (%d -> 100000 bytes) fails pluginval" % full, rc != 0, "exit=%d" % rc)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    for target, product in PLUGINS:
        clap = clap_path(target, product)
        if not check("%s CLAP built" % product, os.path.isfile(clap), clap):
            continue
        p = subprocess.run([CLAPVAL, "validate", "--json", clap], capture_output=True, text=True,
                           errors="replace", timeout=600)
        try:
            data = json.loads(p.stdout[p.stdout.index("{"):])
        except Exception as e:  # noqa: BLE001
            check("%s clap-validator JSON parsed" % product, False, repr(e))
            continue
        bad, known = [], []
        counts = {}
        for r in data["results"]:
            group = next(iter(r["test"].values()))
            name = group["test"]
            code = r["status"]["code"]
            counts[code] = counts.get(code, 0) + 1
            if code in ("failed", "crashed"):
                (known if name == KNOWN_VALIDATOR_BUG else bad).append("%s:%s" % (name, code))
        print("INFO  %s clap-validator counts %s" % (product, counts))
        for k in known:
            print("INFO  %s known validator bug (not a pass): %s" % (product, k))
        check("%s clap-validator: no failed or crashed tests" % product, not bad, ", ".join(bad) or "0 bad")
        check("%s clap-validator ran the state tests" % product,
              any(next(iter(r["test"].values()))["test"].startswith("state-reproducibility") for r in data["results"]))
    return finish()


def finish():
    n = sum(_results)
    print("\n%d/%d checks" % (n, len(_results)))
    return 0 if n == len(_results) else 1


if __name__ == "__main__":
    sys.exit(main())
