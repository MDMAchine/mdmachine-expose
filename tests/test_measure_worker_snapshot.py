"""Mode 03 MEASURE: the analysis worker must never read meas_.

meas_ (the whole MEASURE stimulus: burst, stepped sine, probes, THD windows) is rebuilt in
prepareToPlay(). The worker thread runs workerLoop() independently of the host's prepare/process
calls, so a host that re-prepares (rate change, buffer change) while an analysis is in flight would
have the worker read meas_.x / thdWin while prepareToPlay reallocates them. The fix: the worker
builds its own Stimulus from the mFs_ atomic snapshot (makeStimulus is deterministic from fs, the
same way modes 01/02 rebuild their reference with makeBurst(fs_)) and passes that to analyse().

Static source audit (like test_audio_thread_lockfree.py): a bare meas_ token anywhere in
workerLoop(), or an analyse() call that is not fed by an mFs_-built local stimulus, FAILS.

    python tests/test_measure_worker_snapshot.py
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
SRC = os.path.join(ROOT, "plugin", "src")

_results = []


def check(name, ok, detail=""):
    _results.append(ok)
    print("%s  %s  %s" % ("PASS" if ok else "FAIL", name, detail))


def body(text, signature):
    i = text.find(signature)
    if i < 0:
        return None, 0
    j = text.index("{", i)
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[i:k + 1], text.count("\n", 0, i) + 1
    return None, 0


def main():
    cpp = open(os.path.join(SRC, "ExposeProcessor.cpp"), encoding="utf-8").read()
    fn, line = body(cpp, "void ExposeProcessor::workerLoop(")
    if fn is None:
        check("found workerLoop", False, "function not found: the audit cannot run")
        print("0/1 checks")
        return 1

    code_lines = [(line + n, ln.split("//")[0]) for n, ln in enumerate(fn.splitlines())]
    hits = ["line %d: %s" % (n, c.strip()) for n, c in code_lines if re.search(r"\bmeas_\b", c)]
    check("workerLoop never reads meas_", not hits, "%d read(s) %s" % (len(hits), "; ".join(hits)))

    code = "\n".join(c for _, c in code_lines)
    m = re.search(r"measmode::Stimulus\s+(\w+)\s*=\s*expose::measmode::makeStimulus\s*\(\s*([^;]*)\)\s*;", code)
    local = m.group(1) if m else None
    from_atomic = bool(m and re.search(r"\bmFs_\s*\.\s*load\s*\(", m.group(2)))
    call = re.search(r"measmode::analyse\s*\(([^;]*)\)\s*;", code)
    args = [a.strip() for a in call.group(1).split(",")] if call else []
    fed = bool(local and len(args) >= 3 and args[2] == local)
    check("analyse() gets a stimulus built from the mFs_ snapshot", from_atomic and fed,
          "local=%s from_mFs=%s analyse_arg3=%s" % (local, from_atomic, args[2] if len(args) >= 3 else None))

    passed = sum(_results)
    print("%d/%d checks" % (passed, len(_results)))
    return 0 if passed == len(_results) else 1


if __name__ == "__main__":
    sys.exit(main())
