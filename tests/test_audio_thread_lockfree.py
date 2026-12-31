"""Static audit for slice 7 item 2: nothing on EXPOSE's audio-thread path may block.

processBlock() and startCapture() (called from it) must not take a lock, wait on a condition
variable, notify one, or sleep, and the job handoff to the analysis worker must be atomic flags.
This is a source audit, not a dynamic proof: the dynamic side is the repeated-handoff stress in
plugin/test/DifferenceModeTest.cpp. Blocking tokens inside processBlock/startCapture, or a
mutex / condition_variable member left in the processor header, FAIL the audit.

    python tests/test_audio_thread_lockfree.py
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
SRC = os.path.join(ROOT, "plugin", "src")

BLOCKING = [
    r"std::mutex", r"lock_guard", r"unique_lock", r"scoped_lock", r"shared_lock",
    r"condition_variable", r"\bcv_\b", r"\.lock\s*\(", r"\.wait\s*\(", r"\.wait_for\s*\(",
    r"notify_(one|all)", r"sleep_for", r"sleep_until", r"yield\s*\(",
]

_results = []


def check(name, ok, detail=""):
    _results.append(ok)
    print("%s  %s  %s" % ("PASS" if ok else "FAIL", name, detail))


def body(text, signature):
    """Text of the function whose definition line starts with `signature` (brace matched)."""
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
    hdr = open(os.path.join(SRC, "ExposeProcessor.h"), encoding="utf-8").read()

    for sig in ("void ExposeProcessor::processBlock(", "void ExposeProcessor::startCapture("):
        fn, line = body(cpp, sig)
        if fn is None:
            check("found %s" % sig, False, "function not found: the audit cannot run")
            continue
        hits = []
        for n, ln in enumerate(fn.splitlines()):
            code = ln.split("//")[0]
            for pat in BLOCKING:
                if re.search(pat, code):
                    hits.append("line %d: %s" % (line + n, ln.strip()))
                    break
        check("%s has no blocking primitive" % sig.split("::")[1].rstrip("("), not hits,
              "%d hit(s) %s" % (len(hits), "; ".join(hits)))

    for tok in ("#include <mutex>", "#include <condition_variable>", "std::mutex mx_", "std::condition_variable"):
        check("header has no '%s'" % tok, tok not in hdr, "")
    check("job handoff flags are std::atomic<bool>",
          re.search(r"std::atomic<bool>[^;]*\bjob_\b", hdr) is not None and
          re.search(r"std::atomic<bool>[^;]*\bbusy_\b", hdr) is not None and
          re.search(r"std::atomic<bool>[^;]*\bquit_\b", hdr) is not None, "job_, busy_, quit_")

    passed = sum(_results)
    print("%d/%d checks" % (passed, len(_results)))
    return 0 if passed == len(_results) else 1


if __name__ == "__main__":
    sys.exit(main())
