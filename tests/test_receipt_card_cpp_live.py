"""Integration test for slice 15's card half: the dark PNG Verification Receipt.

`cpp/expose/ReceiptCard.h` draws the slice 15 receipt JSON with the slice 14
CPU vector UI. Its live caller is the standalone exe
`cpp/tests/test_receipt_card.cpp`. This test:

1. compiles it with the real compiler (MSVC via vcvars64, else g++ / clang++),
2. runs it: exit 0, every check PASS, at least 32 checks,
3. rebuilds every card line in Python from the receipt JSON the exe wrote
   (chain name, latency, gain offset, response delta, THD, aliasing floor,
   stamp) and requires the exe's lines to match exactly,
4. decodes each PNG (zlib + CRC per chunk) and requires the pixels to equal the
   raw RGBA dump byte for byte (the offscreen snapshot proof),
5. checks the dark card at fixed layout points (background, accent strip,
   rules, title / stamp / per-row ink) and that the trim and null-gain cards
   differ only inside the GAIN OFFSET row,
6. checks ReceiptCard.h includes only standard headers plus Receipt.h and
   VectorUi.h.

A missing header or test source is a FAIL, not a skip.
"""
import json
import os
import re
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
HEADER = os.path.join(ROOT, "cpp", "expose", "ReceiptCard.h")
SRC = os.path.join(ROOT, "cpp", "tests", "test_receipt_card.cpp")
sys.path.insert(0, os.path.dirname(__file__))
from test_abx_cpp_live import _compile  # noqa: E402
from test_vector_ui_cpp_live import _decode_png, _px  # noqa: E402

ALLOWED_INCLUDES = {"algorithm", "cctype", "cmath", "cstdio", "string", "utility", "vector",
                    "Receipt.h", "VectorUi.h"}
BG, STRIP, RULE = (14, 15, 18), (255, 184, 0), (46, 50, 60)
LABEL, VALUE = (140, 148, 165), (220, 224, 232)
CASES = ("trim", "tanh", "recorded", "nullgain")
# Layout of ReceiptCard.h: margin 32, title cell 3, rows cell 2 at pitch 28.
W, H, TITLE_Y, RULE_TOP, ROW0_Y, PITCH, RULE_BOTTOM, STAMP_Y = 720, 323, 32, 65, 85, 28, 257, 277
DRAWABLE = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-+%/ ")


def _fmt(spec, v):
    if v is None:
        return "N-A"
    s = format(v, spec)
    if s.startswith("-") and not re.search(r"[1-9]", s):
        s = ("+" if spec.startswith("+") else "") + s[1:]
    return s


def _val(q):
    return None if q is None else q["value"]


def _name(s):
    o = "".join(c if c in DRAWABLE else " " for c in s.upper())
    return o[:38] + ".." if len(o) > 40 else o


def _expected_lines(r):
    def lat(ch):
        return f"{_fmt('.2f', _val(ch['latency_samples']))} SMP {_fmt('.3f', _val(ch['latency_ms']))} MS"

    rows = [
        ("CHAIN", _name(r["chain_name"])),
        ("LATENCY", " / ".join(lat(ch) for ch in r["match"])),
        ("GAIN OFFSET", " / ".join(f"{_fmt('+.2f', _val(ch['gain_offset']))} DB" for ch in r["residual"])),
        ("RESPONSE", " / ".join(f"MAX {_fmt('.2f', _val(ch['response_delta']['max_abs_delta']))} DB"
                                for ch in r["residual"])),
    ]
    v = r["verify"]
    if v["status"] == "measured":
        t = v["thd"]
        rows.append(("THD", f"{_fmt('.3f', _val(t['thd_pct']))}% {_fmt('.2f', _val(t['thd_db']))} DB AT "
                            f"{_fmt('.0f', _val(t['frequency']))} HZ"))
        rows.append(("ALIASING", f"{_fmt('.2f', _val(v['aliasing_floor']['worst_total']))} DBFS WORST FLOOR"))
    else:
        rows += [("THD", "NOT MEASURED"), ("ALIASING", "NOT MEASURED")]
    return (["VERIFICATION RECEIPT"] + [f"{k:<12}{val}" for k, val in rows]
            + [_name(r["stamp"])])


def _count(buf, w, y0, y1, colour, x0=32, x1=W - 32):
    return sum(_px(buf, w, x, y) == colour for y in range(y0, y1) for x in range(x0, x1))


def test_receipt_card_header_includes():
    assert os.path.exists(HEADER), f"missing {HEADER}"
    incs = re.findall(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', open(HEADER).read(), re.M)
    print(f"includes {incs}")
    bad = [i for i in incs if i not in ALLOWED_INCLUDES]
    assert incs and not bad, f"unexpected includes: {bad}"


def test_receipt_card_exe_lines_and_pngs(tmp_path):
    assert os.path.exists(HEADER) and os.path.exists(SRC), "missing ReceiptCard.h or test_receipt_card.cpp"
    exe = str(tmp_path / ("test_receipt_card.exe" if os.name == "nt" else "test_receipt_card"))
    ok, log = _compile(SRC, exe, str(tmp_path))
    assert ok, f"compile failed:\n{log[-3000:]}"
    out = tmp_path / "out"
    out.mkdir()
    r = subprocess.run([exe, str(out)], capture_output=True, text=True, timeout=600)
    print(r.stdout)
    m = re.search(r"SUMMARY (\d+)/(\d+)", r.stdout)
    assert m and r.returncode == 0, f"exe failed (rc {r.returncode}):\n{r.stdout}\n{r.stderr}"
    p, n = int(m.group(1)), int(m.group(2))
    assert p == n and n >= 32 and "FAIL" not in r.stdout

    printed = {}
    for case, idx, text in re.findall(r"^LINE (\w+) (\d+) \|(.*)\|$", r.stdout, re.M):
        printed.setdefault(case, []).append(text)

    imgs, mismatches = {}, []
    for case in CASES:
        receipt = json.loads((out / f"{case}.json").read_text())
        assert receipt["stamp"] == "MEASURED WITH MDMACHINE EXPOSE v1.0"
        want = _expected_lines(receipt)
        got = printed.get(case, [])
        mismatches += [(case, i, g, w_) for i, (g, w_) in enumerate(zip(got, want)) if g != w_]
        assert len(got) == len(want) == 8, (case, got)
        w, h, px = _decode_png(str(out / f"{case}.png"))
        raw = (out / f"{case}.rgba").read_bytes()
        assert (w, h) == (W, H) and px == raw, f"{case}: PNG pixels differ from raw dump"
        imgs[case] = px
    print("line mismatches:", mismatches)
    assert not mismatches, mismatches

    checks = {}
    for case, px in imgs.items():
        checks[f"{case}_bg"] = _px(px, W, W - 1, H - 1) == BG and _px(px, W, W // 2, 2) == BG
        checks[f"{case}_strip"] = _px(px, W, 2, H // 2) == STRIP
        checks[f"{case}_rules"] = _px(px, W, W // 2, RULE_TOP) == RULE and _px(px, W, W // 2, RULE_BOTTOM + 1) == RULE
        checks[f"{case}_title_ink"] = _count(px, W, TITLE_Y, TITLE_Y + 21, STRIP) > 400
        checks[f"{case}_stamp_ink"] = _count(px, W, STAMP_Y, STAMP_Y + 14, STRIP) > 400
        for i in range(6):
            y = ROW0_Y + i * PITCH
            checks[f"{case}_row{i}_ink"] = (_count(px, W, y, y + 14, LABEL) > 0
                                            and _count(px, W, y, y + 14, VALUE) > 0)
    # trim vs nullgain: same receipt except residual[0].gain_offset = null.
    a, b = imgs["trim"], imgs["nullgain"]
    diff_rows = sorted({y for y in range(H) if a[y * W * 4:(y + 1) * W * 4] != b[y * W * 4:(y + 1) * W * 4]})
    gain_y = ROW0_Y + 2 * PITCH
    checks["nullgain_diff_only_gain_row"] = bool(diff_rows) and all(gain_y <= y < gain_y + 14 for y in diff_rows)
    print("diff rows", diff_rows[:1], "..", diff_rows[-1:], "gain row", gain_y)
    failed = [k for k, v in checks.items() if not v]
    print(f"{len(checks) - len(failed)}/{len(checks)} pixel checks, failed {failed}")
    assert not failed, failed
