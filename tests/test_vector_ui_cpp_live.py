"""Integration test for slice 14, the CPU-rendered C++ vector UI.

`cpp/expose/VectorUi.h` is header-only with no plugin target yet, so its live
caller is the standalone exe `cpp/tests/test_vector_ui.cpp`. This test:

1. compiles it with the real compiler (MSVC via vcvars64, else g++ / clang++),
2. runs it: exit 0, every check PASS, at least 16 checks,
3. decodes each PNG it wrote here in Python (zlib + CRC per chunk) and requires
   the pixels to equal the raw RGBA dump byte for byte,
4. checks theme colours at fixed points of the decoded renders (bar, badge,
   drawer open vs closed, 2x render),
5. checks the header pulls in only standard C++ headers (no GPU API, no OS
   window, no font file).

A missing header or test source is a FAIL, not a skip.
"""
import os
import re
import struct
import subprocess
import sys
import zlib

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
HEADER = os.path.join(ROOT, "cpp", "expose", "VectorUi.h")
SRC = os.path.join(ROOT, "cpp", "tests", "test_vector_ui.cpp")
sys.path.insert(0, os.path.dirname(__file__))
from test_abx_cpp_live import _compile  # noqa: E402

STD_HEADERS = {"algorithm", "array", "cmath", "cstdint", "cstdio", "string", "utility", "vector"}
BG, BAR, ACCENT, DRAWER = (14, 15, 18), (22, 24, 29), (255, 184, 0), (30, 33, 41)


def _decode_png(path):
    data = open(path, "rb").read()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", "bad signature"
    pos, idat, ihdr, types = 8, b"", None, []
    while pos < len(data):
        (n,) = struct.unpack(">I", data[pos:pos + 4])
        typ, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + n]
        (crc,) = struct.unpack(">I", data[pos + 8 + n:pos + 12 + n])
        assert zlib.crc32(typ + body) & 0xFFFFFFFF == crc, f"bad CRC in {typ!r}"
        types.append(typ)
        if typ == b"IHDR":
            ihdr = struct.unpack(">IIBBBBB", body)
        elif typ == b"IDAT":
            idat += body
        pos += 12 + n
    assert types[0] == b"IHDR" and types[-1] == b"IEND"
    w, h, depth, ctype = ihdr[:4]
    assert (depth, ctype) == (8, 6)
    raw = zlib.decompress(idat)
    assert len(raw) == h * (w * 4 + 1)
    rows = [raw[y * (w * 4 + 1):(y + 1) * (w * 4 + 1)] for y in range(h)]
    assert all(r[0] == 0 for r in rows), "filter byte not 0"
    return w, h, b"".join(r[1:] for r in rows)


def _px(buf, w, x, y):
    i = (y * w + x) * 4
    return tuple(buf[i:i + 3])


def test_header_is_std_only():
    assert os.path.exists(HEADER), f"missing {HEADER}"
    incs = re.findall(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', open(HEADER).read(), re.M)
    bad = [i for i in incs if i not in STD_HEADERS]
    print(f"includes {incs}")
    assert incs and not bad, f"non-standard includes: {bad}"


def test_vector_ui_exe_and_pngs(tmp_path):
    assert os.path.exists(HEADER) and os.path.exists(SRC), "missing VectorUi.h or test_vector_ui.cpp"
    exe = str(tmp_path / ("test_vector_ui.exe" if os.name == "nt" else "test_vector_ui"))
    ok, log = _compile(SRC, exe, str(tmp_path))
    assert ok, f"compile failed:\n{log[-3000:]}"
    out = tmp_path / "out"
    out.mkdir()
    r = subprocess.run([exe, str(out)], capture_output=True, text=True, timeout=300)
    print(r.stdout)
    m = re.search(r"SUMMARY (\d+)/(\d+)", r.stdout)
    assert m and r.returncode == 0, f"exe failed (rc {r.returncode}):\n{r.stdout}\n{r.stderr}"
    p, n = int(m.group(1)), int(m.group(2))
    assert p == n and n >= 16 and "FAIL" not in r.stdout

    imgs = {}
    for name, (ew, eh) in {"ui_closed_s1": (720, 400), "ui_open_s1": (720, 400), "ui_open_s2": (1440, 800)}.items():
        w, h, px = _decode_png(str(out / f"{name}.png"))
        raw = (out / f"{name}.rgba").read_bytes()
        assert (w, h) == (ew, eh) and px == raw, f"{name}: PNG pixels differ from raw dump"
        imgs[name] = (w, px)
    w, closed = imgs["ui_closed_s1"]
    _, opened = imgs["ui_open_s1"]
    w2, big = imgs["ui_open_s2"]
    checks = {
        "bar": _px(closed, w, 360, 4) == BAR,
        "body_bg": _px(closed, w, 300, 300) == BG,
        "badge_accent": _px(closed, w, 20, 28) == ACCENT,
        "drawer_closed": _px(closed, w, 560, 228) == BG,
        "drawer_open": _px(opened, w, 560, 228) == DRAWER,
        "drawer_border": _px(opened, w, 400, 300) == ACCENT,
        "s2_badge_accent": _px(big, w2, 40, 56) == ACCENT,
        "s2_drawer_open": _px(big, w2, 1120, 456) == DRAWER,
    }
    print(checks)
    assert all(checks.values()), checks
