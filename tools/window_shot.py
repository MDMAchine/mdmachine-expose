"""Launch a built Standalone, capture its real top-level window, write PNGs, close it.

Windows only, standard library only (ctypes). The capture is the OS window
content (PrintWindow with PW_RENDERFULLCONTENT), not an in-process render, so it
proves the compiled binary really drew its editor.

    python tools/window_shot.py "<path to EXPOSE Send.exe>" OUT_PREFIX [--about]

Writes OUT_PREFIX_closed.png and, with --about, OUT_PREFIX_about.png after a
posted click on the ABOUT link. Only the process this script started is closed.
"""
import ctypes
import os
import struct
import subprocess
import sys
import time
import zlib
from ctypes import wintypes

EDITOR_W, EDITOR_H = 720, 360
ABOUT_CLICK = (667, 28)  # centre of the ABOUT link in editor coordinates at 1x (layoutUi)

user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32


def _dpi_aware():
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:  # noqa: BLE001
        user32.SetProcessDPIAware()


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG), ("biHeight", wintypes.LONG),
                ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
                ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG),
                ("biYPelsPerMeter", wintypes.LONG), ("biClrUsed", wintypes.DWORD),
                ("biClrImportant", wintypes.DWORD)]


def _windows_of(pid):
    found = []
    cb_t = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def cb(hwnd, _):
        p = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(p))
        if p.value == pid and user32.IsWindowVisible(hwnd):
            found.append(hwnd)
        return True

    user32.EnumWindows(cb_t(cb), 0)
    return found


def _client_size(hwnd):
    r = wintypes.RECT()
    user32.GetClientRect(hwnd, ctypes.byref(r))
    return r.right - r.left, r.bottom - r.top


def find_main_window(pid, timeout=30.0):
    end = time.time() + timeout
    while time.time() < end:
        best = None
        for h in _windows_of(pid):
            w, hgt = _client_size(h)
            if w >= EDITOR_W and hgt >= EDITOR_H and (best is None or w * hgt > best[1]):
                best = (h, w * hgt)
        if best:
            return best[0]
        time.sleep(0.25)
    raise RuntimeError("no editor window appeared for pid %d within %.0f s" % (pid, timeout))


def capture(hwnd):
    """Return (width, height, rgb bytes) of the window's client area."""
    w, h = _client_size(hwnd)
    hdc = user32.GetDC(hwnd)
    mdc = gdi32.CreateCompatibleDC(hdc)
    bmp = gdi32.CreateCompatibleBitmap(hdc, w, h)
    old = gdi32.SelectObject(mdc, bmp)
    # PW_CLIENTONLY (1) | PW_RENDERFULLCONTENT (2)
    ok = user32.PrintWindow(hwnd, mdc, 3)
    bi = BITMAPINFOHEADER()
    bi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
    bi.biWidth, bi.biHeight, bi.biPlanes, bi.biBitCount, bi.biCompression = w, -h, 1, 32, 0
    buf = ctypes.create_string_buffer(w * h * 4)
    gdi32.GetDIBits(mdc, bmp, 0, h, buf, ctypes.byref(bi), 0)
    gdi32.SelectObject(mdc, old)
    gdi32.DeleteObject(bmp)
    gdi32.DeleteDC(mdc)
    user32.ReleaseDC(hwnd, hdc)
    if not ok:
        raise RuntimeError("PrintWindow failed")
    bgra = buf.raw
    rgb = bytearray(w * h * 3)
    rgb[0::3] = bgra[2::4]
    rgb[1::3] = bgra[1::4]
    rgb[2::3] = bgra[0::4]
    return w, h, bytes(rgb)


def write_png(path, w, h, rgb):
    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    raw = b"".join(b"\x00" + rgb[y * w * 3:(y + 1) * w * 3] for y in range(h))
    data = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
    with open(path, "wb") as f:
        f.write(data)


def read_png_rgb(path):
    """Decode a PNG this tool wrote (8-bit RGB, filter 0). Returns (w, h, rgb)."""
    with open(path, "rb") as f:
        b = f.read()
    assert b[:8] == b"\x89PNG\r\n\x1a\n"
    pos, idat, w = 8, b"", 0
    while pos < len(b):
        n, t = struct.unpack(">I4s", b[pos:pos + 8])
        d = b[pos + 8:pos + 8 + n]
        if t == b"IHDR":
            w, h, depth, ctype = struct.unpack(">IIBB", d[:10])
            assert depth == 8 and ctype == 2
        elif t == b"IDAT":
            idat += d
        pos += 12 + n
    raw = zlib.decompress(idat)
    stride = w * 3 + 1
    return w, h, b"".join(raw[y * stride + 1:(y + 1) * stride] for y in range(h))


def _post_click(hwnd, w, h, pos):
    s = w / float(EDITOR_W)
    x = int(round(pos[0] * s))
    y = int(round((h - EDITOR_H * s) + pos[1] * s))
    lp = (y << 16) | (x & 0xFFFF)
    user32.PostMessageW(hwnd, 0x0200, 0, lp)  # WM_MOUSEMOVE
    time.sleep(0.2)
    user32.PostMessageW(hwnd, 0x0201, 1, lp)  # WM_LBUTTONDOWN
    time.sleep(0.1)
    user32.PostMessageW(hwnd, 0x0202, 0, lp)  # WM_LBUTTONUP


def shots(exe, prefix, about=False, settle=2.0, click=None, click_wait=None):
    _dpi_aware()
    proc = subprocess.Popen([exe], cwd=os.path.dirname(exe))
    out = []
    try:
        hwnd = find_main_window(proc.pid)
        time.sleep(settle)
        w, h, rgb = capture(hwnd)
        p = prefix + "_closed.png"
        write_png(p, w, h, rgb)
        out.append(p)
        if about:
            s = w / float(EDITOR_W)
            x = int(round(ABOUT_CLICK[0] * s))
            y = int(round((h - EDITOR_H * s) + ABOUT_CLICK[1] * s))
            lp = (y << 16) | (x & 0xFFFF)
            user32.PostMessageW(hwnd, 0x0200, 0, lp)  # WM_MOUSEMOVE
            time.sleep(0.2)
            user32.PostMessageW(hwnd, 0x0201, 1, lp)  # WM_LBUTTONDOWN
            time.sleep(0.1)
            user32.PostMessageW(hwnd, 0x0202, 0, lp)  # WM_LBUTTONUP
            time.sleep(settle)
            w2, h2, rgb2 = capture(hwnd)
            p2 = prefix + "_about.png"
            write_png(p2, w2, h2, rgb2)
            out.append(p2)
        if click is not None:  # one extra posted click (editor coordinates at 1x), then a shot
            _post_click(hwnd, w, h, click)
            time.sleep(settle if click_wait is None else click_wait)
            w3, h3, rgb3 = capture(hwnd)
            p3 = prefix + "_click.png"
            write_png(p3, w3, h3, rgb3)
            out.append(p3)
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
    return out


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    for pth in shots(sys.argv[1], sys.argv[2], about="--about" in sys.argv):
        print(pth)
