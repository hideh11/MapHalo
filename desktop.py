"""Windows x64 desktop functions. All handles are HWND or GDI, never process handles."""

import ctypes as C
import os
import sys
from ctypes import wintypes as W

import cv2
import numpy as np

WINDOWS = sys.platform == "win32"
TITLES = {"원신", "genshin impact", "原神", "原神 impact", "genshinimpact"}
HOTKEYS = {1: 0x76, 2: 0x77, 3: 0x78, 4: 0x79}  # Ctrl+Alt+F7 through F10


def api(lib, name, ret, *args):
    f = getattr(lib, name)
    f.restype, f.argtypes = ret, args
    return f


if WINDOWS:
    user = C.WinDLL("user32", use_last_error=True)
    gdi = C.WinDLL("gdi32", use_last_error=True)
    handle, ptr, integer = C.c_void_p, C.c_void_p, C.c_int
    enum_cb = C.WINFUNCTYPE(W.BOOL, W.HWND, W.LPARAM)
    enumerate_windows = api(user, "EnumWindows", W.BOOL, enum_cb, W.LPARAM)
    foreground = api(user, "GetForegroundWindow", W.HWND)
    visible = api(user, "IsWindowVisible", W.BOOL, W.HWND)
    minimized = api(user, "IsIconic", W.BOOL, W.HWND)
    title = api(user, "GetWindowTextW", integer, W.HWND, W.LPWSTR, integer)
    owner = api(user, "GetWindowThreadProcessId", W.DWORD, W.HWND, C.POINTER(W.DWORD))
    client_rect = api(user, "GetClientRect", W.BOOL, W.HWND, C.POINTER(W.RECT))
    to_screen = api(user, "ClientToScreen", W.BOOL, W.HWND, C.POINTER(W.POINT))
    get_cursor = api(user, "GetCursorPos", W.BOOL, C.POINTER(W.POINT))
    setpos = api(
        user, "SetWindowPos", W.BOOL, W.HWND, W.HWND, integer, integer, integer, integer, W.UINT
    )
    register = api(user, "RegisterHotKey", W.BOOL, W.HWND, integer, W.UINT, W.UINT)
    unregister = api(user, "UnregisterHotKey", W.BOOL, W.HWND, integer)
    getdc = api(user, "GetDC", handle, W.HWND)
    release = api(user, "ReleaseDC", integer, W.HWND, handle)
    dc_new = api(gdi, "CreateCompatibleDC", handle, handle)
    dib_new = api(gdi, "CreateDIBSection", handle, handle, ptr, W.UINT, C.POINTER(ptr), handle, W.DWORD)
    blit = api(
        gdi,
        "BitBlt",
        W.BOOL,
        handle,
        integer,
        integer,
        integer,
        integer,
        handle,
        integer,
        integer,
        W.DWORD,
    )
    select = api(gdi, "SelectObject", handle, handle, handle)
    delete = api(gdi, "DeleteObject", W.BOOL, handle)
    dc_delete = api(gdi, "DeleteDC", W.BOOL, handle)
    flush = api(gdi, "GdiFlush", W.BOOL)


def windows():
    if not WINDOWS:
        return []
    found = []

    @enum_cb
    def add(hwnd, _):
        if visible(hwnd):
            buf, pid = C.create_unicode_buffer(512), W.DWORD()
            title(hwnd, buf, len(buf))
            owner(hwnd, C.byref(pid))
            name = buf.value.strip()
            if name and pid.value != os.getpid() and name != "Program Manager":
                found.append((name, (int(hwnd), int(pid.value))))
        return True

    enumerate_windows(add, 0)
    return sorted(found, key=lambda pair: pair[0].lower() not in TITLES)


def active_rect(target):
    if not WINDOWS or not target:
        return None
    hwnd, pid = target
    if foreground() != hwnd or minimized(hwnd) or not visible(hwnd):
        return None
    actual = W.DWORD()
    owner(hwnd, C.byref(actual))
    rc, pt = W.RECT(), W.POINT()
    if actual.value != pid or not client_rect(hwnd, C.byref(rc)) or not to_screen(hwnd, C.byref(pt)):
        return None
    if rc.right < 320 or rc.bottom < 200 or rc.right * rc.bottom > 40_000_000:
        return None
    return (pt.x, pt.y, rc.right, rc.bottom)


def grab(target, rect):
    if not rect or active_rect(target) != rect:
        return None
    x, y, w, h = rect
    screen, dc, dib, old = getdc(None), None, None, None
    try:
        dc = dc_new(screen)
        bits = C.c_void_p()
        # BITMAPINFOHEADER. Negative height produces a top-down BGRA image.
        info = (C.c_int32 * 11)(40, w, -h, 1 | (32 << 16))
        dib = dib_new(screen, C.byref(info), 0, C.byref(bits), None, 0)
        if not screen or not dc or not dib or not bits.value:
            raise OSError("화면 버퍼를 만들 수 없습니다.")
        old = select(dc, dib)
        # SRCCOPY without CAPTUREBLT avoids drawing layered overlays back into the map.
        if not old or not blit(dc, 0, 0, w, h, screen, x, y, 0x00CC0020):
            raise OSError("화면 캡처 실패. 창 모드를 확인하세요.")
        flush()
        pixels = np.ctypeslib.as_array((C.c_ubyte * (4 * w * h)).from_address(bits.value)).reshape(
            h, w, 4
        )
        return cv2.cvtColor(pixels, cv2.COLOR_BGRA2RGB) if active_rect(target) == rect else None
    finally:
        if old:
            select(dc, old)
        if dib:
            delete(dib)
        if dc:
            dc_delete(dc)
        if screen:
            release(None, screen)


def place(hwnd, rect):
    # Windows physical coordinates also cover negative origins on additional screens.
    return WINDOWS and setpos(hwnd, -1, *rect, 0x0010 | 0x0040 | 0x0200)


def cursor():
    pt = W.POINT()
    return (pt.x, pt.y) if WINDOWS and get_cursor(C.byref(pt)) else None


def keys(hwnd, enabled):
    failed = []
    if WINDOWS:
        for key_id, vk in HOTKEYS.items():
            if enabled:
                if not register(hwnd, key_id, 0x4003, vk):  # MOD_NOREPEAT | CTRL | ALT
                    failed.append("F" + str(key_id + 6))
            else:
                unregister(hwnd, key_id)
    return failed


def get_action(message):
    if WINDOWS:
        msg = W.MSG.from_address(int(message))
        if msg.message == 0x0312:
            return int(msg.wParam)
    return None
