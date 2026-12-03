"""纯 ctypes 封装的线程安全 Linux X11 / XTest 客户端（无需额外系统 CLI 或第三方 GUI 库）。

设计要点：
- 仅依赖系统自带 ``libX11.so.6`` 与 ``libXtst.so.6``，全部函数显式声明 ``argtypes`` / ``restype``；
- 启动时调用 ``XInitThreads()`` 并安装非致命 ``XSetErrorHandler``，防止 Wine/Proton 窗口关闭时
  瞬态 ``BadWindow`` 触发 Xlib 默认 ``exit(1)`` 杀掉整个 MCP 后端进程；
- 同时支持带 WM（``_NET_CLIENT_LIST``）与无 WM 的纯 ``Xvfb`` 虚拟屏（递归 ``XQueryTree``）；
- 截屏走 ``XGetImage(..., AllPlanes, ZPixmap)`` 直接返回 RGB uint8 ``MatLike``（零落盘、毫秒级）；
- 键鼠注入走 ``XTestFakeMotionEvent`` / ``XTestFakeRelativeMotionEvent`` / ``XTestFakeButtonEvent`` /
  ``XTestFakeKeyEvent``，在 ``Xvfb :99`` 中完全隔离于宿主桌面键鼠。
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import threading
import time
from dataclasses import dataclass

import numpy as np
from cv2.typing import MatLike

from one_dragon.utils.log_utils import log

_ALL_PLANES = 0xFFFFFFFF
_Z_PIXMAP = 2
_IS_VIEWABLE = 2
_CLIENT_MESSAGE = 33
_CURRENT_TIME = 0

_MOUSE_BUTTON_MAP: dict[str, int] = {
    'left': 1,
    'middle': 2,
    'right': 3,
    'scroll_up': 4,
    'scroll_down': 5,
}

# OneDragon 按键名 -> X11 keysym 字符串
_KEYSYM_MAP: dict[str, str] = {
    'esc': 'Escape',
    'escape': 'Escape',
    'enter': 'Return',
    'return': 'Return',
    'space': 'space',
    'tab': 'Tab',
    'backspace': 'BackSpace',
    'delete': 'Delete',
    'insert': 'Insert',
    'home': 'Home',
    'end': 'End',
    'page_up': 'Page_Up',
    'page_down': 'Page_Down',
    'caps_lock': 'Caps_Lock',
    'num_lock': 'Num_Lock',
    'scroll_lock': 'Scroll_Lock',
    'print_screen': 'Print',
    'pause': 'Pause',
    'menu': 'Menu',
    'shift': 'Shift_L',
    'shift_l': 'Shift_L',
    'lshift': 'Shift_L',
    'shift_r': 'Shift_R',
    'rshift': 'Shift_R',
    'ctrl': 'Control_L',
    'control': 'Control_L',
    'ctrl_l': 'Control_L',
    'lctrl': 'Control_L',
    'ctrl_r': 'Control_R',
    'rctrl': 'Control_R',
    'alt': 'Alt_L',
    'alt_l': 'Alt_L',
    'lalt': 'Alt_L',
    'alt_r': 'Alt_R',
    'ralt': 'Alt_R',
    'alt_gr': 'ISO_Level3_Shift',
    'meta': 'Super_L',
    'cmd': 'Super_L',
    'cmd_l': 'Super_L',
    'cmd_r': 'Super_R',
    'win': 'Super_L',
    'up': 'Up',
    'down': 'Down',
    'left': 'Left',
    'right': 'Right',
    'f1': 'F1',
    'f2': 'F2',
    'f3': 'F3',
    'f4': 'F4',
    'f5': 'F5',
    'f6': 'F6',
    'f7': 'F7',
    'f8': 'F8',
    'f9': 'F9',
    'f10': 'F10',
    'f11': 'F11',
    'f12': 'F12',
}

# 单字符标点 -> (X11 keysym 名称, 是否需要 Shift)
_PUNCT_KEYSYM_MAP: dict[str, tuple[str, bool]] = {
    '`': ('grave', False),
    '~': ('asciitilde', True),
    '-': ('minus', False),
    '_': ('underscore', True),
    '=': ('equal', False),
    '+': ('plus', True),
    '[': ('bracketleft', False),
    '{': ('braceleft', True),
    ']': ('bracketright', False),
    '}': ('braceright', True),
    '\\': ('backslash', False),
    '|': ('bar', True),
    ';': ('semicolon', False),
    ':': ('colon', True),
    "'": ('apostrophe', False),
    '"': ('quotedbl', True),
    ',': ('comma', False),
    '<': ('less', True),
    '.': ('period', False),
    '>': ('greater', True),
    '/': ('slash', False),
    '?': ('question', True),
    '!': ('exclam', True),
    '@': ('at', True),
    '#': ('numbersign', True),
    '$': ('dollar', True),
    '%': ('percent', True),
    '^': ('asciicircum', True),
    '&': ('ampersand', True),
    '*': ('asterisk', True),
    '(': ('parenleft', True),
    ')': ('parenright', True),
    ' ': ('space', False),
    '\t': ('Tab', False),
    '\n': ('Return', False),
    '\r': ('Return', False),
}


def resolve_x11_keysym_name(key_name: str) -> tuple[str, bool]:
    """将 OneDragon 按键名解析为 ``(keysym_name, needs_shift)``。"""
    raw = key_name.strip() if len(key_name) > 1 else key_name
    lower = raw.lower()
    if lower in _KEYSYM_MAP:
        return _KEYSYM_MAP[lower], False
    if lower.startswith('numpad_') and len(lower) == 8 and lower[-1].isdigit():
        return f'KP_{lower[-1]}', False
    if len(raw) == 1:
        ch = raw
        if 'a' <= ch <= 'z':
            return ch, False
        if 'A' <= ch <= 'Z':
            return ch, True
        if '0' <= ch <= '9':
            return ch, False
        if ch in _PUNCT_KEYSYM_MAP:
            return _PUNCT_KEYSYM_MAP[ch]
    return raw, False


@dataclass(frozen=True)
class X11WindowInfo:
    """已发现的 X11 窗口快照。"""

    window_id: int
    title: str
    wm_class: str
    x: int
    y: int
    width: int
    height: int


class _XWindowAttributes(ctypes.Structure):
    _fields_ = [
        ('x', ctypes.c_int),
        ('y', ctypes.c_int),
        ('width', ctypes.c_int),
        ('height', ctypes.c_int),
        ('border_width', ctypes.c_int),
        ('depth', ctypes.c_int),
        ('visual', ctypes.c_void_p),
        ('root', ctypes.c_ulong),
        ('c_class', ctypes.c_int),
        ('bit_gravity', ctypes.c_int),
        ('win_gravity', ctypes.c_int),
        ('backing_store', ctypes.c_int),
        ('backing_planes', ctypes.c_ulong),
        ('backing_pixel', ctypes.c_ulong),
        ('save_under', ctypes.c_int),
        ('colormap', ctypes.c_ulong),
        ('map_installed', ctypes.c_int),
        ('map_state', ctypes.c_int),
        ('all_event_masks', ctypes.c_long),
        ('your_event_mask', ctypes.c_long),
        ('do_not_propagate_mask', ctypes.c_long),
        ('override_redirect', ctypes.c_int),
        ('screen', ctypes.c_void_p),
    ]


class _XImage(ctypes.Structure):
    _fields_ = [
        ('width', ctypes.c_int),
        ('height', ctypes.c_int),
        ('xoffset', ctypes.c_int),
        ('format', ctypes.c_int),
        ('data', ctypes.c_void_p),
        ('byte_order', ctypes.c_int),
        ('bitmap_unit', ctypes.c_int),
        ('bitmap_bit_order', ctypes.c_int),
        ('bitmap_pad', ctypes.c_int),
        ('depth', ctypes.c_int),
        ('bytes_per_line', ctypes.c_int),
        ('bits_per_pixel', ctypes.c_int),
        ('red_mask', ctypes.c_ulong),
        ('green_mask', ctypes.c_ulong),
        ('blue_mask', ctypes.c_ulong),
        ('obdata', ctypes.c_void_p),
    ]


class _XClientMessageData(ctypes.Union):
    _fields_ = [
        ('b', ctypes.c_char * 20),
        ('s', ctypes.c_short * 10),
        ('l', ctypes.c_long * 5),
    ]


class _XClientMessageEvent(ctypes.Structure):
    _fields_ = [
        ('type', ctypes.c_int),
        ('serial', ctypes.c_ulong),
        ('send_event', ctypes.c_int),
        ('display', ctypes.c_void_p),
        ('window', ctypes.c_ulong),
        ('message_type', ctypes.c_ulong),
        ('format', ctypes.c_int),
        ('data', _XClientMessageData),
    ]


class _XEvent(ctypes.Union):
    _fields_ = [
        ('type', ctypes.c_int),
        ('xclient', _XClientMessageEvent),
        ('pad', ctypes.c_long * 24),
    ]


class _XErrorEvent(ctypes.Structure):
    _fields_ = [
        ('type', ctypes.c_int),
        ('display', ctypes.c_void_p),
        ('resourceid', ctypes.c_ulong),
        ('serial', ctypes.c_ulong),
        ('error_code', ctypes.c_ubyte),
        ('request_code', ctypes.c_ubyte),
        ('minor_code', ctypes.c_ubyte),
    ]


_ERROR_HANDLER_TYPE = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(_XErrorEvent))

_LIBS_LOCK = threading.Lock()
_ERRORS_LOCK = threading.Lock()
_X11_LIB: ctypes.CDLL | None = None
_XTST_LIB: ctypes.CDLL | None = None
_ERROR_HANDLER_REF: object | None = None
# 按 Display 指针隔离记录最近一次 X11 协议错误，避免跨 Display / 跨线程污染
_DISPLAY_ERRORS: dict[int, int] = {}


def _non_fatal_x_error_handler(dpy: ctypes.c_void_p, err: ctypes.POINTER(_XErrorEvent)) -> int:
    if dpy and err:
        with _ERRORS_LOCK:
            _DISPLAY_ERRORS[int(dpy)] = int(err.contents.error_code)
    return 0


def _clear_display_error(dpy: int) -> None:
    with _ERRORS_LOCK:
        _DISPLAY_ERRORS[int(dpy)] = 0


def _get_display_error(dpy: int) -> int:
    with _ERRORS_LOCK:
        return _DISPLAY_ERRORS.get(int(dpy), 0)


def _load_x11_libs() -> tuple[ctypes.CDLL, ctypes.CDLL]:
    global _X11_LIB, _XTST_LIB, _ERROR_HANDLER_REF
    with _LIBS_LOCK:
        if _X11_LIB is not None and _XTST_LIB is not None:
            return _X11_LIB, _XTST_LIB

        x11_name = ctypes.util.find_library('X11') or 'libX11.so.6'
        xtst_name = ctypes.util.find_library('Xtst') or 'libXtst.so.6'
        x11 = ctypes.CDLL(x11_name)
        xtst = ctypes.CDLL(xtst_name)

        x11.XInitThreads.argtypes = []
        x11.XInitThreads.restype = ctypes.c_int
        x11.XInitThreads()

        x11.XSetErrorHandler.argtypes = [_ERROR_HANDLER_TYPE]
        x11.XSetErrorHandler.restype = ctypes.c_void_p
        _ERROR_HANDLER_REF = _ERROR_HANDLER_TYPE(_non_fatal_x_error_handler)
        x11.XSetErrorHandler(_ERROR_HANDLER_REF)

        x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
        x11.XOpenDisplay.restype = ctypes.c_void_p
        x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
        x11.XCloseDisplay.restype = ctypes.c_int
        x11.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
        x11.XDefaultRootWindow.restype = ctypes.c_ulong
        x11.XDefaultScreen.argtypes = [ctypes.c_void_p]
        x11.XDefaultScreen.restype = ctypes.c_int
        x11.XDisplayWidth.argtypes = [ctypes.c_void_p, ctypes.c_int]
        x11.XDisplayWidth.restype = ctypes.c_int
        x11.XDisplayHeight.argtypes = [ctypes.c_void_p, ctypes.c_int]
        x11.XDisplayHeight.restype = ctypes.c_int
        x11.XInternAtom.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
        x11.XInternAtom.restype = ctypes.c_ulong
        x11.XQueryTree.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.POINTER(ctypes.c_ulong),
            ctypes.POINTER(ctypes.c_ulong),
            ctypes.POINTER(ctypes.POINTER(ctypes.c_ulong)),
            ctypes.POINTER(ctypes.c_uint),
        ]
        x11.XQueryTree.restype = ctypes.c_int
        x11.XFree.argtypes = [ctypes.c_void_p]
        x11.XFree.restype = ctypes.c_int
        x11.XGetWindowAttributes.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.POINTER(_XWindowAttributes),
        ]
        x11.XGetWindowAttributes.restype = ctypes.c_int
        x11.XTranslateCoordinates.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.c_ulong,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_ulong),
        ]
        x11.XTranslateCoordinates.restype = ctypes.c_int
        x11.XGetWindowProperty.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.c_ulong,
            ctypes.c_long,
            ctypes.c_long,
            ctypes.c_int,
            ctypes.c_ulong,
            ctypes.POINTER(ctypes.c_ulong),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_ulong),
            ctypes.POINTER(ctypes.c_ulong),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        x11.XGetWindowProperty.restype = ctypes.c_int
        x11.XGetImage.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_ulong,
            ctypes.c_int,
        ]
        x11.XGetImage.restype = ctypes.POINTER(_XImage)
        x11.XDestroyImage.argtypes = [ctypes.POINTER(_XImage)]
        x11.XDestroyImage.restype = ctypes.c_int
        x11.XRaiseWindow.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        x11.XRaiseWindow.restype = ctypes.c_int
        x11.XSetInputFocus.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
        x11.XSetInputFocus.restype = ctypes.c_int
        x11.XSendEvent.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.c_int,
            ctypes.c_long,
            ctypes.POINTER(_XEvent),
        ]
        x11.XSendEvent.restype = ctypes.c_int
        x11.XStringToKeysym.argtypes = [ctypes.c_char_p]
        x11.XStringToKeysym.restype = ctypes.c_ulong
        x11.XKeysymToKeycode.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        x11.XKeysymToKeycode.restype = ctypes.c_ubyte
        x11.XFlush.argtypes = [ctypes.c_void_p]
        x11.XFlush.restype = ctypes.c_int
        x11.XSync.argtypes = [ctypes.c_void_p, ctypes.c_int]
        x11.XSync.restype = ctypes.c_int

        xtst.XTestFakeMotionEvent.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_ulong,
        ]
        xtst.XTestFakeMotionEvent.restype = ctypes.c_int
        xtst.XTestFakeRelativeMotionEvent.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_ulong,
        ]
        xtst.XTestFakeRelativeMotionEvent.restype = ctypes.c_int
        xtst.XTestFakeButtonEvent.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_int,
            ctypes.c_ulong,
        ]
        xtst.XTestFakeButtonEvent.restype = ctypes.c_int
        xtst.XTestFakeKeyEvent.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_int,
            ctypes.c_ulong,
        ]
        xtst.XTestFakeKeyEvent.restype = ctypes.c_int

        _X11_LIB = x11
        _XTST_LIB = xtst
        return x11, xtst


def _mask_shift(mask: int) -> int:
    if mask == 0:
        return 0
    shift = 0
    while (mask & 1) == 0:
        mask >>= 1
        shift += 1
    return shift


class X11WindowClient:
    """面向单个 X11 Display（如 ``Xvfb :99`` 或宿主机 ``:0``）的截屏与输入客户端。"""

    def __init__(self, display: str | None = None) -> None:
        self.display_name: str = (display or os.environ.get('OD_X11_DISPLAY') or os.environ.get('DISPLAY') or ':99').strip()
        self._lock: threading.RLock = threading.RLock()
        self._x11: ctypes.CDLL | None = None
        self._xtst: ctypes.CDLL | None = None
        self._dpy: int | None = None
        self._root: int = 0
        self._atoms: dict[str, int] = {}
        self._pressed_mouse_buttons: set[int] = set()
        self._pressed_keycodes: dict[int, str] = {}
        self._auto_shift_owners: set[int] = set()
        self._auto_shift_keycode: int = 0
        self._last_mouse_pos: tuple[int, int] = (0, 0)

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._dpy is not None

    @property
    def pressed_mouse_buttons(self) -> frozenset[int]:
        with self._lock:
            return frozenset(self._pressed_mouse_buttons)

    @property
    def last_mouse_pos(self) -> tuple[int, int]:
        with self._lock:
            return self._last_mouse_pos

    def connect(self) -> bool:
        with self._lock:
            if self._dpy is not None:
                return True
            try:
                x11, xtst = _load_x11_libs()
                dpy = x11.XOpenDisplay(self.display_name.encode('utf-8'))
                if not dpy:
                    return False
                self._x11 = x11
                self._xtst = xtst
                self._dpy = int(dpy)
                self._root = int(x11.XDefaultRootWindow(self._dpy))
                self._atoms = {
                    '_NET_CLIENT_LIST': int(x11.XInternAtom(self._dpy, b'_NET_CLIENT_LIST', 0)),
                    '_NET_WM_NAME': int(x11.XInternAtom(self._dpy, b'_NET_WM_NAME', 0)),
                    'WM_NAME': int(x11.XInternAtom(self._dpy, b'WM_NAME', 0)),
                    'WM_CLASS': int(x11.XInternAtom(self._dpy, b'WM_CLASS', 0)),
                    'WM_PROTOCOLS': int(x11.XInternAtom(self._dpy, b'WM_PROTOCOLS', 0)),
                    'WM_DELETE_WINDOW': int(x11.XInternAtom(self._dpy, b'WM_DELETE_WINDOW', 0)),
                    '_NET_ACTIVE_WINDOW': int(x11.XInternAtom(self._dpy, b'_NET_ACTIVE_WINDOW', 0)),
                }
                return True
            except Exception as exc:
                log.debug(f'打开 X11 显示 {self.display_name} 失败: {exc}')
                self.disconnect()
                return False

    def disconnect(self) -> None:
        with self._lock:
            if self._dpy is not None and self._x11 is not None:
                with _ERRORS_LOCK:
                    _DISPLAY_ERRORS.pop(self._dpy, None)
                try:
                    self._x11.XCloseDisplay(self._dpy)
                except Exception:
                    pass
            self._dpy = None
            self._root = 0
            self._atoms.clear()
            self._pressed_mouse_buttons.clear()
            self._pressed_keycodes.clear()
            self._auto_shift_owners.clear()
            self._auto_shift_keycode = 0

    def _ensure_connected(self) -> tuple[ctypes.CDLL, ctypes.CDLL, int]:
        if not self.connect():
            raise ConnectionError(f'无法连接到 X11 Display: {self.display_name}')
        assert self._x11 is not None and self._xtst is not None and self._dpy is not None
        return self._x11, self._xtst, self._dpy

    def get_screen_size(self) -> tuple[int, int] | None:
        with self._lock:
            if not self.connect():
                return None
            assert self._x11 is not None and self._dpy is not None
            screen = int(self._x11.XDefaultScreen(self._dpy))
            w = int(self._x11.XDisplayWidth(self._dpy, screen))
            h = int(self._x11.XDisplayHeight(self._dpy, screen))
            return (w, h) if w > 0 and h > 0 else None

    def _get_property_bytes(self, win: int, atom: int) -> tuple[bytes, int, int]:
        assert self._x11 is not None and self._dpy is not None
        atype = ctypes.c_ulong()
        afmt = ctypes.c_int()
        nitems = ctypes.c_ulong()
        after = ctypes.c_ulong()
        data = ctypes.c_void_p()
        _clear_display_error(self._dpy)
        rc = self._x11.XGetWindowProperty(
            self._dpy,
            win,
            atom,
            0,
            4096,
            0,
            0,
            ctypes.byref(atype),
            ctypes.byref(afmt),
            ctypes.byref(nitems),
            ctypes.byref(after),
            ctypes.byref(data),
        )
        if rc != 0 or _get_display_error(self._dpy) != 0 or not data.value or nitems.value == 0:
            if data.value:
                self._x11.XFree(data)
            return b'', 0, 0
        try:
            fmt = int(afmt.value)
            count = int(nitems.value)
            elem_size = ctypes.sizeof(ctypes.c_ulong) if fmt == 32 else max(1, fmt // 8)
            raw = ctypes.string_at(data.value, count * elem_size)
            return raw, fmt, count
        finally:
            self._x11.XFree(data)

    def _get_window_title(self, win: int) -> str:
        for atom_key in ('_NET_WM_NAME', 'WM_NAME'):
            raw, fmt, _ = self._get_property_bytes(win, self._atoms[atom_key])
            if raw and fmt == 8:
                text = raw.split(b'\x00', 1)[0].decode('utf-8', errors='replace').strip()
                if text:
                    return text
        return ''

    def _get_window_class(self, win: int) -> str:
        raw, fmt, _ = self._get_property_bytes(win, self._atoms['WM_CLASS'])
        if raw and fmt == 8:
            parts = [p.decode('utf-8', errors='replace').strip() for p in raw.split(b'\x00') if p]
            return ' '.join(parts)
        return ''

    def get_window_info(self, win: int) -> X11WindowInfo | None:
        """读取指定窗口当前可见几何与标题；若已关闭或不可见则返回 None。"""
        with self._lock:
            if not self.connect():
                return None
            assert self._x11 is not None and self._dpy is not None
            attrs = _XWindowAttributes()
            _clear_display_error(self._dpy)
            ok = self._x11.XGetWindowAttributes(self._dpy, win, ctypes.byref(attrs))
            if ok == 0 or _get_display_error(self._dpy) != 0 or attrs.map_state != _IS_VIEWABLE:
                return None
            if attrs.width <= 0 or attrs.height <= 0:
                return None
            rx = ctypes.c_int()
            ry = ctypes.c_int()
            child = ctypes.c_ulong()
            _clear_display_error(self._dpy)
            tr_ok = self._x11.XTranslateCoordinates(
                self._dpy, win, self._root, 0, 0, ctypes.byref(rx), ctypes.byref(ry), ctypes.byref(child)
            )
            if tr_ok == 0 or _get_display_error(self._dpy) != 0:
                return None
            title = self._get_window_title(win)
            wm_class = self._get_window_class(win)
            return X11WindowInfo(
                window_id=int(win),
                title=title,
                wm_class=wm_class,
                x=int(rx.value),
                y=int(ry.value),
                width=int(attrs.width),
                height=int(attrs.height),
            )

    def _collect_candidate_window_ids(self) -> list[int]:
        assert self._x11 is not None and self._dpy is not None
        seen: set[int] = set()
        result: list[int] = []

        # 1. 有窗口管理器时先读 _NET_CLIENT_LIST
        raw, fmt, count = self._get_property_bytes(self._root, self._atoms['_NET_CLIENT_LIST'])
        if raw and fmt == 32 and count > 0:
            arr_t = ctypes.c_ulong * count
            for wid in arr_t.from_buffer_copy(raw):
                w = int(wid)
                if w and w not in seen:
                    seen.add(w)
                    result.append(w)

        # 2. 递归 XQueryTree（无 WM 的 Xvfb 必需）
        stack: list[tuple[int, int]] = [(self._root, 0)]
        while stack:
            parent_win, depth = stack.pop()
            if depth > 4:
                continue
            r_ret = ctypes.c_ulong()
            p_ret = ctypes.c_ulong()
            children = ctypes.POINTER(ctypes.c_ulong)()
            nchildren = ctypes.c_uint()
            _clear_display_error(self._dpy)
            ok = self._x11.XQueryTree(
                self._dpy,
                parent_win,
                ctypes.byref(r_ret),
                ctypes.byref(p_ret),
                ctypes.byref(children),
                ctypes.byref(nchildren),
            )
            if ok == 0 or _get_display_error(self._dpy) != 0:
                if children:
                    self._x11.XFree(children)
                continue
            try:
                for i in range(int(nchildren.value)):
                    w = int(children[i])
                    if w and w not in seen:
                        seen.add(w)
                        result.append(w)
                        stack.append((w, depth + 1))
            finally:
                if children:
                    self._x11.XFree(children)
        return result

    def find_window(self, title_match: str, *, min_width: int = 320, min_height: int = 180) -> X11WindowInfo | None:
        """按标题关键字查找面积最大的可见 X11 窗口（支持无 WM 的 Xvfb）。"""
        with self._lock:
            if not self.connect():
                return None
            needle = title_match.strip().lower()
            best: X11WindowInfo | None = None
            best_area = 0
            for wid in self._collect_candidate_window_ids():
                info = self.get_window_info(wid)
                if info is None or info.width < min_width or info.height < min_height:
                    continue
                if needle and needle not in info.title.lower() and needle not in info.wm_class.lower():
                    continue
                area = info.width * info.height
                # XQueryTree 按由底到顶叠放顺序返回；同面积取最顶层可见窗口（兼容云游戏多同标题窗口）
                if area >= best_area:
                    best_area = area
                    best = info
            return best

    def capture_rect_rgb(self, x: int, y: int, width: int, height: int) -> MatLike | None:
        """从 X11 Root 窗口抓取 ``(x, y, width, height)`` 并解码为 RGB uint8 ``MatLike``。"""
        with self._lock:
            if width <= 0 or height <= 0:
                return None
            try:
                x11, _xtst, dpy = self._ensure_connected()
            except Exception:
                return None
            screen_size = self.get_screen_size()
            if screen_size is None:
                return None
            sw, sh = screen_size
            req_x, req_y = int(x), int(y)
            req_w, req_h = int(width), int(height)
            rx1 = max(0, req_x)
            ry1 = max(0, req_y)
            rx2 = min(sw, req_x + req_w)
            ry2 = min(sh, req_y + req_h)
            if rx2 <= rx1 or ry2 <= ry1:
                return None
            cw = rx2 - rx1
            ch = ry2 - ry1

            _clear_display_error(dpy)
            img_ptr = x11.XGetImage(dpy, self._root, rx1, ry1, cw, ch, _ALL_PLANES, _Z_PIXMAP)
            if not img_ptr or _get_display_error(dpy) != 0:
                if img_ptr:
                    x11.XDestroyImage(img_ptr)
                return None
            try:
                img = img_ptr.contents
                bpp = int(img.bits_per_pixel)
                stride = int(img.bytes_per_line)
                buf_size = stride * int(img.height)
                if not img.data or buf_size <= 0 or bpp not in (24, 32):
                    return None
                raw = ctypes.string_at(img.data, buf_size)
                bytes_per_px = bpp // 8
                rows = np.frombuffer(raw, dtype=np.uint8).reshape((int(img.height), stride))
                pixels = rows[:, : int(img.width) * bytes_per_px].reshape((int(img.height), int(img.width), bytes_per_px))
                # 按实际通道位掩码提取 R/G/B 通道，兼容 BGRX / RGBX / 24bpp
                r_idx = (_mask_shift(int(img.red_mask)) // 8) % bytes_per_px
                g_idx = (_mask_shift(int(img.green_mask)) // 8) % bytes_per_px
                b_idx = (_mask_shift(int(img.blue_mask)) // 8) % bytes_per_px
                visible_rgb = np.empty((int(img.height), int(img.width), 3), dtype=np.uint8)
                visible_rgb[:, :, 0] = pixels[:, :, r_idx]
                visible_rgb[:, :, 1] = pixels[:, :, g_idx]
                visible_rgb[:, :, 2] = pixels[:, :, b_idx]
                # 若窗口部分超出屏幕边界，则按原始几何补黑，保证截图像素与点击坐标严格对齐
                if rx1 != req_x or ry1 != req_y or cw != req_w or ch != req_h:
                    canvas = np.zeros((req_h, req_w, 3), dtype=np.uint8)
                    dst_x = rx1 - req_x
                    dst_y = ry1 - req_y
                    canvas[dst_y : dst_y + ch, dst_x : dst_x + cw] = visible_rgb
                    return canvas
                return visible_rgb
            finally:
                x11.XDestroyImage(img_ptr)

    def focus_window(self, win: int) -> bool:
        with self._lock:
            try:
                x11, _xtst, dpy = self._ensure_connected()
                _clear_display_error(dpy)
                x11.XRaiseWindow(dpy, win)
                x11.XSetInputFocus(dpy, win, 1, _CURRENT_TIME)  # RevertToPointerRoot=1
                ev = _XEvent()
                ev.xclient.type = _CLIENT_MESSAGE
                ev.xclient.window = win
                ev.xclient.message_type = self._atoms['_NET_ACTIVE_WINDOW']
                ev.xclient.format = 32
                ev.xclient.data.l[0] = 1
                x11.XSendEvent(dpy, self._root, 0, 0x180000, ctypes.byref(ev))
                x11.XSync(dpy, 0)
                return _get_display_error(dpy) == 0
            except Exception:
                return False

    def close_window(self, win: int) -> bool:
        with self._lock:
            try:
                x11, _xtst, dpy = self._ensure_connected()
                ev = _XEvent()
                ev.xclient.type = _CLIENT_MESSAGE
                ev.xclient.window = win
                ev.xclient.message_type = self._atoms['WM_PROTOCOLS']
                ev.xclient.format = 32
                ev.xclient.data.l[0] = self._atoms['WM_DELETE_WINDOW']
                ev.xclient.data.l[1] = _CURRENT_TIME
                _clear_display_error(dpy)
                x11.XSendEvent(dpy, win, 0, 0, ctypes.byref(ev))
                x11.XSync(dpy, 0)
                return _get_display_error(dpy) == 0
            except Exception:
                return False

    def mouse_move(self, x: int, y: int) -> None:
        with self._lock:
            x11, xtst, dpy = self._ensure_connected()
            ix, iy = int(round(x)), int(round(y))
            xtst.XTestFakeMotionEvent(dpy, -1, ix, iy, 0)
            x11.XFlush(dpy)
            self._last_mouse_pos = (ix, iy)

    def mouse_move_relative(self, dx: int, dy: int) -> None:
        with self._lock:
            x11, xtst, dpy = self._ensure_connected()
            idx, idy = int(round(dx)), int(round(dy))
            xtst.XTestFakeRelativeMotionEvent(dpy, idx, idy, 0)
            x11.XFlush(dpy)
            self._last_mouse_pos = (self._last_mouse_pos[0] + idx, self._last_mouse_pos[1] + idy)

    def mouse_down(self, x: int | None = None, y: int | None = None, button: str = 'left') -> None:
        btn_num = _MOUSE_BUTTON_MAP.get(button, 1)
        with self._lock:
            x11, xtst, dpy = self._ensure_connected()
            if x is not None and y is not None:
                ix, iy = int(round(x)), int(round(y))
                xtst.XTestFakeMotionEvent(dpy, -1, ix, iy, 0)
                self._last_mouse_pos = (ix, iy)
            xtst.XTestFakeButtonEvent(dpy, btn_num, 1, 0)
            x11.XFlush(dpy)
            if btn_num in (1, 2, 3):
                self._pressed_mouse_buttons.add(btn_num)

    def mouse_up(self, x: int | None = None, y: int | None = None, button: str = 'left') -> None:
        btn_num = _MOUSE_BUTTON_MAP.get(button, 1)
        with self._lock:
            x11, xtst, dpy = self._ensure_connected()
            if x is not None and y is not None:
                ix, iy = int(round(x)), int(round(y))
                xtst.XTestFakeMotionEvent(dpy, -1, ix, iy, 0)
                self._last_mouse_pos = (ix, iy)
            xtst.XTestFakeButtonEvent(dpy, btn_num, 0, 0)
            x11.XFlush(dpy)
            self._pressed_mouse_buttons.discard(btn_num)

    def mouse_click(
        self,
        x: int,
        y: int,
        button: str = 'left',
        press_time: float = 0.08,
        move_wait: float = 0.08,
    ) -> None:
        self.mouse_move(x, y)
        if move_wait > 0:
            time.sleep(float(move_wait))
        self.mouse_down(None, None, button=button)
        try:
            if press_time > 0:
                time.sleep(float(press_time))
        finally:
            self.mouse_up(None, None, button=button)

    def mouse_scroll(self, x: int, y: int, down: int) -> None:
        if down == 0:
            return
        btn = 'scroll_down' if down > 0 else 'scroll_up'
        steps = abs(int(down))
        self.mouse_move(x, y)
        for _ in range(steps):
            self.mouse_down(None, None, button=btn)
            self.mouse_up(None, None, button=btn)

    def mouse_drag(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        duration: float = 0.5,
        steps: int = 12,
        *,
        press_wait: float = 0.0,
        release_wait: float = 0.2,
    ) -> None:
        steps = max(2, int(steps))
        self.mouse_move(x1, y1)
        time.sleep(0.08)
        self.mouse_down(None, None, button='left')
        try:
            if press_wait > 0:
                time.sleep(float(press_wait))
            step_sleep = max(0.0, float(duration)) / steps
            for i in range(1, steps + 1):
                t = i / steps
                cx = int(round(x1 + (x2 - x1) * t))
                cy = int(round(y1 + (y2 - y1) * t))
                self.mouse_move(cx, cy)
                if step_sleep > 0:
                    time.sleep(step_sleep)
            if release_wait > 0:
                time.sleep(float(release_wait))
        finally:
            self.mouse_up(x2, y2, button='left')

    def _keycode_for_keysym_name(self, keysym_name: str) -> int:
        x11, _xtst, dpy = self._ensure_connected()
        ks = int(x11.XStringToKeysym(keysym_name.encode('utf-8')))
        if ks == 0:
            return 0
        return int(x11.XKeysymToKeycode(dpy, ks))

    def key_down(self, key_name: str) -> None:
        lower = key_name.strip().lower()
        if lower in {'mouse_left', 'left_click'}:
            self.mouse_down(None, None, button='left')
            return
        if lower in {'mouse_right', 'right_click'}:
            self.mouse_down(None, None, button='right')
            return
        if lower in {'mouse_middle', 'middle_click'}:
            self.mouse_down(None, None, button='middle')
            return

        keysym_name, needs_shift = resolve_x11_keysym_name(key_name)
        with self._lock:
            x11, xtst, dpy = self._ensure_connected()
            kc = self._keycode_for_keysym_name(keysym_name)
            if kc == 0:
                log.debug(f'无法解析 X11 键码: {key_name} ({keysym_name})')
                return
            shift_l_kc = self._keycode_for_keysym_name('Shift_L')
            shift_r_kc = self._keycode_for_keysym_name('Shift_R')
            if self._auto_shift_keycode and kc == self._auto_shift_keycode:
                # 该侧 Shift 已因自动上档物理按下，仅登记手动持有，避免重复按压
                self._pressed_keycodes[kc] = key_name
                return
            if needs_shift and shift_l_kc:
                if self._auto_shift_keycode:
                    pass
                elif shift_l_kc in self._pressed_keycodes:
                    self._auto_shift_keycode = shift_l_kc
                elif shift_r_kc and shift_r_kc in self._pressed_keycodes:
                    self._auto_shift_keycode = shift_r_kc
                else:
                    xtst.XTestFakeKeyEvent(dpy, shift_l_kc, 1, 0)
                    self._auto_shift_keycode = shift_l_kc
                self._auto_shift_owners.add(kc)
            xtst.XTestFakeKeyEvent(dpy, kc, 1, 0)
            x11.XFlush(dpy)
            self._pressed_keycodes[kc] = key_name

    def key_up(self, key_name: str) -> None:
        lower = key_name.strip().lower()
        if lower in {'mouse_left', 'left_click'}:
            self.mouse_up(None, None, button='left')
            return
        if lower in {'mouse_right', 'right_click'}:
            self.mouse_up(None, None, button='right')
            return
        if lower in {'mouse_middle', 'middle_click'}:
            self.mouse_up(None, None, button='middle')
            return

        keysym_name, _ = resolve_x11_keysym_name(key_name)
        with self._lock:
            x11, xtst, dpy = self._ensure_connected()
            kc = self._keycode_for_keysym_name(keysym_name)
            if kc == 0:
                return
            self._pressed_keycodes.pop(kc, None)
            if kc == self._auto_shift_keycode and self._auto_shift_owners:
                # 仍有需 Shift 的按键处于按住状态，保持物理 Shift_L 直到所有 auto-shift 键释放
                return
            xtst.XTestFakeKeyEvent(dpy, kc, 0, 0)
            if kc == self._auto_shift_keycode:
                self._auto_shift_keycode = 0
            if kc in self._auto_shift_owners:
                self._auto_shift_owners.discard(kc)
                if not self._auto_shift_owners and self._auto_shift_keycode:
                    if self._auto_shift_keycode not in self._pressed_keycodes:
                        xtst.XTestFakeKeyEvent(dpy, self._auto_shift_keycode, 0, 0)
                    self._auto_shift_keycode = 0
            x11.XFlush(dpy)

    def key_tap(self, key_name: str, press_time: float = 0.05) -> None:
        self.key_down(key_name)
        try:
            if press_time > 0:
                time.sleep(float(press_time))
        finally:
            self.key_up(key_name)

    def type_text(self, text: str, interval: float = 0.02) -> None:
        """逐字符向当前焦点窗口输入 ASCII 文本（尊重已有手动 Shift，不误释放）。"""
        with self._lock:
            x11, xtst, dpy = self._ensure_connected()
            shift_l_kc = self._keycode_for_keysym_name('Shift_L')
            shift_r_kc = self._keycode_for_keysym_name('Shift_R')
            for ch in text:
                keysym_name, needs_shift = resolve_x11_keysym_name(ch)
                kc = self._keycode_for_keysym_name(keysym_name)
                if kc == 0:
                    continue
                shift_already_down = (
                    (shift_l_kc in self._pressed_keycodes)
                    or (shift_r_kc in self._pressed_keycodes)
                    or (self._auto_shift_keycode != 0)
                )
                temp_shift = bool(needs_shift and shift_l_kc and not shift_already_down)
                if temp_shift:
                    xtst.XTestFakeKeyEvent(dpy, shift_l_kc, 1, 0)
                xtst.XTestFakeKeyEvent(dpy, kc, 1, 0)
                xtst.XTestFakeKeyEvent(dpy, kc, 0, 0)
                if temp_shift:
                    xtst.XTestFakeKeyEvent(dpy, shift_l_kc, 0, 0)
                x11.XFlush(dpy)
                if interval > 0:
                    time.sleep(float(interval))

    def release_all_inputs(self) -> None:
        """释放所有当前记录为按住状态的鼠标按键和键盘键码。"""
        with self._lock:
            if not self.is_connected:
                self._pressed_mouse_buttons.clear()
                self._pressed_keycodes.clear()
                return
            assert self._x11 is not None and self._xtst is not None and self._dpy is not None
            for btn_num in list(self._pressed_mouse_buttons):
                try:
                    self._xtst.XTestFakeButtonEvent(self._dpy, btn_num, 0, 0)
                except Exception:
                    pass
            for kc in list(reversed(list(self._pressed_keycodes.keys()))):
                try:
                    self._xtst.XTestFakeKeyEvent(self._dpy, kc, 0, 0)
                except Exception:
                    pass
            if self._auto_shift_keycode and self._auto_shift_keycode not in self._pressed_keycodes:
                try:
                    self._xtst.XTestFakeKeyEvent(self._dpy, self._auto_shift_keycode, 0, 0)
                except Exception:
                    pass
            try:
                self._x11.XFlush(self._dpy)
            except Exception:
                pass
            self._pressed_mouse_buttons.clear()
            self._pressed_keycodes.clear()
            self._auto_shift_owners.clear()
            self._auto_shift_keycode = 0
