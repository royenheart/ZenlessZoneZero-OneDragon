"""线程安全的同步 Chrome DevTools Protocol (CDP) 客户端。

同时支持两种连接模式：
1. 标准远程调试 HTTP 模式（`--remote-debugging-port=9222`，通过 `/json/list` 发现页面 WebSocket）；
2. Chrome 144+ `chrome://inspect/#remote-debugging` 模式（读取 `DevToolsActivePort` 获取浏览器级 WebSocket，
   经 `Target.getTargets` / `Target.attachToTarget(flatten=True)` 附带 `sessionId` 操控标签页）。

所有本地连接均显式禁用系统代理，避免 `http_proxy` 劫持 `127.0.0.1`。
"""

from __future__ import annotations

import base64
import inspect
import io
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from cv2.typing import MatLike
from PIL import Image
from websockets.sync.client import ClientConnection, connect as ws_connect

from one_dragon.utils.log_utils import log

# 特殊按键名 -> (CDP key, CDP code, windowsVirtualKeyCode)
_SPECIAL_KEY_MAP: dict[str, tuple[str, str, int]] = {
    'esc': ('Escape', 'Escape', 27),
    'escape': ('Escape', 'Escape', 27),
    'enter': ('Enter', 'Enter', 13),
    'return': ('Enter', 'Enter', 13),
    'space': (' ', 'Space', 32),
    'tab': ('Tab', 'Tab', 9),
    'backspace': ('Backspace', 'Backspace', 8),
    'delete': ('Delete', 'Delete', 46),
    'insert': ('Insert', 'Insert', 45),
    'home': ('Home', 'Home', 36),
    'end': ('End', 'End', 35),
    'page_up': ('PageUp', 'PageUp', 33),
    'page_down': ('PageDown', 'PageDown', 34),
    'caps_lock': ('CapsLock', 'CapsLock', 20),
    'num_lock': ('NumLock', 'NumLock', 144),
    'scroll_lock': ('ScrollLock', 'ScrollLock', 145),
    'print_screen': ('PrintScreen', 'PrintScreen', 44),
    'pause': ('Pause', 'Pause', 19),
    'menu': ('ContextMenu', 'ContextMenu', 93),
    'shift': ('Shift', 'ShiftLeft', 16),
    'shift_l': ('Shift', 'ShiftLeft', 16),
    'lshift': ('Shift', 'ShiftLeft', 16),
    'shift_r': ('Shift', 'ShiftRight', 16),
    'rshift': ('Shift', 'ShiftRight', 16),
    'ctrl': ('Control', 'ControlLeft', 17),
    'control': ('Control', 'ControlLeft', 17),
    'ctrl_l': ('Control', 'ControlLeft', 17),
    'lctrl': ('Control', 'ControlLeft', 17),
    'ctrl_r': ('Control', 'ControlRight', 17),
    'rctrl': ('Control', 'ControlRight', 17),
    'alt': ('Alt', 'AltLeft', 18),
    'alt_l': ('Alt', 'AltLeft', 18),
    'lalt': ('Alt', 'AltLeft', 18),
    'alt_r': ('Alt', 'AltRight', 18),
    'ralt': ('Alt', 'AltRight', 18),
    'alt_gr': ('AltGraph', 'AltRight', 18),
    'meta': ('Meta', 'MetaLeft', 91),
    'cmd': ('Meta', 'MetaLeft', 91),
    'cmd_l': ('Meta', 'MetaLeft', 91),
    'cmd_r': ('Meta', 'MetaRight', 92),
    'win': ('Meta', 'MetaLeft', 91),
    'up': ('ArrowUp', 'ArrowUp', 38),
    'down': ('ArrowDown', 'ArrowDown', 40),
    'left': ('ArrowLeft', 'ArrowLeft', 37),
    'right': ('ArrowRight', 'ArrowRight', 39),
    'f1': ('F1', 'F1', 112),
    'f2': ('F2', 'F2', 113),
    'f3': ('F3', 'F3', 114),
    'f4': ('F4', 'F4', 115),
    'f5': ('F5', 'F5', 116),
    'f6': ('F6', 'F6', 117),
    'f7': ('F7', 'F7', 118),
    'f8': ('F8', 'F8', 119),
    'f9': ('F9', 'F9', 120),
    'f10': ('F10', 'F10', 121),
    'f11': ('F11', 'F11', 122),
    'f12': ('F12', 'F12', 123),
}

# 标准 US 键盘标点符号 -> (DOM code, windowsVirtualKeyCode)
_PUNCTUATION_KEY_MAP: dict[str, tuple[str, int]] = {
    '`': ('Backquote', 192),
    '~': ('Backquote', 192),
    '-': ('Minus', 189),
    '_': ('Minus', 189),
    '=': ('Equal', 187),
    '+': ('Equal', 187),
    '[': ('BracketLeft', 219),
    '{': ('BracketLeft', 219),
    ']': ('BracketRight', 221),
    '}': ('BracketRight', 221),
    '\\': ('Backslash', 220),
    '|': ('Backslash', 220),
    ';': ('Semicolon', 186),
    ':': ('Semicolon', 186),
    "'": ('Quote', 222),
    '"': ('Quote', 222),
    ',': ('Comma', 188),
    '<': ('Comma', 188),
    '.': ('Period', 190),
    '>': ('Period', 190),
    '/': ('Slash', 191),
    '?': ('Slash', 191),
    '!': ('Digit1', 49),
    '@': ('Digit2', 50),
    '#': ('Digit3', 51),
    '$': ('Digit4', 52),
    '%': ('Digit5', 53),
    '^': ('Digit6', 54),
    '&': ('Digit7', 55),
    '*': ('Digit8', 56),
    '(': ('Digit9', 57),
    ')': ('Digit0', 48),
}

_MODIFIER_BIT: dict[str, int] = {
    'Alt': 1,
    'Control': 2,
    'Meta': 4,
    'Shift': 8,
}

# DOM KeyboardEvent.location: 0=standard, 1=left, 2=right, 3=numpad
_CODE_LOCATION: dict[str, int] = {
    'ShiftLeft': 1,
    'ControlLeft': 1,
    'AltLeft': 1,
    'MetaLeft': 1,
    'ShiftRight': 2,
    'ControlRight': 2,
    'AltRight': 2,
    'MetaRight': 2,
}

_MOUSE_BUTTON_MASK: dict[str, int] = {
    'left': 1,
    'right': 2,
    'middle': 4,
    'back': 8,
    'forward': 16,
}

_LOOPBACK_HOSTS: frozenset[str] = frozenset({'127.0.0.1', 'localhost', '::1'})

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

DEFAULT_DEVTOOLS_PORT_PATHS: tuple[Path, ...] = (
    Path.home() / '.config' / 'google-chrome' / 'DevToolsActivePort',
    Path.home() / '.config' / 'chromium' / 'DevToolsActivePort',
    Path.home() / '.config' / 'microsoft-edge' / 'DevToolsActivePort',
)

_WS_CONNECT_PARAMS = inspect.signature(ws_connect).parameters
_WS_SUPPORTS_LEGACY: bool = 'legacy' in _WS_CONNECT_PARAMS
_WS_SUPPORTS_PROXY: bool = 'proxy' in _WS_CONNECT_PARAMS


@dataclass(frozen=True)
class CdpTarget:
    """浏览器页面目标元信息。"""

    target_id: str
    title: str
    url: str
    ws_url: str = ''


def resolve_cdp_key(key_name: str) -> tuple[str, str, int, str]:
    """把 OneDragon 按键名解析为 (key, code, vk_code, text)。"""
    raw = key_name.strip()
    lower = raw.lower()
    if lower in _SPECIAL_KEY_MAP:
        k, code, vk = _SPECIAL_KEY_MAP[lower]
        text = '\r' if k == 'Enter' else (' ' if k == ' ' else '')
        return k, code, vk, text
    if lower.startswith('numpad_') and len(lower) == 8 and lower[-1].isdigit():
        digit = lower[-1]
        return digit, f'Numpad{digit}', 96 + int(digit), digit
    if len(raw) == 1:
        ch = raw
        if 'a' <= ch <= 'z':
            return ch, f'Key{ch.upper()}', ord(ch.upper()), ch
        if 'A' <= ch <= 'Z':
            return ch, f'Key{ch}', ord(ch), ch
        if '0' <= ch <= '9':
            return ch, f'Digit{ch}', ord(ch), ch
        if ch in _PUNCTUATION_KEY_MAP:
            code, vk = _PUNCTUATION_KEY_MAP[ch]
            return ch, code, vk, ch
        return ch, '', 0, ch
    return raw, raw, 0, ''


def _resolve_cdp_key_meta(key_name: str) -> tuple[str, str, int, str, int, bool]:
    """解析完整 CDP 按键元信息：(key, code, vk_code, text, location, is_keypad)。"""
    key, code, vk, text = resolve_cdp_key(key_name)
    is_keypad = code.startswith('Numpad')
    if is_keypad:
        location = 3
    else:
        location = _CODE_LOCATION.get(code, 0)
    return key, code, vk, text, location, is_keypad


def discover_browser_ws_from_active_port(
    active_port_file: Path | None = None,
    *,
    expected_port: int | None = None,
) -> str | None:
    """读取 Chrome 144+ `DevToolsActivePort` 文件拼出浏览器级 CDP WebSocket 地址。

    当 ``expected_port`` 非空时，仅接受与指定端口一致的条目，避免自定义端口静默回退到默认浏览器实例。
    """
    candidates: list[Path] = []
    env_file = os.environ.get('OD_CDP_ACTIVE_PORT_FILE', '').strip()
    if active_port_file is not None:
        candidates.append(active_port_file.expanduser())
    elif env_file:
        candidates.append(Path(env_file).expanduser())
    else:
        candidates.extend(DEFAULT_DEVTOOLS_PORT_PATHS)

    for path in candidates:
        if not path.is_file():
            continue
        try:
            lines = [ln.strip() for ln in path.read_text(encoding='utf-8').splitlines() if ln.strip()]
            if len(lines) >= 2 and lines[0].isdigit() and lines[1].startswith('/'):
                port = int(lines[0])
                if expected_port is not None and port != expected_port:
                    continue
                return f'ws://127.0.0.1:{port}{lines[1]}'
        except OSError:
            continue
    return None


def compute_aspect_fit_rect(
    container_x: float,
    container_y: float,
    container_w: float,
    container_h: float,
    standard_width: int = 1920,
    standard_height: int = 1080,
) -> tuple[float, float, float, float]:
    """在容器矩形内计算居中保持标准宽高比（16:9）的有效画面区域 (x, y, w, h)。"""
    if container_w <= 0 or container_h <= 0 or standard_width <= 0 or standard_height <= 0:
        return container_x, container_y, max(0.0, container_w), max(0.0, container_h)
    target_ratio = standard_width / standard_height
    container_ratio = container_w / container_h
    if abs(container_ratio - target_ratio) <= 1e-4:
        return container_x, container_y, container_w, container_h
    if container_ratio > target_ratio:
        # 宽于 16:9，左右黑边（pillarbox）
        h = container_h
        w = h * target_ratio
        x = container_x + (container_w - w) / 2.0
        y = container_y
    else:
        # 高于 16:9，上下黑边（letterbox）
        w = container_w
        h = w / target_ratio
        x = container_x
        y = container_y + (container_h - h) / 2.0
    return x, y, w, h


class CdpBrowserClient:
    """面向单个浏览器标签页的同步 CDP 客户端。"""

    def __init__(
        self,
        cdp_http_url: str = 'http://127.0.0.1:9222',
        url_match: str = 'zzz.mihoyo.com/cloud',
        title_match: str = '绝区零',
        timeout: float = 10.0,
        active_port_file: Path | None = None,
        browser_ws_timeout: float | None = None,
    ) -> None:
        self.cdp_http_url: str = cdp_http_url.strip().rstrip('/')
        self.url_match: str = url_match
        self.title_match: str = title_match
        self.timeout: float = timeout
        self.active_port_file: Path | None = active_port_file
        if browser_ws_timeout is not None:
            self.browser_ws_timeout: float = float(browser_ws_timeout)
        else:
            env_ws_timeout = os.environ.get('OD_CDP_BROWSER_WS_TIMEOUT', '').strip()
            self.browser_ws_timeout = float(env_ws_timeout) if env_ws_timeout else max(float(timeout), 15.0)

        self._lock: threading.RLock = threading.RLock()
        self._ws: ClientConnection | None = None
        self._session_id: str | None = None
        self._is_browser_ws: bool = False
        self._msg_id: int = 0
        self._target: CdpTarget | None = None
        self._last_mouse_x: float = 0.0
        self._last_mouse_y: float = 0.0
        # 物理键标识 (key, code) -> 原始按键名，保留左右修饰键独立状态
        self._pressed_keys: dict[tuple[str, str], str] = {}
        self._pressed_mouse_buttons: set[str] = set()

    @staticmethod
    def _is_ws_open(ws: ClientConnection | None) -> bool:
        if ws is None:
            return False
        if getattr(ws, 'close_code', None) is not None:
            return False
        state = getattr(ws, 'state', None)
        if state is not None and getattr(state, 'name', 'OPEN') != 'OPEN':
            return False
        return True

    @property
    def target(self) -> CdpTarget | None:
        with self._lock:
            return self._target

    @property
    def pressed_mouse_buttons(self) -> frozenset[str]:
        with self._lock:
            return frozenset(self._pressed_mouse_buttons)

    @property
    def last_mouse_pos(self) -> tuple[float, float]:
        with self._lock:
            return self._last_mouse_x, self._last_mouse_y

    @property
    def is_connected(self) -> bool:
        with self._lock:
            if not self._is_ws_open(self._ws) or self._target is None:
                return False
            if self._is_browser_ws and not self._session_id:
                return False
            return True

    def check_alive(self) -> bool:
        """检查底层 WebSocket 与附着会话是否仍存活，若已关闭/分离则立即清理状态。"""
        with self._lock:
            if not self.is_connected:
                if self._ws is not None or self._target is not None:
                    self.disconnect()
                return False
            assert self._ws is not None
            # 非阻塞排空待处理事件，及时捕获 Target.detachedFromTarget / Inspector.detached 或对端关闭
            while True:
                try:
                    raw = self._ws.recv(timeout=0)
                except TimeoutError:
                    break
                except Exception:
                    self.disconnect()
                    return False
                try:
                    msg = json.loads(raw)
                except Exception:
                    continue
                if self._is_detach_event(msg, self._session_id):
                    self.disconnect()
                    return False
            if not self._is_ws_open(self._ws):
                self.disconnect()
                return False
            return True

    @staticmethod
    def _is_detach_event(msg: dict[str, Any], session_id: str | None) -> bool:
        method = msg.get('method')
        if method == 'Target.detachedFromTarget':
            ev_sid = (msg.get('params') or {}).get('sessionId')
            return session_id is None or ev_sid == session_id
        if method == 'Inspector.detached':
            return True
        return False

    def _http_json(self, path: str, method: str = 'GET', *, timeout: float | None = None) -> Any:
        url = f'{self.cdp_http_url}{path}'
        req = urllib.request.Request(url, method=method)
        with _NO_PROXY_OPENER.open(req, timeout=timeout or min(self.timeout, 3.0)) as resp:
            return json.loads(resp.read().decode('utf-8'))

    def _ws_open(self, ws_url: str, *, open_timeout: float | None = None) -> ClientConnection:
        kwargs: dict[str, Any] = {
            'open_timeout': open_timeout if open_timeout is not None else min(self.timeout, 2.5),
            'close_timeout': 2.0,
            'max_size': 32 * 1024 * 1024,
        }
        if _WS_SUPPORTS_PROXY:
            kwargs['proxy'] = None
        if _WS_SUPPORTS_LEGACY:
            kwargs['legacy'] = True
        return ws_connect(ws_url, **kwargs)

    def _send_on_ws(
        self,
        ws: ClientConnection,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        session_id: str | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        self._msg_id += 1
        req_id = self._msg_id
        payload: dict[str, Any] = {'id': req_id, 'method': method}
        if params:
            payload['params'] = params
        if session_id:
            payload['sessionId'] = session_id
        ws.send(json.dumps(payload))
        deadline = time.monotonic() + (timeout if timeout is not None else self.timeout)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f'CDP 命令超时: {method}')
            raw = ws.recv(timeout=remaining)
            msg = json.loads(raw)
            if msg.get('id') != req_id:
                if self._is_detach_event(msg, session_id):
                    raise ConnectionError('CDP 目标会话已分离')
                continue
            if 'error' in msg:
                raise RuntimeError(f'CDP 命令 {method} 报错: {msg["error"]}')
            return msg.get('result', {})

    def _match_target(self, targets: list[CdpTarget]) -> CdpTarget | None:
        if self.url_match:
            needle = self.url_match.lower()
            url_matched = [t for t in targets if needle in t.url.lower()]
            if not url_matched:
                return None
            if self.title_match:
                t_needle = self.title_match.lower()
                for t in url_matched:
                    if t_needle in t.title.lower():
                        return t
            return url_matched[0]
        if self.title_match:
            t_needle = self.title_match.lower()
            for t in targets:
                if t_needle in t.title.lower():
                    return t
        return None

    def _list_http_page_targets(self) -> list[CdpTarget] | None:
        if (
            not self.cdp_http_url
            or self.cdp_http_url.lower() == 'auto'
            or self.cdp_http_url.startswith('ws://')
            or self.cdp_http_url.startswith('wss://')
        ):
            return None
        try:
            items = self._http_json('/json/list', timeout=2.0)
        except Exception:
            return None
        if not isinstance(items, list):
            return None
        targets: list[CdpTarget] = []
        for item in items:
            if not isinstance(item, dict) or item.get('type') != 'page':
                continue
            ws_url = str(item.get('webSocketDebuggerUrl', '')).strip()
            if not ws_url:
                continue
            targets.append(
                CdpTarget(
                    target_id=str(item.get('id', '')),
                    title=str(item.get('title', '')),
                    url=str(item.get('url', '')),
                    ws_url=ws_url,
                )
            )
        return targets

    def _resolve_browser_ws_url(self) -> str | None:
        if self.cdp_http_url.startswith('ws://') or self.cdp_http_url.startswith('wss://'):
            return self.cdp_http_url
        # 显式指定 DevToolsActivePort 文件或 auto 发现模式时直接发现
        if self.active_port_file is not None or not self.cdp_http_url or self.cdp_http_url.lower() == 'auto':
            return discover_browser_ws_from_active_port(self.active_port_file)
        # 若显式配置了 HTTP 端点，仅允许在同机回环且端口完全匹配时回退到 DevToolsActivePort，
        # 防止自定义端口（如 9333）或远端主机误连本机默认 9222 实例。
        parsed = urllib.parse.urlparse(self.cdp_http_url)
        host = (parsed.hostname or '').lower()
        if host not in _LOOPBACK_HOSTS:
            return None
        expected_port = parsed.port or (443 if parsed.scheme == 'https' else 80)
        return discover_browser_ws_from_active_port(expected_port=expected_port)

    def _connect_via_browser_ws(self, *, open_url_if_missing: str | None = None) -> bool:
        browser_ws = self._resolve_browser_ws_url()
        if not browser_ws:
            return False
        ws: ClientConnection | None = None
        try:
            ws = self._ws_open(browser_ws, open_timeout=self.browser_ws_timeout)
            res = self._send_on_ws(ws, 'Target.getTargets', timeout=self.browser_ws_timeout)
            raw_infos = res.get('targetInfos') or []
            targets = [
                CdpTarget(
                    target_id=str(info.get('targetId', '')),
                    title=str(info.get('title', '')),
                    url=str(info.get('url', '')),
                )
                for info in raw_infos
                if isinstance(info, dict) and info.get('type') == 'page' and info.get('targetId')
            ]
            matched = self._match_target(targets)
            if matched is None and open_url_if_missing:
                created = self._send_on_ws(ws, 'Target.createTarget', {'url': open_url_if_missing})
                tid = str(created.get('targetId', ''))
                if tid:
                    matched = CdpTarget(target_id=tid, title=self.title_match, url=open_url_if_missing)
            if matched is None:
                ws.close()
                return False

            attached = self._send_on_ws(
                ws,
                'Target.attachToTarget',
                {'targetId': matched.target_id, 'flatten': True},
            )
            sid = str(attached.get('sessionId', ''))
            if not sid:
                ws.close()
                return False

            self._ws = ws
            self._session_id = sid
            self._is_browser_ws = True
            self._target = matched
            self._send_on_ws(ws, 'Page.enable', session_id=sid)
            return True
        except Exception as exc:
            log.debug(f'通过浏览器级 CDP 连接失败 ({browser_ws}): {exc}')
            if ws is not None:
                try:
                    ws.close()
                except Exception:
                    pass
            self.disconnect()
            return False

    def list_page_targets(self) -> list[CdpTarget]:
        """枚举所有 page 类型标签页（优先 HTTP `/json/list`，失败时在允许条件下回退到浏览器级 WebSocket）。"""
        http_targets = self._list_http_page_targets()
        if http_targets is not None:
            return http_targets

        browser_ws = self._resolve_browser_ws_url()
        if not browser_ws:
            return []
        try:
            with self._ws_open(browser_ws, open_timeout=self.browser_ws_timeout) as ws:
                res = self._send_on_ws(ws, 'Target.getTargets', timeout=self.browser_ws_timeout)
                return [
                    CdpTarget(
                        target_id=str(info.get('targetId', '')),
                        title=str(info.get('title', '')),
                        url=str(info.get('url', '')),
                    )
                    for info in (res.get('targetInfos') or [])
                    if isinstance(info, dict) and info.get('type') == 'page' and info.get('targetId')
                ]
        except Exception:
            return []

    def find_matching_target(self) -> CdpTarget | None:
        return self._match_target(self.list_page_targets())

    def connect(self, target: CdpTarget | None = None) -> bool:
        """连接到匹配的游戏标签页（支持页面级 WS 与 Chrome 144+ 浏览器级 WS）。"""
        with self._lock:
            if target is not None and target.ws_url:
                if self.check_alive() and self._target is not None and self._target.target_id == target.target_id:
                    return True
                self.disconnect()
                try:
                    ws = self._ws_open(target.ws_url)
                    self._ws = ws
                    self._session_id = None
                    self._is_browser_ws = False
                    self._target = target
                    self._send_on_ws(ws, 'Page.enable')
                    return True
                except Exception as exc:
                    log.debug(f'连接页面级 CDP 失败 ({target.ws_url}): {exc}')
                    self.disconnect()
                    return False

            http_targets = self._list_http_page_targets()
            if http_targets is not None:
                matched = self._match_target(http_targets)
                if matched is None:
                    self.disconnect()
                    return False
                if self.check_alive() and self._target is not None and self._target.target_id == matched.target_id:
                    return True
                return self.connect(matched)

            if self.check_alive():
                return True
            return self._connect_via_browser_ws()

    def _ensure_connected(self) -> ClientConnection:
        if not self.check_alive() and not self.connect():
            raise ConnectionError('未找到匹配的浏览器游戏标签页')
        assert self._ws is not None
        return self._ws

    def open_url(self, url: str) -> bool:
        """在已连接 Chrome 中新建或切换到目标 URL 标签页。"""
        with self._lock:
            http_targets = self._list_http_page_targets()
            if http_targets is not None:
                existing = self._match_target(http_targets)
                if existing is not None:
                    return self.connect(existing)
                encoded = urllib.parse.quote(url, safe=':/?&=+#%')
                try:
                    data = self._http_json(f'/json/new?{encoded}', method='PUT')
                except Exception:
                    try:
                        data = self._http_json(f'/json/new?{encoded}', method='GET')
                    except Exception:
                        data = None
                if isinstance(data, dict) and data.get('webSocketDebuggerUrl'):
                    created = CdpTarget(
                        target_id=str(data.get('id', '')),
                        title=str(data.get('title', '')),
                        url=str(data.get('url', url)),
                        ws_url=str(data['webSocketDebuggerUrl']),
                    )
                    return self.connect(created)
                return False

            self.disconnect()
            return self._connect_via_browser_ws(open_url_if_missing=url)

    def disconnect(self) -> None:
        with self._lock:
            if self._ws is not None:
                try:
                    self._ws.close()
                except Exception:
                    pass
            self._ws = None
            self._session_id = None
            self._is_browser_ws = False
            self._target = None
            self._pressed_keys.clear()
            self._pressed_mouse_buttons.clear()

    def close_target(self) -> bool:
        """关闭当前游戏标签页并断开连接。"""
        with self._lock:
            if self._target is None:
                return False
            tid = self._target.target_id
            try:
                if self._is_browser_ws and self._ws is not None:
                    self._send_on_ws(self._ws, 'Target.closeTarget', {'targetId': tid})
                    return True
                req = urllib.request.Request(f'{self.cdp_http_url}/json/close/{tid}', method='GET')
                with _NO_PROXY_OPENER.open(req, timeout=min(self.timeout, 3.0)) as resp:
                    _ = resp.read()
                return True
            except Exception as exc:
                log.error(f'关闭浏览器标签页失败: {exc}')
                return False
            finally:
                self.disconnect()

    def send(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            ws = self._ensure_connected()
            try:
                return self._send_on_ws(ws, method, params, session_id=self._session_id)
            except Exception:
                self.disconnect()
                raise

    def bring_to_front(self) -> bool:
        try:
            self.send('Page.bringToFront')
            return True
        except Exception:
            return False

    def get_viewport_size(self) -> tuple[int, int] | None:
        """查询浏览器当前页面可视视口尺寸 (width, height)。"""
        try:
            metrics = self.send('Page.getLayoutMetrics')
            vp = metrics.get('cssVisualViewport') or metrics.get('visualViewport') or metrics.get('layoutViewport') or {}
            w = int(round(float(vp.get('clientWidth', 0))))
            h = int(round(float(vp.get('clientHeight', 0))))
            if w > 0 and h > 0:
                return w, h
        except Exception as exc:
            log.debug(f'获取浏览器视口尺寸失败: {exc}')
        return None

    def get_stream_container_rect_css(self) -> tuple[float, float, float, float] | None:
        """定位云游戏页面中最大的真正可见 `<video>`/`<canvas>` 容器矩形（优先可见 `<video>`）。"""
        expr = (
            "(() => {"
            "const isVisible = (el) => {"
            "  if (typeof el.checkVisibility === 'function') {"
            "    if (!el.checkVisibility({checkOpacity: true, checkVisibilityCSS: true})) return false;"
            "  }"
            "  let cur = el;"
            "  while (cur && cur.nodeType === 1) {"
            "    const st = getComputedStyle(cur);"
            "    if (st.display === 'none' || st.visibility === 'hidden' || st.visibility === 'collapse') return false;"
            "    if (parseFloat(st.opacity) <= 0.01) return false;"
            "    cur = cur.parentElement;"
            "  }"
            "  return true;"
            "};"
            "const pickLargest = (selector) => {"
            "  let best = null, bestArea = 0;"
            "  for (const el of document.querySelectorAll(selector)) {"
            "    if (!isVisible(el)) continue;"
            "    const r = el.getBoundingClientRect();"
            "    if (r.width >= 320 && r.height >= 180) {"
            "      const area = r.width * r.height;"
            "      if (area > bestArea) { bestArea = area; best = r; }"
            "    }"
            "  }"
            "  return best;"
            "};"
            "const best = pickLargest('video') || pickLargest('canvas');"
            "return best ? {x: best.left, y: best.top, w: best.width, h: best.height} : null;"
            "})()"
        )
        try:
            res = self.send('Runtime.evaluate', {'expression': expr, 'returnByValue': True})
            val = (res.get('result') or {}).get('value')
            if isinstance(val, dict):
                w = float(val.get('w', 0))
                h = float(val.get('h', 0))
                if w >= 320 and h >= 180:
                    return float(val.get('x', 0)), float(val.get('y', 0)), w, h
        except Exception:
            pass
        return None

    def capture_screenshot_rgb(self) -> MatLike | None:
        """抓取浏览器视口 PNG 并解码为 RGB uint8 MatLike（与 OneDragon 截屏色彩空间一致）。"""
        try:
            res = self.send('Page.captureScreenshot', {'format': 'png'})
            b64_data = res.get('data', '')
            if not b64_data:
                return None
            png_bytes = base64.b64decode(b64_data)
            with Image.open(io.BytesIO(png_bytes)) as img:
                return np.array(img.convert('RGB'))
        except Exception as exc:
            log.error(f'CDP 截图失败: {exc}')
            return None

    def _modifier_flags(self, *, extra_key: str | None = None, exclude_pair: tuple[str, str] | None = None) -> int:
        flags = 0
        for key_id, _orig in self._pressed_keys.items():
            if exclude_pair is not None and key_id == exclude_pair:
                continue
            flags |= _MODIFIER_BIT.get(key_id[0], 0)
        if extra_key is not None:
            flags |= _MODIFIER_BIT.get(extra_key, 0)
        return flags

    def _mouse_buttons_mask(self, *, add_button: str | None = None, remove_button: str | None = None) -> int:
        mask = 0
        for btn in self._pressed_mouse_buttons:
            if btn == remove_button:
                continue
            mask |= _MOUSE_BUTTON_MASK.get(btn, 0)
        if add_button is not None:
            mask |= _MOUSE_BUTTON_MASK.get(add_button, 0)
        return mask

    def _active_mouse_button(self) -> str:
        if 'left' in self._pressed_mouse_buttons:
            return 'left'
        for btn in ('right', 'middle', 'back', 'forward'):
            if btn in self._pressed_mouse_buttons:
                return btn
        return 'none'

    def mouse_move(self, x: float, y: float) -> None:
        with self._lock:
            ws = self._ensure_connected()
            self._last_mouse_x = float(x)
            self._last_mouse_y = float(y)
            try:
                self._send_on_ws(
                    ws,
                    'Input.dispatchMouseEvent',
                    {
                        'type': 'mouseMoved',
                        'x': self._last_mouse_x,
                        'y': self._last_mouse_y,
                        'button': self._active_mouse_button(),
                        'buttons': self._mouse_buttons_mask(),
                        'modifiers': self._modifier_flags(),
                    },
                    session_id=self._session_id,
                )
            except Exception:
                self.disconnect()
                raise

    def mouse_down(self, x: float, y: float, button: str = 'left') -> None:
        with self._lock:
            ws = self._ensure_connected()
            self._last_mouse_x = float(x)
            self._last_mouse_y = float(y)
            next_mask = self._mouse_buttons_mask(add_button=button)
            try:
                self._send_on_ws(
                    ws,
                    'Input.dispatchMouseEvent',
                    {
                        'type': 'mousePressed',
                        'x': self._last_mouse_x,
                        'y': self._last_mouse_y,
                        'button': button,
                        'buttons': next_mask,
                        'clickCount': 1,
                        'modifiers': self._modifier_flags(),
                    },
                    session_id=self._session_id,
                )
                self._pressed_mouse_buttons.add(button)
            except Exception:
                self.disconnect()
                raise

    def mouse_up(self, x: float, y: float, button: str = 'left') -> None:
        with self._lock:
            ws = self._ensure_connected()
            self._last_mouse_x = float(x)
            self._last_mouse_y = float(y)
            next_mask = self._mouse_buttons_mask(remove_button=button)
            try:
                self._send_on_ws(
                    ws,
                    'Input.dispatchMouseEvent',
                    {
                        'type': 'mouseReleased',
                        'x': self._last_mouse_x,
                        'y': self._last_mouse_y,
                        'button': button,
                        'buttons': next_mask,
                        'clickCount': 1,
                        'modifiers': self._modifier_flags(),
                    },
                    session_id=self._session_id,
                )
                self._pressed_mouse_buttons.discard(button)
            except Exception:
                self.disconnect()
                raise

    def mouse_click(self, x: float, y: float, button: str = 'left', press_time: float = 0.0) -> None:
        self.mouse_move(x, y)
        self.mouse_down(x, y, button=button)
        try:
            if press_time > 0:
                time.sleep(press_time)
        finally:
            self.mouse_up(x, y, button=button)

    def mouse_scroll(self, x: float, y: float, delta_y: float) -> None:
        with self._lock:
            ws = self._ensure_connected()
            self._last_mouse_x = float(x)
            self._last_mouse_y = float(y)
            try:
                self._send_on_ws(
                    ws,
                    'Input.dispatchMouseEvent',
                    {
                        'type': 'mouseWheel',
                        'x': self._last_mouse_x,
                        'y': self._last_mouse_y,
                        'deltaX': 0.0,
                        'deltaY': float(delta_y),
                        'modifiers': self._modifier_flags(),
                    },
                    session_id=self._session_id,
                )
            except Exception:
                self.disconnect()
                raise

    def mouse_drag(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        duration: float = 0.5,
        steps: int = 12,
        *,
        press_wait: float = 0.0,
        release_wait: float = 0.2,
    ) -> None:
        steps = max(2, int(steps))
        self.mouse_move(x1, y1)
        self.mouse_down(x1, y1, button='left')
        try:
            if press_wait > 0:
                time.sleep(float(press_wait))
            step_sleep = max(0.0, float(duration)) / steps
            for i in range(1, steps + 1):
                t = i / steps
                cx = x1 + (x2 - x1) * t
                cy = y1 + (y2 - y1) * t
                self.mouse_move(cx, cy)
                if step_sleep > 0:
                    time.sleep(step_sleep)
            if release_wait > 0:
                time.sleep(float(release_wait))
        finally:
            self.mouse_up(x2, y2, button='left')

    def key_down(self, key_name: str) -> None:
        lower = key_name.strip().lower()
        if lower in {'mouse_left', 'left_click'}:
            self.mouse_down(self._last_mouse_x, self._last_mouse_y, button='left')
            return
        if lower in {'mouse_right', 'right_click'}:
            self.mouse_down(self._last_mouse_x, self._last_mouse_y, button='right')
            return
        if lower in {'mouse_middle', 'middle_click'}:
            self.mouse_down(self._last_mouse_x, self._last_mouse_y, button='middle')
            return

        key, code, vk, text, location, is_keypad = _resolve_cdp_key_meta(key_name)
        key_id = (key, code)
        with self._lock:
            ws = self._ensure_connected()
            params: dict[str, Any] = {
                'type': 'keyDown' if text else 'rawKeyDown',
                'key': key,
                'modifiers': self._modifier_flags(extra_key=key),
            }
            if code:
                params['code'] = code
            if vk:
                params['windowsVirtualKeyCode'] = vk
                params['nativeVirtualKeyCode'] = vk
            if text:
                params['text'] = text
                params['unmodifiedText'] = text
            if location:
                params['location'] = location
            if is_keypad:
                params['isKeypad'] = True
            try:
                self._send_on_ws(ws, 'Input.dispatchKeyEvent', params, session_id=self._session_id)
                self._pressed_keys[key_id] = key_name
            except Exception:
                self.disconnect()
                raise

    def key_up(self, key_name: str) -> None:
        lower = key_name.strip().lower()
        if lower in {'mouse_left', 'left_click'}:
            self.mouse_up(self._last_mouse_x, self._last_mouse_y, button='left')
            return
        if lower in {'mouse_right', 'right_click'}:
            self.mouse_up(self._last_mouse_x, self._last_mouse_y, button='right')
            return
        if lower in {'mouse_middle', 'middle_click'}:
            self.mouse_up(self._last_mouse_x, self._last_mouse_y, button='middle')
            return

        key, code, vk, _text, location, is_keypad = _resolve_cdp_key_meta(key_name)
        key_id = (key, code)
        with self._lock:
            ws = self._ensure_connected()
            params: dict[str, Any] = {
                'type': 'keyUp',
                'key': key,
                'modifiers': self._modifier_flags(exclude_pair=key_id),
            }
            if code:
                params['code'] = code
            if vk:
                params['windowsVirtualKeyCode'] = vk
                params['nativeVirtualKeyCode'] = vk
            if location:
                params['location'] = location
            if is_keypad:
                params['isKeypad'] = True
            try:
                self._send_on_ws(ws, 'Input.dispatchKeyEvent', params, session_id=self._session_id)
                self._pressed_keys.pop(key_id, None)
            except Exception:
                self.disconnect()
                raise

    def key_tap(self, key_name: str, press_time: float = 0.05) -> None:
        self.key_down(key_name)
        try:
            if press_time > 0:
                time.sleep(press_time)
        finally:
            self.key_up(key_name)

    def insert_text(self, text: str) -> None:
        """直接向浏览器当前焦点输入框注入文本（支持中文/特殊字符，无需剪贴板）。"""
        self.send('Input.insertText', {'text': text})

    def release_all_inputs(self) -> None:
        """释放当前记录为按住状态的所有鼠标按键、普通按键与修饰键（供 reset/shutdown 清理）。"""
        with self._lock:
            held_buttons = list(self._pressed_mouse_buttons)
            held_keys = list(reversed(list(self._pressed_keys.values())))
            if not self.check_alive():
                self._pressed_mouse_buttons.clear()
                self._pressed_keys.clear()
                return
            for btn in held_buttons:
                try:
                    self.mouse_up(self._last_mouse_x, self._last_mouse_y, button=btn)
                except Exception:
                    self._pressed_mouse_buttons.discard(btn)
            for key_name in held_keys:
                try:
                    self.key_up(key_name)
                except Exception:
                    pass
            self._pressed_mouse_buttons.clear()
            self._pressed_keys.clear()
