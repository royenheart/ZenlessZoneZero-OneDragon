"""Linux X11 / Xvfb controller unit & live-Xvfb integration tests."""

from __future__ import annotations

import asyncio
import shutil
import subprocess
import time
from typing import Any

import numpy as np
import pytest
from starlette.testclient import TestClient

from one_dragon.base.controller.drag_timing import DragTiming
from one_dragon.base.controller.linux_x11.x11_client import (
    X11WindowClient,
    X11WindowInfo,
    resolve_x11_keysym_name,
)
from one_dragon.base.geometry.point import Point
from zzz_od.backend.backend_context import ZzzBackendContext
from zzz_od.backend.entry.server import create_app
from zzz_od.config.game_config import GameConfig
from zzz_od.context.zzz_context import ZContext
from zzz_od.controller.zzz_linux_x11_controller import ZLinuxX11Controller
from zzz_od.operation.enter_game.open_game import OpenGame


class _FakeX11Client:
    """In-memory mock of X11WindowClient for deterministic contract & timing tests."""

    def __init__(self, win: X11WindowInfo | None = None, rgb: tuple[int, int, int] = (210, 50, 30)) -> None:
        self.display_name = ':99'
        self.win = win
        self.rgb = rgb
        self.events: list[dict[str, Any]] = []
        self.closed_windows: list[int] = []
        self.focused_windows: list[int] = []
        self.disconnected = False
        self.is_connected = True

    def connect(self) -> bool:
        return True

    def disconnect(self) -> None:
        self.disconnected = True
        self.is_connected = False

    def find_window(self, title_match: str, **_kwargs: Any) -> X11WindowInfo | None:
        if self.win is None:
            return None
        needle = title_match.strip().lower()
        if not needle or needle in self.win.title.lower() or needle in self.win.wm_class.lower():
            return self.win
        return None

    def get_window_info(self, win_id: int) -> X11WindowInfo | None:
        if self.win is not None and self.win.window_id == win_id:
            return self.win
        return None

    def capture_rect_rgb(self, x: int, y: int, width: int, height: int) -> np.ndarray | None:
        self.events.append({'op': 'capture', 'rect': (x, y, width, height)})
        arr = np.zeros((height, width, 3), dtype=np.uint8)
        arr[:, :] = self.rgb
        return arr

    def focus_window(self, win_id: int) -> bool:
        self.focused_windows.append(win_id)
        return True

    def close_window(self, win_id: int) -> bool:
        self.closed_windows.append(win_id)
        self.win = None
        return True

    def mouse_move(self, x: int, y: int) -> None:
        self.events.append({'op': 'mouse_move', 'x': x, 'y': y, 'ts': time.monotonic()})

    def mouse_move_relative(self, dx: int, dy: int) -> None:
        self.events.append({'op': 'mouse_move_rel', 'dx': dx, 'dy': dy, 'ts': time.monotonic()})

    def mouse_click(self, x: int, y: int, button: str = 'left', press_time: float = 0.05) -> None:
        self.events.append({'op': 'mouse_click', 'x': x, 'y': y, 'button': button, 'press_time': press_time})

    def mouse_scroll(self, x: int, y: int, down: int) -> None:
        self.events.append({'op': 'mouse_scroll', 'x': x, 'y': y, 'down': down})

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
        self.events.append(
            {
                'op': 'mouse_drag',
                'x1': x1,
                'y1': y1,
                'x2': x2,
                'y2': y2,
                'duration': duration,
                'steps': steps,
                'press_wait': press_wait,
                'release_wait': release_wait,
            }
        )

    def key_down(self, key_name: str) -> None:
        self.events.append({'op': 'key_down', 'key': key_name})

    def key_up(self, key_name: str) -> None:
        self.events.append({'op': 'key_up', 'key': key_name})

    def key_tap(self, key_name: str, press_time: float = 0.05) -> None:
        self.events.append({'op': 'key_tap', 'key': key_name, 'press_time': press_time})

    def type_text(self, text: str, interval: float = 0.02) -> None:
        self.events.append({'op': 'type_text', 'text': text, 'interval': interval})

    def release_all_inputs(self) -> None:
        self.events.append({'op': 'release_all'})


def test_resolve_x11_keysym_name() -> None:
    assert resolve_x11_keysym_name('w') == ('w', False)
    assert resolve_x11_keysym_name('A') == ('A', True)
    assert resolve_x11_keysym_name('esc') == ('Escape', False)
    assert resolve_x11_keysym_name('numpad_5') == ('KP_5', False)
    assert resolve_x11_keysym_name('ctrl_r') == ('Control_R', False)
    assert resolve_x11_keysym_name('!') == ('exclam', True)
    assert resolve_x11_keysym_name('-') == ('minus', False)


def test_linux_x11_controller_scaling_letterbox_inputs_and_drag_timing() -> None:
    # 1280x1024 window at offset (100, 50) -> 16:9 aspect-fit content rect is (100, 202, 1280, 720)
    win = X11WindowInfo(
        window_id=0x12345,
        title='云·绝区零',
        wm_class='steam_proton',
        x=100,
        y=50,
        width=1280,
        height=1024,
    )
    fake_x11 = _FakeX11Client(win=win, rgb=(210, 50, 30))
    ctrl = ZLinuxX11Controller(game_config=GameConfig(1), x11_display=':99', title_match='绝区零')
    ctrl.x11 = fake_x11  # type: ignore[assignment]
    ctrl.game_win.x11 = fake_x11  # type: ignore[assignment]

    assert ctrl.init_game_win() is True
    assert ctrl.is_game_window_ready is True
    assert (ctrl.center_point.x, ctrl.center_point.y) == (960, 540)
    rect = ctrl.game_win.win_rect
    assert rect is not None
    assert (rect.x1, rect.y1, rect.width, rect.height) == (100, 202, 1280, 720)

    # Screenshot crops centered 16:9 rect and resizes to 1920x1080 RGB
    _ts, shot = ctrl.screenshot()
    assert shot is not None and shot.shape == (1080, 1920, 3)
    assert tuple(int(v) for v in shot[540, 960]) == (210, 50, 30)
    cap_ev = next(e for e in fake_x11.events if e['op'] == 'capture')
    assert cap_ev['rect'] == (100, 202, 1280, 720)

    # Click maps (960, 100) -> (100 + 640, 202 + 67) = (740, 269)
    assert ctrl.click(Point(960, 100), press_time=0.04, pc_alt=True) is True
    assert ctrl.click(Point(-5, 100)) is False
    click_ev = [e for e in fake_x11.events if e['op'] == 'mouse_click'][-1]
    assert (click_ev['x'], click_ev['y']) == (740, 269)
    assert any(e['op'] == 'key_down' and e['key'] == 'alt' for e in fake_x11.events)
    assert any(e['op'] == 'key_up' and e['key'] == 'alt' for e in fake_x11.events)

    # Scroll keeps positive-down contract
    ctrl.scroll(3, pos=Point(960, 540))
    ctrl.scroll(-2, pos=Point(960, 540))
    scrolls = [e for e in fake_x11.events if e['op'] == 'mouse_scroll']
    assert scrolls[-2]['down'] == 3 and scrolls[-1]['down'] == -2

    # Drag honors all DragTiming fields
    ctrl.drag_to(
        Point(1200, 540),
        start=Point(600, 540),
        timing=DragTiming(press_wait=0.6, move_duration=0.4, release_wait=1.0),
    )
    drag_ev = [e for e in fake_x11.events if e['op'] == 'mouse_drag'][-1]
    assert drag_ev['press_wait'] == 0.6
    assert drag_ev['duration'] == 0.4
    assert drag_ev['release_wait'] == 1.0

    # Relative camera turn preserves held normal attack button (uses native XTest relative motion)
    ctrl.normal_attack(press=True)
    ctrl.turn_by_distance(80)
    rel_ev = [e for e in fake_x11.events if e['op'] == 'mouse_move_rel'][-1]
    assert (rel_ev['dx'], rel_ev['dy']) == (80, 0)

    # Text input & cleanup
    ctrl.input_str('Abc-123!')
    assert any(e['op'] == 'type_text' and e['text'] == 'Abc-123!' for e in fake_x11.events)
    ctrl.close_game()
    assert 0x12345 in fake_x11.closed_windows
    assert ctrl.is_game_window_ready is False
    ctrl.cleanup_after_app_shutdown()
    assert any(e['op'] == 'release_all' for e in fake_x11.events)
    assert fake_x11.disconnected is True


def test_linux_x11_backend_and_instance_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OD_CONTROLLER_MODE', 'linux_x11')
    monkeypatch.setenv('OD_X11_DISPLAY', ':98')
    monkeypatch.setenv('OD_DISABLE_TELEMETRY', '1')

    ctx = ZContext()
    backend = ZzzBackendContext(ctx)
    asyncio.run(backend.start())
    try:
        assert isinstance(ctx.controller, ZLinuxX11Controller)
        assert ctx.controller.x11_display == ':98'

        fake_x11 = _FakeX11Client(
            win=X11WindowInfo(0x20001, '云·绝区零', 'steam_proton', 0, 0, 1920, 1080),
            rgb=(30, 180, 90),
        )
        ctx.controller.x11 = fake_x11  # type: ignore[assignment]
        ctx.controller.game_win.x11 = fake_x11  # type: ignore[assignment]

        # Run OpenGame through real RunSlot (reuses existing window)
        ok, fut = backend.start_run('mcp', lambda c: OpenGame(c))
        assert ok is True and fut is not None
        assert fut.result(timeout=10).success is True

        txt_res = backend.input_text('test-x11')
        assert txt_res['success'] is True and txt_res['method'] == 'x11_keyboard'

        app = create_app(backend)
        with TestClient(app) as tc:
            w = tc.get('/game/window').json()
            assert w['is_win_valid'] is True and w['width'] == 1920 and w['height'] == 1080
            cap = tc.get('/game/capture')
            assert cap.status_code == 200 and cap.headers['content-type'].startswith('image/png')

        # Switching instance with different x11_display rebuilds controller
        monkeypatch.setenv('OD_X11_DISPLAY', ':97')
        old_ctrl = ctx.controller
        ctx.on_switch_instance()
        assert isinstance(ctx.controller, ZLinuxX11Controller)
        assert ctx.controller is not old_ctrl
        assert ctx.controller.x11_display == ':97'
    finally:
        if ctx.controller is not None:
            ctx.controller.cleanup_after_app_shutdown()
        backend.run_slot._executor.shutdown(wait=False)


@pytest.mark.skipif(shutil.which('Xvfb') is None, reason='Xvfb not installed')
def test_real_xvfb_capture_and_xtest_smoke() -> None:
    """Smoke-test real libX11 + libXtst against a real ephemeral Xvfb display."""
    display = ':197'
    xvfb = subprocess.Popen(
        ['Xvfb', display, '-screen', '0', '640x360x24', '-ac'],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    client = X11WindowClient(display=display)
    try:
        connected = False
        for _ in range(25):
            if client.connect():
                connected = True
                break
            time.sleep(0.1)
        assert connected is True
        assert client.get_screen_size() == (640, 360)
        img = client.capture_rect_rgb(0, 0, 640, 360)
        assert img is not None and img.shape == (360, 640, 3) and img.dtype == np.uint8
        # Exercise real XTest motion, relative motion, button, key, and cleanup
        client.mouse_move(100, 100)
        client.mouse_move_relative(25, -10)
        client.mouse_click(120, 120, press_time=0.01)
        client.key_down('w')
        client.key_down('ctrl_l')
        client.key_tap('A', press_time=0.01)
        client.key_tap('!', press_time=0.01)
        client.release_all_inputs()
        assert not client.pressed_mouse_buttons

        # Partially off-screen capture pads cleanly to requested dimensions; fully off-screen returns None
        padded = client.capture_rect_rgb(-50, 0, 200, 100)
        assert padded is not None and padded.shape == (100, 200, 3)
        assert client.capture_rect_rgb(-300, 0, 100, 100) is None
        assert client.capture_rect_rgb(900, 0, 100, 100) is None
    finally:
        client.disconnect()
        xvfb.terminate()
        try:
            xvfb.wait(timeout=5)
        except subprocess.TimeoutExpired:
            xvfb.kill()


def test_linux_x11_regressions_title_switch_stale_refresh_and_release_when_unready() -> None:
    win_a = X11WindowInfo(0xA001, 'Title-A', 'cls', 0, 0, 1920, 1080)
    fake = _FakeX11Client(win=win_a, rgb=(100, 120, 140))
    ctrl = ZLinuxX11Controller(game_config=GameConfig(1), x11_display=':99', title_match='Title-A')
    ctrl.x11 = fake  # type: ignore[assignment]
    ctrl.game_win.x11 = fake  # type: ignore[assignment]

    assert ctrl.init_game_win() is True
    assert ctrl.game_win.window_id == 0xA001

    # Updating title matcher invalidates stale cached window immediately
    ctrl.set_window_title('Title-B')
    assert ctrl.game_win.window_id is None
    assert ctrl.is_game_window_ready is False

    # Re-attach to Title-A, press 'w', then vanish the window:
    # 1) failed refresh_geometry aborts screenshot & click instead of hitting stale rect
    # 2) btn_release('w') still emits key_up so XTest key never gets stuck
    ctrl.set_window_title('Title-A')
    assert ctrl.init_game_win() is True
    ctrl.btn_press('w')
    fake.win = None  # window closed inside liveness interval
    assert ctrl.get_screenshot() is None
    assert ctrl.click(Point(960, 540)) is False
    ctrl.btn_release('w')
    assert any(e['op'] == 'key_up' and e['key'] == 'w' for e in fake.events)


def test_x11_shift_ownership_across_key_events_and_type_text() -> None:
    """Verify auto-shift and manual Shift never prematurely release each other."""
    sent_keys: list[tuple[int, int]] = []  # (keycode, is_press)
    keycodes = {'Shift_L': 50, 'Shift_R': 62, 'A': 38, 'B': 56, 'a': 38}

    class _StubX11:
        def XFlush(self, _dpy: int) -> int:
            return 0

    class _StubXtst:
        def XTestFakeKeyEvent(self, _dpy: int, kc: int, is_press: int, _delay: int) -> int:
            sent_keys.append((kc, is_press))
            return 1

    client = X11WindowClient(display=':99')
    client._dpy = 1
    client._x11 = _StubX11()  # type: ignore[assignment]
    client._xtst = _StubXtst()  # type: ignore[assignment]
    client._keycode_for_keysym_name = lambda name: keycodes.get(name, 0)  # type: ignore[method-assign]

    # Sequence: key_down('A') -> key_down('shift') -> key_up('shift') -> key_down('B')
    # Shift_L (50) must stay physically down until both A and B are released
    client.key_down('A')
    client.key_down('shift')
    client.key_up('shift')
    assert (50, 0) not in sent_keys
    client.key_down('B')
    assert client._auto_shift_keycode == 50
    client.key_up('A')
    assert (50, 0) not in sent_keys
    client.key_up('B')
    assert sent_keys[-1] == (50, 0)

    # type_text('A') while manual Shift_L is held must NOT release Shift_L
    sent_keys.clear()
    client.key_down('shift')
    client.type_text('A', interval=0.0)
    assert (50, 0) not in sent_keys
    client.key_up('shift')
    assert sent_keys[-1] == (50, 0)

    # Exhaustive check across all 180 valid press/release permutations of (shift / shift_r, A, B)
    import itertools

    for shift_name in ('shift', 'shift_r'):
        actions = [(op, key) for key in (shift_name, 'A', 'B') for op in ('down', 'up')]
        for seq in itertools.permutations(actions):
            if any(seq.index(('up', k)) < seq.index(('down', k)) for k in (shift_name, 'A', 'B')):
                continue
            down: set[int] = set()

            class _TrackXtst:
                def XTestFakeKeyEvent(self, _dpy: int, kc: int, is_press: int, _delay: int) -> int:
                    if is_press:
                        down.add(kc)
                    else:
                        down.discard(kc)
                    return 1

            c = X11WindowClient(display=':99')
            c._dpy = 1
            c._x11 = _StubX11()  # type: ignore[assignment]
            c._xtst = _TrackXtst()  # type: ignore[assignment]
            c._keycode_for_keysym_name = lambda name: keycodes.get(name, 0)  # type: ignore[method-assign]
            for op, key in seq:
                getattr(c, f'key_{op}')(key)
                if c._auto_shift_owners:
                    assert {50, 62} & down, f'Shift dropped prematurely in {seq} after ({op}, {key})'
            assert not down, f'Leaked pressed keys {down} after {seq}'

    # Overlapping both Shift_R and Shift_L must never orphan Shift_R
    down_both: set[int] = set()

    class _TrackBoth:
        def XTestFakeKeyEvent(self, _dpy: int, kc: int, is_press: int, _delay: int) -> int:
            if is_press:
                down_both.add(kc)
            else:
                down_both.discard(kc)
            return 1

    c_both = X11WindowClient(display=':99')
    c_both._dpy = 1
    c_both._x11 = _StubX11()  # type: ignore[assignment]
    c_both._xtst = _TrackBoth()  # type: ignore[assignment]
    c_both._keycode_for_keysym_name = lambda name: keycodes.get(name, 0)  # type: ignore[method-assign]
    for op, key in (
        ('down', 'shift_r'),
        ('down', 'A'),
        ('up', 'shift_r'),
        ('down', 'shift'),
        ('down', 'B'),
        ('up', 'A'),
        ('up', 'B'),
        ('up', 'shift'),
    ):
        getattr(c_both, f'key_{op}')(key)
        if c_both._auto_shift_owners:
            assert {50, 62} & down_both
    assert not down_both, f'Orphaned Shift key(s): {down_both}'
