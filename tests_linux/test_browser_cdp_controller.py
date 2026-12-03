"""Linux headless & Browser CDP controller end-to-end offline tests."""

from __future__ import annotations

import asyncio
import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np
from PIL import Image
import pytest
from starlette.testclient import TestClient
from websockets.sync.server import serve as ws_serve

from one_dragon.base.controller.browser_cdp.cdp_client import (
    CdpBrowserClient,
    compute_aspect_fit_rect,
    discover_browser_ws_from_active_port,
    resolve_cdp_key,
)
from one_dragon.base.controller.drag_timing import DragTiming
from one_dragon.base.geometry.point import Point
from zzz_od.backend.backend_context import ZzzBackendContext
from zzz_od.backend.entry.server import create_app
from zzz_od.backend.mcp.app import create_mcp_server
from zzz_od.context.zzz_context import ZContext
from zzz_od.controller.zzz_browser_controller import ZBrowserController
from zzz_od.operation.enter_game.open_game import OpenGame


def _make_rgb_png_b64(width: int = 1280, height: int = 720, color: tuple[int, int, int] = (220, 40, 20)) -> str:
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[:, :] = color
    buf = io.BytesIO()
    Image.fromarray(arr, mode='RGB').save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode('ascii')


def _make_letterboxed_png_b64(
    viewport_w: int = 1280,
    viewport_h: int = 1024,
    dpr: int = 1,
    stream_color: tuple[int, int, int] = (220, 40, 20),
) -> str:
    """Create a PNG with black top/bottom letterbox bars and colored centered 16:9 stream."""
    img_w = viewport_w * dpr
    img_h = viewport_h * dpr
    arr = np.zeros((img_h, img_w, 3), dtype=np.uint8)
    cx, cy, cw, ch = compute_aspect_fit_rect(0, 0, float(viewport_w), float(viewport_h), 1920, 1080)
    x1 = int(round(cx * dpr))
    y1 = int(round(cy * dpr))
    x2 = int(round((cx + cw) * dpr))
    y2 = int(round((cy + ch) * dpr))
    arr[y1:y2, x1:x2] = stream_color
    buf = io.BytesIO()
    Image.fromarray(arr, mode='RGB').save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode('ascii')


class _MockCdpHarness:
    """In-process mock Chrome CDP server supporting both HTTP /json/list and Chrome 136+ Browser WS."""

    def __init__(
        self,
        *,
        enable_http_list: bool = True,
        viewport: tuple[int, int] = (1280, 720),
        png_b64: str | None = None,
    ) -> None:
        self.enable_http_list = enable_http_list
        self.viewport = viewport
        self.png_b64 = png_b64 or _make_rgb_png_b64(viewport[0], viewport[1], color=(220, 40, 20))
        self.stream_rect_override: dict[str, float] | None = None
        self.recorded_commands: list[dict[str, Any]] = []
        self.closed_targets: list[str] = []
        self.active_sockets: list[Any] = []
        self.targets: list[dict[str, str]] = [
            {
                'id': 'tab-cloud-1',
                'targetId': 'tab-cloud-1',
                'type': 'page',
                'title': '云·绝区零',
                'url': 'https://zzz.mihoyo.com/cloud-feat/#/',
            }
        ]
        self._ws_server: Any = None
        self._ws_thread: threading.Thread | None = None
        self._http_server: HTTPServer | None = None
        self._http_thread: threading.Thread | None = None
        self.ws_port: int = 0
        self.http_port: int = 0

    def _ws_handler(self, websocket: Any) -> None:
        self.active_sockets.append(websocket)
        try:
            for raw in websocket:
                msg = json.loads(raw)
                req_id = msg.get('id')
                method = msg.get('method', '')
                params = msg.get('params') or {}
                self.recorded_commands.append(
                    {'method': method, 'params': params, 'sessionId': msg.get('sessionId'), 'ts': time.monotonic()}
                )

                result: dict[str, Any] = {}
                if method == 'Target.getTargets':
                    result = {'targetInfos': self.targets}
                elif method == 'Target.createTarget':
                    tid = f'tab-created-{len(self.targets) + 1}'
                    self.targets.append(
                        {
                            'id': tid,
                            'targetId': tid,
                            'type': 'page',
                            'title': '云·绝区零',
                            'url': params.get('url', ''),
                        }
                    )
                    result = {'targetId': tid}
                elif method == 'Target.attachToTarget':
                    result = {'sessionId': f"sess-{params.get('targetId')}"}
                elif method == 'Target.closeTarget':
                    tid = str(params.get('targetId', ''))
                    self.closed_targets.append(tid)
                    self.targets = [t for t in self.targets if t['targetId'] != tid]
                    result = {'success': True}
                elif method == 'Page.getLayoutMetrics':
                    result = {'cssVisualViewport': {'clientWidth': self.viewport[0], 'clientHeight': self.viewport[1]}}
                elif method == 'Page.captureScreenshot':
                    result = {'data': self.png_b64}
                elif method == 'Runtime.evaluate':
                    result = {'result': {'type': 'object', 'value': self.stream_rect_override}}
                elif method in {'Page.enable', 'Page.bringToFront', 'Input.dispatchMouseEvent', 'Input.dispatchKeyEvent', 'Input.insertText'}:
                    result = {}

                websocket.send(json.dumps({'id': req_id, 'result': result}))
        finally:
            if websocket in self.active_sockets:
                self.active_sockets.remove(websocket)

    def push_event(self, method: str, params: dict[str, Any]) -> None:
        payload = json.dumps({'method': method, 'params': params})
        for ws in list(self.active_sockets):
            ws.send(payload)

    def force_close_all_sockets(self) -> None:
        for ws in list(self.active_sockets):
            ws.close()

    def start(self) -> None:
        self._ws_server = ws_serve(self._ws_handler, '127.0.0.1', 0)
        self.ws_port = int(self._ws_server.socket.getsockname()[1])
        self._ws_thread = threading.Thread(target=self._ws_server.serve_forever, daemon=True)
        self._ws_thread.start()

        harness = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path == '/json/list' and harness.enable_http_list:
                    payload = [
                        {
                            'id': t['id'],
                            'type': 'page',
                            'title': t['title'],
                            'url': t['url'],
                            'webSocketDebuggerUrl': f'ws://127.0.0.1:{harness.ws_port}/devtools/page/{t["id"]}',
                        }
                        for t in harness.targets
                    ]
                    self._send_json(payload)
                elif self.path.startswith('/json/close/'):
                    tid = self.path.split('/json/close/', 1)[1]
                    harness.closed_targets.append(tid)
                    harness.targets = [t for t in harness.targets if t['id'] != tid]
                    # Real Chrome returns plain text "Target is closing" rather than JSON
                    raw = b'Target is closing'
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/plain; charset=UTF-8')
                    self.send_header('Content-Length', str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_PUT(self) -> None:
                if self.path.startswith('/json/new?'):
                    tid = f'tab-new-{len(harness.targets) + 1}'
                    url = self.path.split('/json/new?', 1)[1]
                    harness.targets.append({'id': tid, 'targetId': tid, 'type': 'page', 'title': '云·绝区零', 'url': url})
                    self._send_json(
                        {
                            'id': tid,
                            'type': 'page',
                            'title': '云·绝区零',
                            'url': url,
                            'webSocketDebuggerUrl': f'ws://127.0.0.1:{harness.ws_port}/devtools/page/{tid}',
                        }
                    )
                else:
                    self.send_response(404)
                    self.end_headers()

            def _send_json(self, obj: Any) -> None:
                raw = json.dumps(obj).encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self._http_server = HTTPServer(('127.0.0.1', 0), _Handler)
        self.http_port = int(self._http_server.server_address[1])
        self._http_thread = threading.Thread(target=self._http_server.serve_forever, daemon=True)
        self._http_thread.start()

    def stop(self) -> None:
        if self._http_server is not None:
            self._http_server.shutdown()
            self._http_server.server_close()
        if self._ws_server is not None:
            self._ws_server.shutdown()


@pytest.fixture
def mock_cdp_http() -> Any:
    h = _MockCdpHarness(enable_http_list=True, viewport=(1280, 720))
    h.start()
    try:
        yield h
    finally:
        h.stop()


@pytest.fixture
def mock_cdp_browser_ws(tmp_path: Path) -> Any:
    h = _MockCdpHarness(enable_http_list=False, viewport=(1280, 720))
    h.start()
    port_file = tmp_path / 'DevToolsActivePort'
    port_file.write_text(f'{h.ws_port}\n/devtools/browser/test-uuid\n', encoding='utf-8')
    try:
        yield h, port_file
    finally:
        h.stop()


def test_resolve_cdp_key_mappings() -> None:
    assert resolve_cdp_key('w') == ('w', 'KeyW', 87, 'w')
    assert resolve_cdp_key('A') == ('A', 'KeyA', 65, 'A')
    assert resolve_cdp_key('esc') == ('Escape', 'Escape', 27, '')
    assert resolve_cdp_key('space') == (' ', 'Space', 32, ' ')
    assert resolve_cdp_key('3') == ('3', 'Digit3', 51, '3')
    assert resolve_cdp_key('numpad_1') == ('1', 'Numpad1', 97, '1')
    assert resolve_cdp_key('alt') == ('Alt', 'AltLeft', 18, '')
    assert resolve_cdp_key('control') == ('Control', 'ControlLeft', 17, '')
    assert resolve_cdp_key('page_down') == ('PageDown', 'PageDown', 34, '')
    assert resolve_cdp_key('-') == ('-', 'Minus', 189, '-')
    assert resolve_cdp_key('[') == ('[', 'BracketLeft', 219, '[')
    assert resolve_cdp_key('f2') == ('F2', 'F2', 113, '')


def test_cdp_http_mode_screenshot_rgb_scaling_and_inputs(mock_cdp_http: _MockCdpHarness) -> None:
    from zzz_od.config.game_config import GameConfig

    ctrl = ZBrowserController(
        game_config=GameConfig(1),
        cdp_url=f'http://127.0.0.1:{mock_cdp_http.http_port}',
        url_match='zzz.mihoyo.com/cloud',
    )
    try:
        assert ctrl.init_game_win() is True
        assert ctrl.is_game_window_ready is True
        assert ctrl.game_win.is_win_scale is True
        assert (ctrl.center_point.x, ctrl.center_point.y) == (960, 540)
        assert ctrl.screenshot_method == 'cdp'
        assert ctrl.screenshot_controller.init_screenshot('bitblt') is True

        # Screenshot must decode to RGB (NOT BGR!) and scale 1280x720 -> 1920x1080
        _ts, img = ctrl.screenshot()
        assert img is not None
        assert img.shape == (1080, 1920, 3)
        assert tuple(int(v) for v in img[100, 100]) == (220, 40, 20)

        # Clicking (960, 540) in 1920x1080 must map to (640, 360) in 1280x720 CSS viewport
        assert ctrl.click(Point(960, 540)) is True
        assert ctrl.click(Point(-10, 540)) is False
        assert ctrl.click(Point(2500, 540)) is False
        mouse_pressed = [
            c for c in mock_cdp_http.recorded_commands
            if c['method'] == 'Input.dispatchMouseEvent' and c['params'].get('type') == 'mousePressed'
        ]
        assert mouse_pressed and mouse_pressed[-1]['params']['x'] == 640.0 and mouse_pressed[-1]['params']['y'] == 360.0

        # mouse_move & scroll contract: down > 0 scrolls downward (positive CDP deltaY)
        assert ctrl.mouse_move(Point(1920, 1080)) is True
        assert ctrl.mouse_move(Point(-1, 0)) is False
        ctrl.scroll(2, pos=Point(960, 540))
        ctrl.scroll(-2, pos=Point(960, 540))
        wheels = [
            c for c in mock_cdp_http.recorded_commands
            if c['method'] == 'Input.dispatchMouseEvent' and c['params'].get('type') == 'mouseWheel'
        ]
        assert len(wheels) >= 2
        assert wheels[-2]['params']['deltaY'] == 240.0
        assert wheels[-1]['params']['deltaY'] == -240.0

        # Drag carries button='left' & buttons=1 on intermediate mouseMoved and honors DragTiming
        before_drag_idx = len(mock_cdp_http.recorded_commands)
        ctrl.drag_to(
            Point(1200, 540),
            start=Point(600, 540),
            timing=DragTiming(press_wait=0.05, move_duration=0.1, release_wait=0.06),
        )
        drag_cmds = [
            c for c in mock_cdp_http.recorded_commands[before_drag_idx:]
            if c['method'] == 'Input.dispatchMouseEvent'
        ]
        pressed_evt = next(c for c in drag_cmds if c['params']['type'] == 'mousePressed')
        moved_during_drag = [
            c for c in drag_cmds[drag_cmds.index(pressed_evt) + 1 :]
            if c['params']['type'] == 'mouseMoved'
        ]
        released_evt = next(c for c in drag_cmds if c['params']['type'] == 'mouseReleased')
        assert moved_during_drag
        assert all(c['params']['button'] == 'left' and c['params']['buttons'] == 1 for c in moved_during_drag)
        assert released_evt['params']['buttons'] == 0
        assert (moved_during_drag[0]['ts'] - pressed_evt['ts']) >= 0.04
        assert (released_evt['ts'] - moved_during_drag[-1]['ts']) >= 0.05

        # Compatibility adapters + reset() releases held ctrl, w, and mouse_left accurately
        ctrl.enable_background_mode('xbox')
        assert ctrl.background_mode is False
        ctrl.enable_foreground_mode()
        ctrl.btn_controller.press('w', press_time=0.02)
        ctrl.keyboard_controller.keyboard.type('测试输入123')
        inserts = [c for c in mock_cdp_http.recorded_commands if c['method'] == 'Input.insertText']
        assert inserts and inserts[-1]['params']['text'] == '测试输入123'

        ctrl.cdp.key_down('ctrl')
        ctrl.cdp.key_down('w')
        ctrl.cdp.key_down('mouse_left')
        reset_idx = len(mock_cdp_http.recorded_commands)
        ctrl.btn_controller.reset()
        reset_cmds = mock_cdp_http.recorded_commands[reset_idx:]
        key_ups = [c['params'] for c in reset_cmds if c['method'] == 'Input.dispatchKeyEvent' and c['params']['type'] == 'keyUp']
        mouse_ups = [c['params'] for c in reset_cmds if c['method'] == 'Input.dispatchMouseEvent' and c['params']['type'] == 'mouseReleased']
        assert any(k['key'] == 'Control' and k['code'] == 'ControlLeft' and k['windowsVirtualKeyCode'] == 17 for k in key_ups)
        assert any(k['key'] == 'w' and k['code'] == 'KeyW' and k['windowsVirtualKeyCode'] == 87 for k in key_ups)
        assert any(m['button'] == 'left' for m in mouse_ups)
    finally:
        ctrl.cleanup_after_app_shutdown()


def test_letterboxed_viewport_and_hidpi_screenshot_crop_and_mapping() -> None:
    from zzz_od.config.game_config import GameConfig

    # 1280x1024 CSS viewport at DPR=2 (2560x2048 PNG) with black letterbox bars + red 16:9 stream
    png_b64 = _make_letterboxed_png_b64(1280, 1024, dpr=2, stream_color=(220, 40, 20))
    harness = _MockCdpHarness(enable_http_list=True, viewport=(1280, 1024), png_b64=png_b64)
    harness.start()
    ctrl = ZBrowserController(
        game_config=GameConfig(1),
        cdp_url=f'http://127.0.0.1:{harness.http_port}',
        url_match='zzz.mihoyo.com/cloud',
    )
    try:
        assert ctrl.init_game_win() is True
        rect = ctrl.game_win.win_rect
        assert rect is not None
        assert (rect.x1, rect.y1, rect.width, rect.height) == (0, 152, 1280, 720)

        # Game coordinate (960, 100) maps into centered 1280x720 at y=152 -> (640, 219)
        assert ctrl.click(Point(960, 100)) is True
        pressed = [
            c['params'] for c in harness.recorded_commands
            if c['method'] == 'Input.dispatchMouseEvent' and c['params'].get('type') == 'mousePressed'
        ]
        assert pressed and pressed[-1]['x'] == 640.0 and pressed[-1]['y'] == 219.0

        # Cropped screenshot removes black letterbox bars and preserves stream RGB at top/bottom rows
        _ts, img = ctrl.screenshot()
        assert img is not None and img.shape == (1080, 1920, 3)
        assert tuple(int(v) for v in img[20, 960]) == (220, 40, 20)
        assert tuple(int(v) for v in img[1060, 960]) == (220, 40, 20)
    finally:
        ctrl.cleanup_after_app_shutdown()
        harness.stop()


def test_url_match_rejects_unrelated_same_title_tab() -> None:
    harness = _MockCdpHarness(enable_http_list=True, viewport=(1280, 720))
    harness.targets = [
        {
            'id': 'tab-wiki',
            'targetId': 'tab-wiki',
            'type': 'page',
            'title': '绝区零 Wiki - 角色攻略',
            'url': 'https://wiki.example.com/zzz',
        }
    ]
    harness.start()
    client = CdpBrowserClient(
        cdp_http_url=f'http://127.0.0.1:{harness.http_port}',
        url_match='zzz.mihoyo.com/cloud',
        title_match='绝区零',
    )
    try:
        assert client.find_matching_target() is None
        assert client.connect() is False
        # open_url must create a new target instead of hijacking the wiki tab
        assert client.open_url('https://zzz.mihoyo.com/cloud-feat/') is True
        assert client.target is not None and client.target.target_id != 'tab-wiki'
    finally:
        client.disconnect()
        harness.stop()


def test_liveness_detects_closed_socket_and_detached_session(
    mock_cdp_browser_ws: tuple[_MockCdpHarness, Path],
) -> None:
    harness, port_file = mock_cdp_browser_ws
    ws_url = discover_browser_ws_from_active_port(port_file)
    assert ws_url == f'ws://127.0.0.1:{harness.ws_port}/devtools/browser/test-uuid'

    client = CdpBrowserClient(
        cdp_http_url=f'http://127.0.0.1:{harness.http_port}',
        url_match='zzz.mihoyo.com/cloud',
        active_port_file=port_file,
    )
    try:
        assert client.connect() is True
        img = client.capture_screenshot_rgb()
        assert img is not None and img.shape == (720, 1280, 3)
        cap_cmds = [c for c in harness.recorded_commands if c['method'] == 'Page.captureScreenshot']
        assert cap_cmds and cap_cmds[-1]['sessionId'] == 'sess-tab-cloud-1'

        # Simulate browser detaching target session
        harness.push_event('Target.detachedFromTarget', {'sessionId': 'sess-tab-cloud-1'})
        time.sleep(0.05)
        assert client.check_alive() is False
        assert client.is_connected is False

        # Reconnect and simulate abrupt server socket close
        assert client.connect() is True
        harness.force_close_all_sockets()
        time.sleep(0.05)
        assert client.check_alive() is False
        assert client.is_connected is False

        # When no matching tab exists, open_url creates a target via browser WS and close_target removes it
        harness.targets.clear()
        assert client.open_url('https://zzz.mihoyo.com/cloud-feat/') is True
        create_cmds = [c for c in harness.recorded_commands if c['method'] == 'Target.createTarget']
        assert create_cmds and create_cmds[-1]['params']['url'] == 'https://zzz.mihoyo.com/cloud-feat/'
        assert client.close_target() is True
        assert len(harness.closed_targets) >= 1
    finally:
        client.disconnect()


def test_cdp_graceful_failure_when_chrome_unavailable(tmp_path: Path) -> None:
    missing_port_file = tmp_path / 'nonexistent_DevToolsActivePort'
    client = CdpBrowserClient(
        cdp_http_url='http://127.0.0.1:1',
        url_match='zzz.mihoyo.com/cloud',
        timeout=0.5,
        active_port_file=missing_port_file,
    )
    assert client.connect() is False
    assert client.is_connected is False
    assert client.list_page_targets() == []


def test_instance_switch_reconfigures_browser_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('OD_CDP_URL', raising=False)
    monkeypatch.delenv('OD_BROWSER_GAME_URL', raising=False)
    monkeypatch.delenv('OD_BROWSER_URL_MATCH', raising=False)
    monkeypatch.setenv('OD_CONTROLLER_MODE', 'browser_cdp')

    ctx = ZContext()
    ctx.init_controller()
    assert isinstance(ctx.controller, ZBrowserController)
    first_ctrl = ctx.controller
    assert first_ctrl.cdp_url == 'http://127.0.0.1:9222'

    # Simulate switching to another instance with a different CDP endpoint
    monkeypatch.setattr(type(ctx.game_account_config), 'cdp_url', property(lambda self: 'http://127.0.0.1:9333'))
    ctx.on_switch_instance()
    assert isinstance(ctx.controller, ZBrowserController)
    assert ctx.controller is not first_ctrl
    assert ctx.controller.cdp_url == 'http://127.0.0.1:9333'
    ctx.controller.cleanup_after_app_shutdown()


def test_headless_mcp_and_http_backend_end_to_end_on_linux(
    mock_cdp_http: _MockCdpHarness,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('OD_CONTROLLER_MODE', 'browser_cdp')
    monkeypatch.setenv('OD_CDP_URL', f'http://127.0.0.1:{mock_cdp_http.http_port}')
    monkeypatch.setenv('OD_BROWSER_URL_MATCH', 'zzz.mihoyo.com/cloud')
    monkeypatch.setenv('OD_DISABLE_TELEMETRY', '1')

    # Start with NO open tab to prove real RunSlot + OpenGame can open a missing tab!
    mock_cdp_http.targets.clear()

    ctx = ZContext()
    backend = ZzzBackendContext(ctx)
    asyncio.run(backend.start())
    try:
        assert isinstance(ctx.controller, ZBrowserController)
        assert ctx.telemetry.is_enabled() is False
        assert backend.check_window().is_win_valid is False

        # Run OpenGame through the real RunSlot (NOT calling op.open_game directly!)
        ok, fut = backend.start_run('mcp', lambda c: OpenGame(c))
        assert ok is True and fut is not None
        op_res = fut.result(timeout=15)
        assert op_res.success is True
        assert backend.check_window().is_win_valid is True

        # Verify MCP tool suite registers cleanly
        mcp = create_mcp_server(backend)
        tool_names = {t.name for t in mcp._tool_manager.list_tools()}
        for expected in (
            'check_game_window',
            'capture_game_screen',
            'analyze_screen',
            'click_game',
            'key_tap',
            'drag',
            'input_text',
            'open_game',
            'close_game',
            'list_applications',
            'run_standalone_app',
            'run_one_dragon',
        ):
            assert expected in tool_names

        # Exercise backend interaction methods directly (including press_time > 0 via btn_controller!)
        click_res = backend.click_game(960, 540, press_time=0.02, pc_alt=True)
        assert click_res['success'] is True and click_res['in_window'] is True

        tap_short = backend.key_tap('f', press_time=0.0)
        assert tap_short['success'] is True
        tap_long = backend.key_tap('w', press_time=0.03)
        assert tap_long['success'] is True

        drag_res = backend.drag(600, 540, 1200, 540, duration=0.05)
        assert drag_res['success'] is True

        text_res = backend.input_text('hello-cloud-zzz')
        assert text_res['success'] is True and text_res['method'] == 'cdp_insert_text'

        analyze_res = backend.analyze(screenshot=None, save_image=False)
        assert analyze_res.success is True

        # Exercise HTTP routes
        app = create_app(backend)
        with TestClient(app) as tc:
            health = tc.get('/health')
            assert health.status_code == 200

            win = tc.get('/game/window')
            assert win.status_code == 200
            win_json = win.json()
            assert win_json['is_win_valid'] is True
            assert win_json['width'] == 1280
            assert win_json['height'] == 720

            apps_resp = tc.get('/game/applications')
            assert apps_resp.status_code == 200
            app_ids = [a['app_id'] for a in apps_resp.json()['applications']]
            assert 'coffee' in app_ids
            assert 'charge_plan' in app_ids
            assert 'random_play' in app_ids

            ops_resp = tc.get('/game/operations')
            assert ops_resp.status_code == 200
            assert len(ops_resp.json()['operations']) > 0

            cap_resp = tc.get('/game/capture')
            assert cap_resp.status_code == 200
            assert cap_resp.headers['content-type'].startswith('image/png')

        # Close tab and verify window immediately becomes invalid
        close_msg = backend.close_game()
        assert '关闭' in close_msg
        assert backend.check_window().is_win_valid is False
    finally:
        if ctx.controller is not None:
            ctx.controller.cleanup_after_app_shutdown()
        backend.run_slot._executor.shutdown(wait=False)


def test_round2_regressions_port_isolation_input_state_modifiers_turns_and_clipped_stream(
    mock_cdp_http: _MockCdpHarness,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from zzz_od.config.game_config import GameConfig

    # 1. Custom CDP port 9333 must NOT fall back to a DevToolsActivePort on port 9222
    fake_port_file = tmp_path / 'DevToolsActivePort'
    fake_port_file.write_text('9222\n/devtools/browser/fake-uuid\n', encoding='utf-8')
    monkeypatch.setenv('OD_CDP_ACTIVE_PORT_FILE', str(fake_port_file))
    isolated = CdpBrowserClient(cdp_http_url='http://127.0.0.1:9333', timeout=0.5, browser_ws_timeout=0.5)
    assert isolated._resolve_browser_ws_url() is None
    matching = CdpBrowserClient(cdp_http_url='http://127.0.0.1:9222', timeout=0.5, browser_ws_timeout=0.5)
    assert matching._resolve_browser_ws_url() == 'ws://127.0.0.1:9222/devtools/browser/fake-uuid'
    monkeypatch.delenv('OD_CDP_ACTIVE_PORT_FILE', raising=False)

    # 2. Pressing a key while disconnected connects first and retains held-key tracking for reset
    fresh_client = CdpBrowserClient(
        cdp_http_url=f'http://127.0.0.1:{mock_cdp_http.http_port}',
        url_match='zzz.mihoyo.com/cloud',
    )
    try:
        fresh_client.key_down('ctrl')
        idx = len(mock_cdp_http.recorded_commands)
        fresh_client.release_all_inputs()
        ups = [
            c['params'] for c in mock_cdp_http.recorded_commands[idx:]
            if c['method'] == 'Input.dispatchKeyEvent' and c['params']['type'] == 'keyUp'
        ]
        assert any(u['key'] == 'Control' and u['code'] == 'ControlLeft' and u.get('location') == 1 for u in ups)

        # 3. Independent left/right modifiers: releasing ctrl_l while ctrl_r is held keeps modifiers=2
        fresh_client.key_down('ctrl_l')
        fresh_client.key_down('ctrl_r')
        fresh_client.key_up('ctrl_l')
        idx_a = len(mock_cdp_http.recorded_commands)
        fresh_client.key_down('a')
        a_evts = [c['params'] for c in mock_cdp_http.recorded_commands[idx_a:] if c['method'] == 'Input.dispatchKeyEvent']
        assert a_evts and a_evts[0]['modifiers'] == 2
        fresh_client.release_all_inputs()

        # 4. Numpad dispatch includes isKeypad=True and location=3 on both down and up
        idx_np = len(mock_cdp_http.recorded_commands)
        fresh_client.key_tap('numpad_1', press_time=0.01)
        np_evts = [c['params'] for c in mock_cdp_http.recorded_commands[idx_np:] if c['method'] == 'Input.dispatchKeyEvent']
        assert len(np_evts) == 2
        assert all(e.get('isKeypad') is True and e.get('location') == 3 and e['code'] == 'Numpad1' for e in np_evts)
    finally:
        fresh_client.disconnect()

    # 5. Repeated camera turns while normal_attack (mouse_left) is held accumulate smoothly without releasing left button
    ctrl = ZBrowserController(
        game_config=GameConfig(1),
        cdp_url=f'http://127.0.0.1:{mock_cdp_http.http_port}',
        url_match='zzz.mihoyo.com/cloud',
    )
    try:
        assert ctrl.init_game_win() is True
        ctrl.mouse_move(Point(960, 540))
        ctrl.normal_attack(press=True)
        assert 'left' in ctrl.cdp.pressed_mouse_buttons
        turn_idx = len(mock_cdp_http.recorded_commands)
        start_x = ctrl.cdp.last_mouse_pos[0]
        ctrl.turn_by_distance(60)
        mid_x = ctrl.cdp.last_mouse_pos[0]
        ctrl.turn_by_distance(60)
        end_x = ctrl.cdp.last_mouse_pos[0]
        turn_evts = [
            c['params'] for c in mock_cdp_http.recorded_commands[turn_idx:]
            if c['method'] == 'Input.dispatchMouseEvent'
        ]
        assert not any(e['type'] == 'mouseReleased' for e in turn_evts)
        assert mid_x > start_x and end_x > mid_x
        assert round(end_x - start_x, 1) == 80.0  # 120px in 1920w == 80px in 1280w viewport
        assert 'left' in ctrl.cdp.pressed_mouse_buttons
        ctrl.btn_controller.reset()
        assert 'left' not in ctrl.cdp.pressed_mouse_buttons

        # 6. Partially clipped 1600x900 stream at (0, 100) inside 1600x900 viewport preserves true origin (0, 100)
        mock_cdp_http.viewport = (1600, 900)
        mock_cdp_http.png_b64 = _make_rgb_png_b64(1600, 900, color=(10, 200, 30))
        mock_cdp_http.stream_rect_override = {'x': 0.0, 'y': 100.0, 'w': 1600.0, 'h': 900.0}
        ctrl.game_win.refresh_viewport()
        assert ctrl.game_win.is_stream_clipped is True
        origin = ctrl.game_win.get_scaled_game_pos(Point(0, 0))
        assert (origin.x, origin.y) == (0, 100)
        _ts, shot = ctrl.screenshot()
        assert shot is not None and shot.shape == (1080, 1920, 3)
        # Top visible row belongs to green stream; bottom clipped band is padded black (0, 0, 0)
        assert tuple(int(v) for v in shot[10, 960]) == (10, 200, 30)
        assert tuple(int(v) for v in shot[1070, 960]) == (0, 0, 0)
    finally:
        ctrl.cleanup_after_app_shutdown()
