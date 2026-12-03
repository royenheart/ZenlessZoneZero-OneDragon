"""基于 CDP 的跨平台浏览器控制器基类（无需 Win32 / PySide6 / 剪贴板）。"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import cv2
import numpy as np
from cv2.typing import MatLike

from one_dragon.base.controller.browser_cdp.browser_game_window import BrowserGameWindow
from one_dragon.base.controller.browser_cdp.cdp_client import CdpBrowserClient
from one_dragon.base.controller.controller_base import ControllerBase
from one_dragon.base.geometry.point import Point
from one_dragon.utils.log_utils import log

if TYPE_CHECKING:
    from one_dragon.base.controller.drag_timing import DragTiming


class _BrowserKeyboardProxy:
    """兼容 ``controller.keyboard_controller.keyboard`` 的最小适配代理。"""

    def __init__(self, owner: BrowserControllerBase) -> None:
        self._owner = owner

    def type(self, text: str) -> None:
        self._owner.input_str(text)

    def press(self, key: object) -> None:
        key_name = getattr(key, 'name', None) or getattr(key, 'char', None) or str(key)
        self._owner.btn_press(str(key_name))

    def release(self, key: object) -> None:
        key_name = getattr(key, 'name', None) or getattr(key, 'char', None) or str(key)
        self._owner.btn_release(str(key_name))


class _BrowserButtonController:
    """兼容 ``PcButtonController`` / ``KeyboardMouseController`` 接口的 CDP 按键适配器。"""

    def __init__(self, owner: BrowserControllerBase, key_press_time: float = 0.05) -> None:
        self._owner = owner
        self.key_press_time: float = key_press_time
        self.keyboard: _BrowserKeyboardProxy = _BrowserKeyboardProxy(owner)
        self.pad = None

    def set_key_press_time(self, key_press_time: float) -> None:
        self.key_press_time = max(0.0, float(key_press_time))

    def tap(self, key: str) -> None:
        self._owner.btn_tap(key, press_time=self.key_press_time)

    def press(self, key: str, press_time: float | None = None) -> None:
        self._owner.btn_press(key, press_time=press_time)

    def release(self, key: str) -> None:
        self._owner.btn_release(key)

    def reset(self) -> None:
        self._owner.cdp.release_all_inputs()


class _BrowserScreenshotController:
    """兼容 ``PcScreenshotController`` 最小接口的浏览器截图占位控制器。"""

    def __init__(self) -> None:
        self.active_strategy_name: str = 'cdp'

    def init_screenshot(self, method: str) -> bool:
        _ = method
        return True

    def cleanup(self) -> None:
        return None


class BrowserControllerBase(ControllerBase):
    """通过 Chrome DevTools Protocol 操控网页版云游戏的通用控制器。"""

    SLEEP_BEFORE_DRAG_END: float = 0.2
    DRAG_MIN_DURATION: float = 0.1

    def __init__(
        self,
        cdp_url: str = 'http://127.0.0.1:9222',
        game_url: str = 'https://zzz.mihoyo.com/cloud-feat/',
        url_match: str = 'zzz.mihoyo.com/cloud',
        title_match: str = '绝区零',
        standard_width: int = 1920,
        standard_height: int = 1080,
    ) -> None:
        ControllerBase.__init__(self)
        self.standard_width: int = standard_width
        self.standard_height: int = standard_height
        self.cdp_url: str = cdp_url.rstrip('/')
        self.game_url: str = game_url
        self.url_match: str = url_match
        self.background_mode: bool = False
        self.screenshot_method: str = 'cdp'
        self.cdp: CdpBrowserClient = CdpBrowserClient(
            cdp_http_url=self.cdp_url,
            url_match=url_match,
            title_match=title_match,
        )
        self.game_win: BrowserGameWindow = BrowserGameWindow(
            cdp=self.cdp,
            standard_width=standard_width,
            standard_height=standard_height,
            win_title=title_match,
        )
        self.keyboard_controller: _BrowserButtonController = _BrowserButtonController(self)
        self.btn_controller: _BrowserButtonController = self.keyboard_controller
        self.screenshot_controller: _BrowserScreenshotController = _BrowserScreenshotController()

    @property
    def center_point(self) -> Point:
        return Point(self.standard_width // 2, self.standard_height // 2)

    def init_game_win(self) -> bool:
        self.game_win.init_win()
        return self.is_game_window_ready

    def init_before_context_run(self) -> bool:
        # 对齐 PcControllerBase：即使目标标签页尚未打开也返回 True，
        # 允许 OpenGame 等操作在 RunSlot 启动后创建标签页。
        self.init_game_win()
        if self.is_game_window_ready:
            self.game_win.active()
        return True

    def cleanup_after_app_shutdown(self) -> None:
        self.btn_controller.reset()
        self.cdp.disconnect()

    def active_window(self) -> None:
        self.game_win.active()

    def set_window_title(self, new_title: str) -> None:
        self.game_win.update_win_title(new_title)

    @property
    def is_game_window_ready(self) -> bool:
        return self.game_win.is_win_valid

    def open_browser_game(self, url: str | None = None) -> bool:
        """通过 CDP 在浏览器打开或复用云游戏标签页。"""
        target_url = url or self.game_url
        ok = self.cdp.open_url(target_url)
        if ok:
            self.game_win.init_win()
        return ok

    def enable_keyboard(self) -> None:
        self.btn_controller = self.keyboard_controller

    def enable_foreground_mode(self) -> None:
        self.background_mode = False
        self.enable_keyboard()

    def enable_background_mode(self, gamepad_type: str = 'xbox') -> None:
        _ = gamepad_type
        # CDP 浏览器输入天然隔离于 OS 物理键鼠焦点，无需 Win32 后台模式或虚拟手柄
        self.background_mode = False
        self.enable_keyboard()

    def mouse_move(self, pos: Point) -> bool:
        """将浏览器内虚拟鼠标移动到指定 1080p 游戏坐标。"""
        if not self.is_game_window_ready:
            return False
        self.game_win.refresh_viewport()
        if not (0 <= pos.x <= self.standard_width and 0 <= pos.y <= self.standard_height):
            return False
        css_pos = self.game_win.get_scaled_game_pos(pos)
        try:
            self.cdp.mouse_move(css_pos.x, css_pos.y)
            return True
        except Exception as exc:
            log.error(f'CDP 鼠标移动失败: {exc}')
            return False

    def get_screenshot(self, independent: bool = False) -> MatLike | None:
        _ = independent
        if not self.is_game_window_ready:
            return None
        self.game_win.refresh_viewport()
        img = self.cdp.capture_screenshot_rgb()
        if img is None:
            return None
        img_h, img_w = img.shape[:2]
        vp_w, vp_h = self.game_win.viewport_size
        cx, cy, cw, ch = self.game_win.content_rect_css
        # 按实际截图像素与 CSS 视口比例（兼容 HiDPI / DPR）提取完整 16:9 游戏区域；
        # 若流容器部分滚出视口，则按未裁剪流几何构建等比画布并贴入可见区域，防止坐标与图像错位。
        if vp_w > 0 and vp_h > 0 and cw > 0 and ch > 0:
            scale_x = img_w / vp_w
            scale_y = img_h / vp_h
            raw_x1 = int(round(cx * scale_x))
            raw_y1 = int(round(cy * scale_y))
            raw_x2 = int(round((cx + cw) * scale_x))
            raw_y2 = int(round((cy + ch) * scale_y))
            target_w = max(1, raw_x2 - raw_x1)
            target_h = max(1, raw_y2 - raw_y1)
            if raw_x1 < 0 or raw_y1 < 0 or raw_x2 > img_w or raw_y2 > img_h:
                log.warning('浏览器游戏画面部分超出可视视口，已按未裁剪几何填充边缘以保持坐标一致')
                canvas = np.zeros((target_h, target_w, 3), dtype=img.dtype)
                src_x1 = max(0, raw_x1)
                src_y1 = max(0, raw_y1)
                src_x2 = min(img_w, raw_x2)
                src_y2 = min(img_h, raw_y2)
                if src_x2 > src_x1 and src_y2 > src_y1:
                    dst_x1 = src_x1 - raw_x1
                    dst_y1 = src_y1 - raw_y1
                    canvas[dst_y1 : dst_y1 + (src_y2 - src_y1), dst_x1 : dst_x1 + (src_x2 - src_x1)] = img[
                        src_y1:src_y2, src_x1:src_x2
                    ]
                img = canvas
            elif raw_x1 > 0 or raw_y1 > 0 or raw_x2 < img_w or raw_y2 < img_h:
                img = img[raw_y1:raw_y2, raw_x1:raw_x2]
        h, w = img.shape[:2]
        if w != self.standard_width or h != self.standard_height:
            img = cv2.resize(img, (self.standard_width, self.standard_height))
        return img

    def click(
        self,
        pos: Point | None = None,
        press_time: float = 0,
        pc_alt: bool = False,
        gamepad_key: str | None = None,
    ) -> bool:
        _ = gamepad_key
        if not self.is_game_window_ready:
            return False
        self.game_win.refresh_viewport()
        if pos is None:
            target = Point(self.standard_width // 2, self.standard_height // 2)
        else:
            target = pos
        if not (0 <= target.x <= self.standard_width and 0 <= target.y <= self.standard_height):
            return False
        css_pos = self.game_win.get_scaled_game_pos(target)
        try:
            if pc_alt:
                self.cdp.key_down('alt')
                time.sleep(0.05)
            try:
                self.cdp.mouse_click(css_pos.x, css_pos.y, button='left', press_time=max(0.0, float(press_time)))
            finally:
                if pc_alt:
                    time.sleep(0.05)
                    self.cdp.key_up('alt')
            return True
        except Exception as exc:
            log.error(f'CDP 点击失败: {exc}')
            return False

    def scroll(self, down: int, pos: Point | None = None) -> None:
        if not self.is_game_window_ready:
            return
        self.game_win.refresh_viewport()
        target = pos if pos is not None else Point(self.standard_width // 2, self.standard_height // 2)
        if not (0 <= target.x <= self.standard_width and 0 <= target.y <= self.standard_height):
            return
        css_pos = self.game_win.get_scaled_game_pos(target)
        # 对齐 PcControllerBase.scroll：down > 0 向下滚动，down < 0 向上滚动；CDP deltaY > 0 为向下滚动
        delta_y = float(down) * 120.0
        self.cdp.mouse_scroll(css_pos.x, css_pos.y, delta_y=delta_y)

    def drag_to(
        self,
        end: Point,
        start: Point | None = None,
        duration: float = 0.5,
        *,
        timing: DragTiming | None = None,
    ) -> None:
        if not self.is_game_window_ready:
            return
        self.game_win.refresh_viewport()
        start_pt = start if start is not None else Point(self.standard_width // 2, self.standard_height // 2)
        s_css = self.game_win.get_scaled_game_pos(start_pt)
        e_css = self.game_win.get_scaled_game_pos(end)
        if timing is not None:
            press_wait = float(timing.press_wait)
            release_wait = float(timing.release_wait)
            move_dur = max(float(timing.move_duration), self.DRAG_MIN_DURATION)
        else:
            press_wait = 0.0
            release_wait = self.SLEEP_BEFORE_DRAG_END
            move_dur = max(float(duration) - release_wait, self.DRAG_MIN_DURATION)
        steps = max(int(move_dur / 0.02), 5)
        self.cdp.mouse_drag(
            s_css.x,
            s_css.y,
            e_css.x,
            e_css.y,
            duration=move_dur,
            steps=steps,
            press_wait=press_wait,
            release_wait=release_wait,
        )

    def btn_tap(self, key: str, press_time: float | None = None) -> None:
        if not self.is_game_window_ready:
            return
        hold = 0.05 if press_time is None else max(0.0, float(press_time))
        self.cdp.key_tap(key, press_time=hold)

    def btn_press(self, key: str, press_time: float | None = None) -> None:
        if not self.is_game_window_ready:
            return
        if press_time is not None and press_time > 0:
            self.cdp.key_tap(key, press_time=float(press_time))
        else:
            self.cdp.key_down(key)

    def btn_release(self, key: str) -> None:
        if not self.is_game_window_ready:
            return
        self.cdp.key_up(key)

    def key_press(self, key: str, press_time: float | None = None) -> None:
        self.btn_tap(key, press_time=press_time)

    def key_down(self, key: str) -> None:
        self.btn_press(key)

    def key_up(self, key: str) -> None:
        self.btn_release(key)

    def input_str(self, to_input: str, interval: float = 0.1) -> None:
        _ = interval
        if not self.is_game_window_ready:
            return
        self.cdp.insert_text(to_input)

    def delete_all_input(self) -> None:
        if not self.is_game_window_ready:
            return
        self.cdp.key_down('ctrl')
        try:
            self.cdp.key_tap('a', press_time=0.03)
        finally:
            self.cdp.key_up('ctrl')
        self.cdp.key_tap('backspace', press_time=0.03)

    def close_game(self) -> None:
        self.cdp.close_target()

    def move_mouse_relative(self, dx: float, dy: float) -> None:
        """云游戏网页视口视角转向：若左键已按住（如蓄力普攻）则保持按键态平移，否则以视口中心执行短拖拽。"""
        if dx == 0 and dy == 0 or not self.is_game_window_ready:
            return
        cx = self.standard_width // 2
        cy = self.standard_height // 2
        start = Point(cx, cy)
        end = Point(
            max(10, min(self.standard_width - 10, int(cx + dx))),
            max(10, min(self.standard_height - 10, int(cy + dy))),
        )
        if 'left' in self.cdp.pressed_mouse_buttons:
            self.game_win.refresh_viewport()
            rx, ry, rw, rh = self.game_win.content_rect_css
            if rw <= 0 or rh <= 0:
                return
            cur_x, cur_y = self.cdp.last_mouse_pos
            if not (rx <= cur_x <= rx + rw and ry <= cur_y <= ry + rh):
                cur_x = rx + rw / 2.0
                cur_y = ry + rh / 2.0
            dx_css = float(dx) * rw / self.standard_width
            dy_css = float(dy) * rh / self.standard_height
            end_x = max(rx + 4.0, min(rx + rw - 4.0, cur_x + dx_css))
            end_y = max(ry + 4.0, min(ry + rh - 4.0, cur_y + dy_css))
            steps = 5
            for i in range(1, steps + 1):
                t = i / steps
                mx = cur_x + (end_x - cur_x) * t
                my = cur_y + (end_y - cur_y) * t
                self.cdp.mouse_move(mx, my)
                time.sleep(0.02)
            return
        self.drag_to(end=end, start=start, duration=0.15)
