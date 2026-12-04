"""基于原生 Linux X11 / XTest 的跨平台控制器基类（支持 Xvfb 无头运行 Wine/Proton《云·绝区零》）。"""

from __future__ import annotations

import os
import shlex
import subprocess
import time
from typing import TYPE_CHECKING

import cv2
from cv2.typing import MatLike

from one_dragon.base.controller.controller_base import ControllerBase
from one_dragon.base.controller.linux_x11.x11_client import X11WindowClient
from one_dragon.base.controller.linux_x11.x11_game_window import LinuxX11GameWindow
from one_dragon.base.geometry.point import Point
from one_dragon.utils.log_utils import log

if TYPE_CHECKING:
    from one_dragon.base.controller.drag_timing import DragTiming


class _X11KeyboardProxy:
    """兼容 ``controller.keyboard_controller.keyboard`` 的适配代理。"""

    def __init__(self, owner: LinuxX11ControllerBase) -> None:
        self._owner = owner

    def type(self, text: str) -> None:
        self._owner.input_str(text)

    def press(self, key: object) -> None:
        key_name = getattr(key, 'name', None) or getattr(key, 'char', None) or str(key)
        self._owner.btn_press(str(key_name))

    def release(self, key: object) -> None:
        key_name = getattr(key, 'name', None) or getattr(key, 'char', None) or str(key)
        self._owner.btn_release(str(key_name))


class _X11ButtonController:
    """兼容 ``PcButtonController`` / ``KeyboardMouseController`` 的 XTest 按键适配器。"""

    def __init__(self, owner: LinuxX11ControllerBase, key_press_time: float = 0.05) -> None:
        self._owner = owner
        self.key_press_time: float = key_press_time
        self.keyboard: _X11KeyboardProxy = _X11KeyboardProxy(owner)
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
        self._owner.x11.release_all_inputs()


class _X11ScreenshotController:
    """兼容 ``PcScreenshotController`` 最小接口的 X11 截图占位控制器。"""

    def __init__(self) -> None:
        self.active_strategy_name: str = 'x11'

    def init_screenshot(self, method: str) -> bool:
        _ = method
        return True

    def cleanup(self) -> None:
        return None


class LinuxX11ControllerBase(ControllerBase):
    """通过原生 libX11 + libXtst 操控 Linux X11 / Xvfb 游戏窗口的控制器。"""

    SLEEP_BEFORE_DRAG_END: float = 0.2
    DRAG_MIN_DURATION: float = 0.1

    def __init__(
        self,
        x11_display: str = ':99',
        title_match: str = '云·绝区零',
        launch_cmd: str = '',
        standard_width: int = 1920,
        standard_height: int = 1080,
    ) -> None:
        ControllerBase.__init__(self)
        self.standard_width: int = standard_width
        self.standard_height: int = standard_height
        self.x11_display: str = x11_display.strip() or ':99'
        self.launch_cmd: str = launch_cmd.strip()
        self.background_mode: bool = False
        self.screenshot_method: str = 'x11'
        self._managed_proc: subprocess.Popen | None = None

        self.x11: X11WindowClient = X11WindowClient(display=self.x11_display)
        self.game_win: LinuxX11GameWindow = LinuxX11GameWindow(
            x11=self.x11,
            standard_width=standard_width,
            standard_height=standard_height,
            win_title=title_match,
        )
        self.keyboard_controller: _X11ButtonController = _X11ButtonController(self)
        self.btn_controller: _X11ButtonController = self.keyboard_controller
        self.screenshot_controller: _X11ScreenshotController = _X11ScreenshotController()

    @property
    def center_point(self) -> Point:
        return Point(self.standard_width // 2, self.standard_height // 2)

    def init_game_win(self) -> bool:
        self.game_win.init_win(force=True)
        return self.is_game_window_ready

    def init_before_context_run(self) -> bool:
        # 对齐 PcControllerBase：窗口尚未打开时也返回 True，允许 OpenGame 启动游戏
        self.init_game_win()
        if self.is_game_window_ready:
            self.game_win.active()
        return True

    def cleanup_after_app_shutdown(self) -> None:
        self.btn_controller.reset()
        self.x11.disconnect()

    def active_window(self) -> None:
        self.game_win.active()

    def set_window_title(self, new_title: str) -> None:
        self.game_win.update_win_title(new_title)

    @property
    def is_game_window_ready(self) -> bool:
        return self.game_win.is_win_valid

    def open_linux_game(self, cmd: str | None = None) -> bool:
        """若目标窗口已存在则直接激活；否则通过配置的启动命令在目标 Display 启动游戏。"""
        if self.init_game_win():
            self.active_window()
            return True
        command = (cmd or self.launch_cmd).strip()
        if not command:
            return False
        env = os.environ.copy()
        env['DISPLAY'] = self.x11_display
        try:
            argv = shlex.split(command)
            self._managed_proc = subprocess.Popen(
                argv,
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            return True
        except Exception as exc:
            log.error(f'启动 Linux 游戏命令失败 ({command}): {exc}')
            return False

    def enable_keyboard(self) -> None:
        self.btn_controller = self.keyboard_controller

    def enable_foreground_mode(self) -> None:
        self.background_mode = False
        self.enable_keyboard()

    def enable_background_mode(self, gamepad_type: str = 'xbox') -> None:
        _ = gamepad_type
        self.background_mode = False
        self.enable_keyboard()

    def mouse_move(self, pos: Point) -> bool:
        if not self.is_game_window_ready:
            return False
        if self.game_win.refresh_geometry() is None:
            return False
        if not (0 <= pos.x <= self.standard_width and 0 <= pos.y <= self.standard_height):
            return False
        scr_pos = self.game_win.get_scaled_game_pos(pos)
        try:
            self.x11.mouse_move(scr_pos.x, scr_pos.y)
            return True
        except Exception as exc:
            log.error(f'X11 鼠标移动失败: {exc}')
            return False

    def get_screenshot(self, independent: bool = False) -> MatLike | None:
        _ = independent
        if not self.is_game_window_ready:
            return None
        if self.game_win.refresh_geometry() is None:
            return None
        cx, cy, cw, ch = self.game_win.content_rect_screen
        img = self.x11.capture_rect_rgb(int(round(cx)), int(round(cy)), int(round(cw)), int(round(ch)))
        if img is None:
            return None
        h, w = img.shape[:2]
        if w != self.standard_width or h != self.standard_height:
            img = cv2.resize(img, (self.standard_width, self.standard_height))
        return img

    def click(
        self,
        pos: Point | None = None,
        press_time: float = 0.05,
        pc_alt: bool = False,
        gamepad_key: str | None = None,
    ) -> bool:
        _ = gamepad_key
        if not self.is_game_window_ready:
            return False
        if self.game_win.refresh_geometry() is None:
            return False
        target = pos if pos is not None else Point(self.standard_width // 2, self.standard_height // 2)
        if not (0 <= target.x <= self.standard_width and 0 <= target.y <= self.standard_height):
            return False
        scr_pos = self.game_win.get_scaled_game_pos(target)
        try:
            alt_held = False
            try:
                if pc_alt:
                    self.game_win.active()
                    self.x11.key_down('alt')
                    alt_held = True
                    time.sleep(0.25)
                    self.x11.mouse_move(scr_pos.x, scr_pos.y)
                    time.sleep(0.05)
                self.x11.mouse_click(scr_pos.x, scr_pos.y, button='left', press_time=max(0.05, float(press_time)))
            finally:
                if alt_held:
                    time.sleep(0.08)
                    self.x11.key_up('alt')
                    time.sleep(0.05)
                    self.game_win.active()
            return True
        except Exception as exc:
            log.error(f'X11 点击失败: {exc}')
            return False

    def scroll(self, down: int, pos: Point | None = None) -> None:
        if not self.is_game_window_ready:
            return
        if self.game_win.refresh_geometry() is None:
            return
        target = pos if pos is not None else Point(self.standard_width // 2, self.standard_height // 2)
        if not (0 <= target.x <= self.standard_width and 0 <= target.y <= self.standard_height):
            return
        scr_pos = self.game_win.get_scaled_game_pos(target)
        self.x11.mouse_scroll(scr_pos.x, scr_pos.y, down=int(down))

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
        if self.game_win.refresh_geometry() is None:
            return
        start_pt = start if start is not None else Point(self.standard_width // 2, self.standard_height // 2)
        s_pos = self.game_win.get_scaled_game_pos(start_pt)
        e_pos = self.game_win.get_scaled_game_pos(end)
        if timing is not None:
            press_wait = float(timing.press_wait)
            release_wait = float(timing.release_wait)
            move_dur = max(float(timing.move_duration), self.DRAG_MIN_DURATION)
        else:
            press_wait = 0.08
            release_wait = self.SLEEP_BEFORE_DRAG_END
            move_dur = max(float(duration) - release_wait, self.DRAG_MIN_DURATION)
        steps = max(int(move_dur / 0.02), 5)
        self.x11.mouse_drag(
            s_pos.x,
            s_pos.y,
            e_pos.x,
            e_pos.y,
            duration=move_dur,
            steps=steps,
            press_wait=press_wait,
            release_wait=release_wait,
        )

    def btn_tap(self, key: str, press_time: float | None = None) -> None:
        if not self.is_game_window_ready:
            return
        hold = 0.05 if press_time is None else max(0.0, float(press_time))
        self.x11.key_tap(key, press_time=hold)

    def btn_press(self, key: str, press_time: float | None = None) -> None:
        if not self.is_game_window_ready:
            return
        if press_time is not None and press_time > 0:
            self.x11.key_tap(key, press_time=float(press_time))
        else:
            self.x11.key_down(key)

    def btn_release(self, key: str) -> None:
        # 释放按键不受窗口存活状态阻断，避免窗口关闭或失焦后 XTest 按键卡死
        if not self.x11.is_connected:
            return
        self.x11.key_up(key)

    def key_press(self, key: str, press_time: float | None = None) -> None:
        self.btn_tap(key, press_time=press_time)

    def key_down(self, key: str) -> None:
        self.btn_press(key)

    def key_up(self, key: str) -> None:
        self.btn_release(key)

    def input_str(self, to_input: str, interval: float = 0.02) -> None:
        if not self.is_game_window_ready:
            return
        self.x11.type_text(to_input, interval=interval)

    def delete_all_input(self) -> None:
        if not self.is_game_window_ready:
            return
        self.x11.key_down('ctrl')
        try:
            self.x11.key_tap('a', press_time=0.03)
        finally:
            self.x11.key_up('ctrl')
        self.x11.key_tap('backspace', press_time=0.03)

    def close_game(self) -> None:
        wid = self.game_win.window_id
        if wid is not None:
            self.x11.close_window(wid)
        self.game_win.invalidate()
        if self._managed_proc is not None and self._managed_proc.poll() is None:
            try:
                self._managed_proc.terminate()
            except Exception:
                pass
        self._managed_proc = None

    def move_mouse_relative(self, dx: float, dy: float) -> None:
        """原生 XTest 相对鼠标移动：支持 3D 视角转向且不干扰已按住的蓄力普攻左键。"""
        if dx == 0 and dy == 0 or not self.is_game_window_ready:
            return
        self.x11.mouse_move_relative(int(round(dx)), int(round(dy)))
