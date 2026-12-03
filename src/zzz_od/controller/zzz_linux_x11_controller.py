"""绝区零专用 Linux X11 / Xvfb 控制器（面向 Wine/Proton《云·绝区零》客户端，支持无 GUI MCP 运行）。"""

from __future__ import annotations

from cv2.typing import MatLike

from one_dragon.base.controller.linux_x11.x11_controller_base import (
    LinuxX11ControllerBase,
)
from one_dragon.utils import cv2_utils
from zzz_od.config.game_config import GameConfig
from zzz_od.const import game_const
from zzz_od.screen_area.screen_normal_world import ScreenNormalWorldEnum


class ZLinuxX11Controller(LinuxX11ControllerBase):
    """通过原生 libX11 + libXtst 操控 Linux X11 / Xvfb 中《云·绝区零》窗口的绝区零控制器。"""

    def __init__(
        self,
        game_config: GameConfig,
        x11_display: str = ':99',
        title_match: str = '云·绝区零',
        launch_cmd: str = '',
        standard_width: int = 1920,
        standard_height: int = 1080,
    ) -> None:
        LinuxX11ControllerBase.__init__(
            self,
            x11_display=x11_display,
            title_match=title_match,
            launch_cmd=launch_cmd,
            standard_width=standard_width,
            standard_height=standard_height,
        )
        self.game_config: GameConfig = game_config
        self.action_keys: dict[str, str] = self.game_config.get_action_keys('keyboard')
        self.is_moving: bool = False

    def sync_game_config(self, game_config: GameConfig) -> None:
        self.game_config = game_config
        self.action_keys = self.game_config.get_action_keys('keyboard')

    def fill_uid_black(self, screen: MatLike) -> MatLike:
        rect = ScreenNormalWorldEnum.UID.value.rect
        return cv2_utils.mark_area_as_color(
            screen,
            pos=[rect.x1, rect.y1, rect.width, rect.height],
            color=game_const.YOLO_DEFAULT_COLOR,
            new_image=True,
        )

    def _action_btn(
        self,
        key: str,
        press: bool = False,
        press_time: float | None = None,
        release: bool = False,
    ) -> None:
        if press:
            self.btn_press(key, press_time)
        elif release:
            self.btn_release(key)
        else:
            self.btn_tap(key)

    def dodge(self, press: bool = False, press_time: float | None = None, release: bool = False) -> None:
        self._action_btn(self.action_keys['dodge'], press, press_time, release)

    def switch_next(self, press: bool = False, press_time: float | None = None, release: bool = False) -> None:
        self._action_btn(self.action_keys['switch_next'], press, press_time, release)

    def switch_prev(self, press: bool = False, press_time: float | None = None, release: bool = False) -> None:
        self._action_btn(self.action_keys['switch_prev'], press, press_time, release)

    def switch_backup(self, press: bool = False, press_time: float | None = None, release: bool = False) -> None:
        self._action_btn(self.action_keys['switch_backup'], press, press_time, release)

    def normal_attack(self, press: bool = False, press_time: float | None = None, release: bool = False) -> None:
        self._action_btn(self.action_keys['normal_attack'], press, press_time, release)

    def special_attack(self, press: bool = False, press_time: float | None = None, release: bool = False) -> None:
        self._action_btn(self.action_keys['special_attack'], press, press_time, release)

    def ultimate(self, press: bool = False, press_time: float | None = None, release: bool = False) -> None:
        self._action_btn(self.action_keys['ultimate'], press, press_time, release)

    def chain_left(self, press: bool = False, press_time: float | None = None, release: bool = False) -> None:
        self._action_btn(self.action_keys['chain_left'], press, press_time, release)

    def chain_right(self, press: bool = False, press_time: float | None = None, release: bool = False) -> None:
        self._action_btn(self.action_keys['chain_right'], press, press_time, release)

    def move_w(self, press: bool = False, press_time: float | None = None, release: bool = False) -> None:
        self._action_btn(self.action_keys['move_w'], press, press_time, release)

    def move_s(self, press: bool = False, press_time: float | None = None, release: bool = False) -> None:
        self._action_btn(self.action_keys['move_s'], press, press_time, release)

    def move_a(self, press: bool = False, press_time: float | None = None, release: bool = False) -> None:
        self._action_btn(self.action_keys['move_a'], press, press_time, release)

    def move_d(self, press: bool = False, press_time: float | None = None, release: bool = False) -> None:
        self._action_btn(self.action_keys['move_d'], press, press_time, release)

    def interact(self, press: bool = False, press_time: float | None = None, release: bool = False) -> None:
        self._action_btn(self.action_keys['interact'], press, press_time, release)

    def lock(self, press: bool = False, press_time: float | None = None, release: bool = False) -> None:
        self._action_btn(self.action_keys['lock'], press, press_time, release)

    def chain_cancel(self, press: bool = False, press_time: float | None = None, release: bool = False) -> None:
        self._action_btn(self.action_keys['chain_cancel'], press, press_time, release)

    def start_moving_forward(self) -> None:
        if self.is_moving:
            return
        self.is_moving = True
        self.move_w(press=True)

    def stop_moving_forward(self) -> None:
        self.is_moving = False
        self.move_w(release=True)

    def turn_by_distance(self, d: float) -> None:
        self.move_mouse_relative(d, 0)

    def turn_by_angle_diff(self, angle_diff: float) -> None:
        self.turn_by_distance(self.game_config.turn_dx * angle_diff)

    def turn_vertical_by_distance(self, d: float) -> None:
        self.move_mouse_relative(0, d)
