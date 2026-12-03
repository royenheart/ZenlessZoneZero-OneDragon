"""绝区零专用浏览器 CDP 控制器（复用 ZPcController 同构动作接口，支持 Linux 无 GUI 运行）。"""

from __future__ import annotations

from cv2.typing import MatLike

from one_dragon.base.controller.browser_cdp.browser_controller_base import (
    BrowserControllerBase,
)
from one_dragon.utils import cv2_utils
from zzz_od.config.game_config import GameConfig
from zzz_od.const import game_const
from zzz_od.screen_area.screen_normal_world import ScreenNormalWorldEnum


class ZBrowserController(BrowserControllerBase):
    """通过 Chrome CDP 操控《云·绝区零》网页版的绝区零控制器。"""

    def __init__(
        self,
        game_config: GameConfig,
        cdp_url: str = 'http://127.0.0.1:9222',
        game_url: str = 'https://zzz.mihoyo.com/cloud-feat/',
        url_match: str = 'zzz.mihoyo.com/cloud',
        title_match: str = '绝区零',
        standard_width: int = 1920,
        standard_height: int = 1080,
    ) -> None:
        BrowserControllerBase.__init__(
            self,
            cdp_url=cdp_url,
            game_url=game_url,
            url_match=url_match,
            title_match=title_match,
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
