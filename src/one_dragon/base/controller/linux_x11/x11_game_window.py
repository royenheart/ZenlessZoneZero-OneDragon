"""兼容 PcGameWindow 接口的 Linux X11 / Xvfb 窗口代理。"""

from __future__ import annotations

import time

from one_dragon.base.controller.browser_cdp.cdp_client import compute_aspect_fit_rect
from one_dragon.base.controller.linux_x11.x11_client import X11WindowClient, X11WindowInfo
from one_dragon.base.geometry.point import Point
from one_dragon.base.geometry.rectangle import Rect


class LinuxX11GameWindow:
    """将 X11 / Xvfb 中的游戏窗口（如 Wine/Proton《云·绝区零》）包装为 OneDragon 窗口契约。"""

    def __init__(
        self,
        x11: X11WindowClient,
        standard_width: int = 1920,
        standard_height: int = 1080,
        win_title: str = '云·绝区零',
        probe_cooldown_sec: float = 0.5,
        liveness_interval_sec: float = 0.5,
    ) -> None:
        self.x11: X11WindowClient = x11
        self.standard_width: int = standard_width
        self.standard_height: int = standard_height
        self.win_title: str = win_title
        self._title_match: str = win_title
        self.probe_cooldown_sec: float = probe_cooldown_sec
        self.liveness_interval_sec: float = liveness_interval_sec

        self._window: X11WindowInfo | None = None
        self._content_rect: tuple[float, float, float, float] = (
            0.0,
            0.0,
            float(standard_width),
            float(standard_height),
        )
        self._last_failed_probe_at: float = 0.0
        self._last_verified_at: float = 0.0

    def update_win_title(self, new_title: str) -> None:
        if new_title != self._title_match:
            self.invalidate()
        self.win_title = new_title
        self._title_match = new_title

    def _apply_window(self, info: X11WindowInfo) -> None:
        self._window = info
        if info.title:
            self.win_title = info.title
        self._content_rect = compute_aspect_fit_rect(
            float(info.x),
            float(info.y),
            float(info.width),
            float(info.height),
            self.standard_width,
            self.standard_height,
        )
        self._last_failed_probe_at = 0.0
        self._last_verified_at = time.monotonic()

    def invalidate(self) -> None:
        self._window = None
        self._last_verified_at = 0.0
        self._last_failed_probe_at = 0.0

    def init_win(self, *, force: bool = True) -> None:
        if not force and self._window is None:
            if (time.monotonic() - self._last_failed_probe_at) < self.probe_cooldown_sec:
                return
        found = self.x11.find_window(self._title_match)
        if found is not None:
            self._apply_window(found)
        else:
            self._window = None
            self._last_failed_probe_at = time.monotonic()

    def refresh_geometry(self) -> X11WindowInfo | None:
        if self._window is not None:
            fresh = self.x11.get_window_info(self._window.window_id)
            if fresh is not None:
                self._apply_window(fresh)
                return fresh
        self.init_win(force=True)
        return self._window

    @property
    def window_id(self) -> int | None:
        return self._window.window_id if self._window is not None else None

    @property
    def content_rect_screen(self) -> tuple[float, float, float, float]:
        """当前游戏有效 16:9 画面在 X11 Root 屏幕坐标中的矩形 (x, y, width, height)。"""
        return self._content_rect

    @property
    def is_win_valid(self) -> bool:
        now = time.monotonic()
        if self._window is None:
            self.init_win(force=False)
            return self._window is not None
        if (now - self._last_verified_at) >= self.liveness_interval_sec:
            fresh = self.x11.get_window_info(self._window.window_id)
            if fresh is not None:
                self._apply_window(fresh)
            else:
                self._window = None
                self.init_win(force=False)
        return self._window is not None

    @property
    def is_win_active(self) -> bool:
        return self.is_win_valid

    @property
    def is_win_scale(self) -> bool:
        _, _, cw, ch = self._content_rect
        return int(round(cw)) != self.standard_width or int(round(ch)) != self.standard_height

    @property
    def win_rect(self) -> Rect | None:
        if not self.is_win_valid:
            return None
        cx, cy, cw, ch = self._content_rect
        return Rect(int(round(cx)), int(round(cy)), int(round(cx + cw)), int(round(cy + ch)))

    def active(self) -> bool:
        if not self.is_win_valid or self._window is None:
            return False
        return self.x11.focus_window(self._window.window_id)

    def get_hwnd(self) -> int | None:
        """Linux X11 无 Win32 HWND，返回 None 让 Windows 专属音频闪避安全跳过。"""
        return None

    def get_win(self) -> int | None:
        return self.window_id

    def get_scaled_game_pos(self, game_pos: Point) -> Point:
        """将 1920x1080 标准游戏坐标映射到 X11 屏幕坐标。"""
        cx, cy, cw, ch = self._content_rect
        if cw <= 0 or ch <= 0:
            return game_pos
        sx = int(round(cx + game_pos.x * cw / self.standard_width))
        sy = int(round(cy + game_pos.y * ch / self.standard_height))
        return Point(sx, sy)

    def game2win_pos(self, game_pos: Point) -> Point:
        return self.get_scaled_game_pos(game_pos)
