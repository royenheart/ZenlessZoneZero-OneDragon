"""兼容 PcGameWindow 接口的浏览器标签页窗口代理。"""

from __future__ import annotations

import time

from one_dragon.base.controller.browser_cdp.cdp_client import (
    CdpBrowserClient,
    compute_aspect_fit_rect,
)
from one_dragon.base.geometry.point import Point
from one_dragon.base.geometry.rectangle import Rect


class BrowserGameWindow:
    """将浏览器 CDP 视口包装为 OneDragon 通用窗口契约（支持非 16:9 letterbox/pillarbox 裁剪与坐标映射）。"""

    def __init__(
        self,
        cdp: CdpBrowserClient,
        standard_width: int = 1920,
        standard_height: int = 1080,
        win_title: str = '云·绝区零',
        probe_cooldown_sec: float = 1.0,
        liveness_interval_sec: float = 0.5,
    ) -> None:
        self.cdp: CdpBrowserClient = cdp
        self.standard_width: int = standard_width
        self.standard_height: int = standard_height
        self.win_title: str = win_title
        self.probe_cooldown_sec: float = probe_cooldown_sec
        self.liveness_interval_sec: float = liveness_interval_sec
        self._viewport: tuple[int, int] = (standard_width, standard_height)
        self._content_rect_css: tuple[float, float, float, float] = (
            0.0,
            0.0,
            float(standard_width),
            float(standard_height),
        )
        self._is_stream_clipped: bool = False
        self._valid: bool = False
        self._last_failed_probe_at: float = 0.0
        self._last_verified_at: float = 0.0

    def update_win_title(self, new_title: str) -> None:
        self.win_title = new_title
        self.cdp.title_match = new_title

    def _update_content_rect(self, vp_w: int, vp_h: int) -> None:
        container = self.cdp.get_stream_container_rect_css()
        if container is not None:
            cx, cy, cw, ch = container
            # 先在未裁剪的真实流容器上计算 16:9 画面几何，避免部分滚出视口时坐标原点与缩放漂移
            fx, fy, fw, fh = compute_aspect_fit_rect(
                cx, cy, cw, ch, self.standard_width, self.standard_height
            )
            self._content_rect_css = (fx, fy, fw, fh)
            self._is_stream_clipped = (
                fx < -2.0 or fy < -2.0 or (fx + fw) > (vp_w + 2.0) or (fy + fh) > (vp_h + 2.0)
            )
            return
        self._content_rect_css = compute_aspect_fit_rect(
            0.0, 0.0, float(vp_w), float(vp_h), self.standard_width, self.standard_height
        )
        self._is_stream_clipped = False

    def init_win(self, *, force: bool = True) -> None:
        if not force and not self.cdp.check_alive():
            if (time.monotonic() - self._last_failed_probe_at) < self.probe_cooldown_sec:
                self._valid = False
                return
        if self.cdp.connect():
            vp = self.cdp.get_viewport_size()
            if vp is not None:
                self._viewport = vp
                self._update_content_rect(vp[0], vp[1])
                target = self.cdp.target
                if target is not None and target.title:
                    self.win_title = target.title
                self._valid = True
                self._last_failed_probe_at = 0.0
                self._last_verified_at = time.monotonic()
                return
            self.cdp.disconnect()
        self._valid = False
        self._last_failed_probe_at = time.monotonic()

    def refresh_viewport(self) -> tuple[int, int]:
        vp = self.cdp.get_viewport_size()
        if vp is not None:
            self._viewport = vp
            self._update_content_rect(vp[0], vp[1])
            self._last_verified_at = time.monotonic()
        else:
            self._valid = False
        return self._viewport

    @property
    def viewport_size(self) -> tuple[int, int]:
        return self._viewport

    @property
    def content_rect_css(self) -> tuple[float, float, float, float]:
        """当前游戏有效 16:9 画面在 CSS 视口中的真实矩形 (x, y, width, height)。"""
        return self._content_rect_css

    @property
    def is_stream_clipped(self) -> bool:
        """流画面是否部分超出浏览器可视视口边界。"""
        return self._is_stream_clipped

    @property
    def is_win_valid(self) -> bool:
        if not self.cdp.check_alive():
            self._valid = False
            self.init_win(force=False)
            return self._valid and self.cdp.is_connected
        now = time.monotonic()
        if (now - self._last_verified_at) >= self.liveness_interval_sec:
            vp = self.cdp.get_viewport_size()
            if vp is None:
                self._valid = False
                self._last_failed_probe_at = now
                return False
            self._viewport = vp
            self._update_content_rect(vp[0], vp[1])
            self._last_verified_at = now
        return self._valid and self.cdp.is_connected

    @property
    def is_win_active(self) -> bool:
        return self.is_win_valid

    @property
    def is_win_scale(self) -> bool:
        _, _, cw, ch = self._content_rect_css
        return int(round(cw)) != self.standard_width or int(round(ch)) != self.standard_height

    @property
    def win_rect(self) -> Rect | None:
        if not self.is_win_valid:
            return None
        cx, cy, cw, ch = self._content_rect_css
        x1 = int(round(cx))
        y1 = int(round(cy))
        return Rect(x1, y1, int(round(cx + cw)), int(round(cy + ch)))

    def active(self) -> bool:
        if not self.is_win_valid:
            return False
        return self.cdp.bring_to_front()

    def get_hwnd(self) -> int | None:
        """浏览器模式无 Win32 HWND，返回 None 让音频闪避等 Windows 专属模块安全跳过。"""
        return None

    def get_win(self) -> None:
        return None

    def get_scaled_game_pos(self, game_pos: Point) -> Point:
        """将 1920x1080 标准游戏坐标映射到当前有效 16:9 画面在 CSS 视口中的坐标。"""
        cx, cy, cw, ch = self._content_rect_css
        if cw <= 0 or ch <= 0:
            return game_pos
        sx = int(round(cx + game_pos.x * cw / self.standard_width))
        sy = int(round(cy + game_pos.y * ch / self.standard_height))
        return Point(sx, sy)

    def game2win_pos(self, game_pos: Point) -> Point:
        return self.get_scaled_game_pos(game_pos)
