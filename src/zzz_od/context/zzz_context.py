from __future__ import annotations

import os
import sys
from functools import cached_property

from one_dragon.base.operation.one_dragon_context import OneDragonContext


class ZContext(OneDragonContext):

    def __init__(self,):

        OneDragonContext.__init__(self)

        # 后续所有用到自动战斗的 都统一设置到这个里面
        from zzz_od.auto_battle.auto_battle_context import AutoBattleContext
        self.auto_battle_context: AutoBattleContext = AutoBattleContext(self)

    #------------------- 需要懒加载的都使用 @cached_property -------------------#

    #------------------- 以下是 游戏/脚本级别的 -------------------#

    @cached_property
    def model_config(self):
        from zzz_od.config.model_config import ModelConfig
        return ModelConfig(self.repo_config)

    @cached_property
    def map_service(self):
        from zzz_od.game_data.map_area import MapAreaService
        return MapAreaService()

    @cached_property
    def compendium_service(self):
        from zzz_od.game_data.compendium import CompendiumService
        return CompendiumService()

    @cached_property
    def world_patrol_service(self):
        from zzz_od.application.world_patrol.world_patrol_service import (
            WorldPatrolService,
        )
        return WorldPatrolService(self)

    @cached_property
    def telemetry(self):
        from zzz_od.telemetry.telemetry_manager import TelemetryManager
        return TelemetryManager(self)

    @cached_property
    def lost_void(self):
        from zzz_od.application.hollow_zero.lost_void.context.lost_void_context import (
            LostVoidContext,
        )
        return LostVoidContext(self)

    @cached_property
    def withered_domain(self):
        from zzz_od.application.hollow_zero.withered_domain.withered_domain_context import (
            WitheredDomainContext,
        )
        return WitheredDomainContext(self)

    #------------------- 以下是 账号实例级别的 需要在 reload_instance_config 中刷新 -------------------#

    @cached_property
    def game_config(self):
        from zzz_od.config.game_config import GameConfig
        return GameConfig(self.current_instance_idx)

    @cached_property
    def team_config(self):
        from zzz_od.config.team_config import TeamConfig
        return TeamConfig(self.current_instance_idx)

    @cached_property
    def battle_assistant_config(self):
        from zzz_od.application.battle_assistant.battle_assistant_config import (
            BattleAssistantConfig,
        )
        return BattleAssistantConfig(self.current_instance_idx)

    def reload_instance_config(self) -> None:
        OneDragonContext.reload_instance_config(self)

        to_clear_props = [
            'game_config',
            'team_config',
            'battle_assistant_config',
        ]
        for prop in to_clear_props:
            if prop in self.__dict__:
                del self.__dict__[prop]

    def _get_win_title(self) -> str:
        """获取当前配置对应的窗口标题"""
        env_title = os.environ.get('OD_WIN_TITLE', '').strip()
        if env_title:
            return env_title
        if self.game_account_config.use_custom_win_title:
            return self.game_account_config.custom_win_title
        from one_dragon.base.config.game_account_config import GameRegionEnum
        if self.game_account_config.game_region == GameRegionEnum.CN.value.value \
                or self.game_account_config.game_region == GameRegionEnum.CNB.value.value:
            return '绝区零'
        else:
            return 'ZenlessZoneZero'

    def _resolve_browser_cdp_settings(self) -> tuple[str, str, str]:
        cdp_url = (os.environ.get('OD_CDP_URL', '').strip() or self.game_account_config.cdp_url).rstrip('/')
        game_url = os.environ.get('OD_BROWSER_GAME_URL', '').strip() or self.game_account_config.browser_game_url
        url_match = os.environ.get('OD_BROWSER_URL_MATCH', '').strip() or self.game_account_config.browser_url_match
        return cdp_url, game_url, url_match

    def _resolve_linux_x11_settings(self) -> tuple[str, str]:
        display = os.environ.get('OD_X11_DISPLAY', '').strip() or self.game_account_config.x11_display
        launch_cmd = os.environ.get('OD_LINUX_GAME_CMD', '').strip() or self.game_account_config.linux_launch_cmd
        return display, launch_cmd

    def _resolve_controller_mode(self) -> str:
        from one_dragon.base.config.game_account_config import GamePlatformEnum

        env_mode = os.environ.get('OD_CONTROLLER_MODE', '').strip().lower()
        if env_mode in {'linux_x11', 'browser_cdp'}:
            return env_mode
        if env_mode == 'pc' and sys.platform == 'win32':
            return 'pc'
        plat = self.game_account_config.platform
        if plat == GamePlatformEnum.LINUX_X11.value.value:
            return 'linux_x11'
        if plat == GamePlatformEnum.BROWSER_CDP.value.value:
            return 'browser_cdp'
        if sys.platform != 'win32':
            return 'linux_x11' if os.environ.get('OD_X11_DISPLAY', '').strip() else 'browser_cdp'
        return 'pc'

    def _use_browser_cdp_controller(self) -> bool:
        return self._resolve_controller_mode() == 'browser_cdp'

    def on_switch_instance(self) -> None:
        """
        切换实例后更新或重建 controller（含 Linux X11 / 浏览器 CDP 传输配置、窗口标题与按键配置）
        """
        controller = self.controller
        if controller is None:
            return
        want_mode = self._resolve_controller_mode()
        if hasattr(controller, 'open_linux_game'):
            cur_mode = 'linux_x11'
        elif hasattr(controller, 'open_browser_game'):
            cur_mode = 'browser_cdp'
        else:
            cur_mode = 'pc'
        if want_mode != cur_mode:
            self.init_controller()
            return
        if cur_mode == 'browser_cdp':
            cdp_url, game_url, url_match = self._resolve_browser_cdp_settings()
            cur_cdp = getattr(controller, 'cdp_url', '').rstrip('/')
            cur_game = getattr(controller, 'game_url', '')
            cur_match = getattr(controller, 'url_match', '')
            if (cdp_url, game_url, url_match) != (cur_cdp, cur_game, cur_match):
                self.init_controller()
                return
        elif cur_mode == 'linux_x11':
            x11_display, launch_cmd = self._resolve_linux_x11_settings()
            cur_display = getattr(controller, 'x11_display', '')
            cur_cmd = getattr(controller, 'launch_cmd', '')
            if (x11_display, launch_cmd) != (cur_display, cur_cmd):
                self.init_controller()
                return
        if hasattr(controller, 'set_window_title'):
            controller.set_window_title(self._get_win_title())
        if hasattr(controller, 'sync_game_config'):
            controller.sync_game_config(self.game_config)

    def init_controller(self) -> None:
        from one_dragon.base.config.game_account_config import GamePlatformEnum

        if self.controller is not None:
            self.controller.cleanup_after_app_shutdown()

        mode = self._resolve_controller_mode()
        if mode == 'linux_x11':
            from zzz_od.controller.zzz_linux_x11_controller import ZLinuxX11Controller

            x11_display, launch_cmd = self._resolve_linux_x11_settings()
            self.controller = ZLinuxX11Controller(
                game_config=self.game_config,
                x11_display=x11_display,
                title_match=self._get_win_title(),
                launch_cmd=launch_cmd,
                standard_width=self.project_config.screen_standard_width,
                standard_height=self.project_config.screen_standard_height,
            )
            return

        if mode == 'browser_cdp':
            from zzz_od.controller.zzz_browser_controller import ZBrowserController

            cdp_url, game_url, url_match = self._resolve_browser_cdp_settings()
            self.controller = ZBrowserController(
                game_config=self.game_config,
                cdp_url=cdp_url,
                game_url=game_url,
                url_match=url_match,
                title_match=self._get_win_title(),
                standard_width=self.project_config.screen_standard_width,
                standard_height=self.project_config.screen_standard_height,
            )
            return

        forced_pc = os.environ.get('OD_CONTROLLER_MODE', '').strip().lower() == 'pc' and sys.platform == 'win32'
        if forced_pc or self.game_account_config.platform == GamePlatformEnum.PC.value.value:
            from zzz_od.controller.zzz_pc_controller import ZPcController

            self.controller = ZPcController(
                game_config=self.game_config,
                screenshot_method=self.env_config.screenshot_method,
                standard_width=self.project_config.screen_standard_width,
                standard_height=self.project_config.screen_standard_height,
            )
            # 初始化窗口标题
            self.controller.set_window_title(self._get_win_title())

    def init_for_application(self) -> None:
        self.map_service.reload()  # 传送需要用的数据
        self.compendium_service.reload()  # 快捷手册
        self.auto_battle_context.init_screen_area()  # 自动战斗相关的区域 依赖 ScreenLoader

    def init_others(self) -> None:
        self.telemetry.initialize()  # 遥测

    def after_app_shutdown(self) -> None:
        """
        App关闭后进行的操作 关闭一切可能资源操作
        """
        if hasattr(self, 'telemetry') and self.telemetry:
            self.telemetry.shutdown()

        # 上层清理依赖框架服务(如 StateRecordService)，必须先于框架清理
        self.withered_domain.after_app_shutdown()
        self.auto_battle_context.after_app_shutdown()

        from zzz_od.auto_battle.auto_battle_operator import AutoBattleOperator
        AutoBattleOperator.after_app_shutdown()

        OneDragonContext.after_app_shutdown(self)
