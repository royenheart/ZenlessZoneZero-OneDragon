from one_dragon.base.operation.operation_edge import node_from
from one_dragon.base.operation.operation_node import operation_node
from one_dragon.base.operation.operation_notify import node_notify, NotifyTiming
from one_dragon.base.operation.operation_round_result import OperationRoundResult
from zzz_od.application.email_app import email_app_const
from zzz_od.application.zzz_application import ZApplication
from zzz_od.context.zzz_context import ZContext
from zzz_od.operation.back_to_normal_world import BackToNormalWorld


class EmailApp(ZApplication):

    """邮件:自动领取游戏内未读邮件奖励(菲林/材料)。无消耗。"""

    def __init__(self, ctx: ZContext):
        """
        每天自动接收邮件奖励
        """
        ZApplication.__init__(
            self,
            ctx=ctx,
            app_id=email_app_const.APP_ID,
            op_name=email_app_const.APP_NAME,
        )

    def handle_init(self) -> None:
        """
        执行前的初始化 由子类实现
        注意初始化要全面 方便一个指令重复使用
        """
        self._esc_menu_attempts: int = 0
        self._esc_menu_wait_rounds: int = 0

    @operation_node(name='初始化返回大世界', is_start_node=True)
    def back_at_first(self) -> OperationRoundResult:
        self._esc_menu_attempts = 0
        self._esc_menu_wait_rounds = 0
        screen_name = self.check_and_update_current_screen(self.last_screenshot)
        if screen_name in ('菜单', '邮件'):
            return self.round_success(status=screen_name)
        op = BackToNormalWorld(self.ctx)
        return self.round_by_op_result(op.execute())

    @node_from(from_name='初始化返回大世界')
    @operation_node(name='打开菜单', node_max_retry_times=6)
    def open_menu(self) -> OperationRoundResult:
        screen_name = self.check_and_update_current_screen(self.last_screenshot)
        if screen_name in ('菜单', '邮件'):
            return self.round_success(status=screen_name)
        # Linux X11 / 云游戏键盘模式下仅按一次 Esc，随后 0.5s 短轮询最多 5 轮（共 2.5s），避免盲等也避免连按误关菜单
        is_x11 = hasattr(self.ctx.controller, 'x11')
        is_gamepad = bool(getattr(self.ctx.controller, 'is_gamepad', False))
        if is_x11 and not is_gamepad:
            if self._esc_menu_attempts < 1 and screen_name == '大世界-普通':
                self._esc_menu_attempts += 1
                self._esc_menu_wait_rounds = 0
                self.ctx.controller.active_window()
                self.ctx.controller.btn_controller.tap('escape')
                return self.round_wait(status='Esc呼出菜单', wait=0.5)
            if self._esc_menu_attempts >= 1 and self._esc_menu_wait_rounds < 4:
                self._esc_menu_wait_rounds += 1
                return self.round_wait(status='等待菜单展开', wait=0.5)
        return self.round_by_goto_screen(screen_name='菜单')

    @node_from(from_name='打开菜单')
    @operation_node(name='打开邮件')
    def goto_email(self) -> OperationRoundResult:
        return self.round_by_goto_screen(screen_name='邮件')

    @node_from(from_name='打开邮件')
    @node_notify(when=NotifyTiming.CURRENT_SUCCESS)
    @operation_node(name='全部领取')
    def click_get_all(self) -> OperationRoundResult:
        """
        邮件画面 点击全部领取
        就算时灰色的也能识别到
        :return:
        """
        return self.round_by_find_and_click_area(self.last_screenshot, '邮件', '全部领取', success_wait=1, retry_wait=1)

    @node_from(from_name='全部领取')
    @operation_node(name='确认')
    def click_confirm(self) -> OperationRoundResult:
        """
        邮件画面 领取后点击确认
        :return:
        """
        target_word_list = [
            '确认',  # 正常领取的情况
            '确定',  # 某种物品爆满了
        ]
        return self.round_by_ocr_and_click_by_priority(
            target_cn_list=target_word_list,
            success_wait=1,
            retry_wait=1,
        )

    @node_from(from_name='确认')  # 确认之后返回
    @node_from(from_name='确认', success=False)  # 没有确认 其实就是没有东西能领取 也返回
    @node_from(from_name='全部领取', success=False)  # 没找到全部领取的话 也返回
    @operation_node(name='返回菜单')
    def back_to_menu(self) -> OperationRoundResult:
        """
        返回菜单
        领取后的确认按钮可以不按 直接点击外层也可以返回
        :return:
        """
        return self.round_by_find_and_click_area(self.last_screenshot, '菜单', '返回', success_wait=1, retry_wait=1)

    @node_from(from_name='返回菜单')
    @node_from(from_name='返回菜单', success=False)
    @operation_node(name='返回大世界')
    def back_to_world(self) -> OperationRoundResult:
        op = BackToNormalWorld(self.ctx)
        return self.round_by_op_result(op.execute())
