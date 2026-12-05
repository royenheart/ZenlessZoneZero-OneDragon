import threading
import time
from copy import deepcopy
from dataclasses import dataclass

import cv2
import numpy as np
from cv2.typing import MatLike

from one_dragon.base.geometry.rectangle import Rect
from one_dragon.base.matcher.match_result import MatchResultList
from one_dragon.base.matcher.ocr.ocr_match_result import OcrMatchResult
from one_dragon.base.matcher.ocr.ocr_matcher import OcrMatcher
from one_dragon.utils import cal_utils, cv2_utils, str_utils
from one_dragon.utils.i18_utils import gt
from one_dragon.utils.log_utils import log


@dataclass(frozen=True)
class OcrCacheEntry:
    """OCR缓存条目"""
    image_id: int  # 图片在内存中的ID
    image: MatLike  # 将图片也缓存起来 防止旧图片没引用被回收 导致出现新图片ID与旧图片重复
    ocr_result_list: list[OcrMatchResult]  # 未按调用方 threshold 裁剪的原始OCR识别结果
    create_time: float  # 创建时间
    color_range: list[list[int]] | None  # 颜色范围
    rect: Rect | None = None  # 识别区域
    crop_first: bool = True  # 先裁剪再识别 用于从连续文本中只提取特定区域的文本
    model_generation: int = 0  # OCR 模型代数（切换 CPU/GPU 或清理后自动失效）
    matcher_id: int = 0  # 产生该条目的 ocr_matcher 实例标识


class OcrService:
    """
    OCR服务
    - 提供缓存
    - 提供并发识别 (未实现)

    缺点：
    - 全图识别后，识别得到的文本无法按选定区域进行精准切割。
      - 例如 [图标]真实文本，会将图标错误识别成某些文本拼在一起，无法通过选择区域精准识别真实文本部分.
    """

    def __init__(
        self,
        ocr_matcher: OcrMatcher,
        max_cache_size: int = 32,
        max_cached_images: int = 5,
    ):
        """
        初始化OCR服务

        Args:
            ocr_matcher: OCR匹配器实例
            max_cache_size: 最大缓存条目数（允许单帧内多区域裁片并存）
            max_cached_images: 最多保留的不同截图数量（限制多帧 1080p 内存占用）
        """
        self.ocr_matcher = ocr_matcher
        self._last_matcher = ocr_matcher
        self.max_cache_size = max_cache_size
        self.max_cached_images = max(1, max_cached_images)

        # 缓存存储：key=图片ID，value为缓存条目
        self._cache_lock = threading.RLock()
        self._cache: dict[int, list[OcrCacheEntry]] = {}
        self._cache_list: list[OcrCacheEntry] = []

    def _clean_expired_cache(self) -> None:
        """
        清除过期缓存（同时受条目总数 max_cache_size 与不同截图数 max_cached_images 双重约束）
        """
        while (
            len(self._cache_list) > self.max_cache_size
            or len(self._cache) > self.max_cached_images
        ):
            if not self._cache_list:
                self._cache.clear()
                break
            oldest_entry = self._cache_list.pop(0)
            image_id = oldest_entry.image_id

            if image_id in self._cache:
                # 从与 image_id 关联的列表中移除特定的条目
                try:
                    self._cache[image_id].remove(oldest_entry)
                    # 如果这个 image_id 的列表现在为空，则从字典中移除该键
                    if not self._cache[image_id]:
                        self._cache.pop(image_id)
                except ValueError:
                    # 在罕见的并发场景下，如果条目已经被移除，可能会发生这种情况，但可以安全地忽略。
                    pass

    def _apply_color_filter(self, image: MatLike, color_range: list[list[int]]) -> MatLike:
        """
        应用颜色过滤，最后返回RGB格式的黑白图，用于OCR。
        不返回原图颜色是因为，如果使用黑色过滤，最后得到会是一个全黑的图片，无法进行识别。

        Args:
            image: 输入图片
            color_range: 颜色范围 [[lower], [upper]]

        Returns:
            过滤后的图片

        Raises:
            ValueError: 颜色过滤配置格式有误或某通道下界高于上界时抛出 附带具体配置 方便定位问题
                （否则只会表现为「未能识别当前画面」，让人误以为字体/分辨率/代码过时）
        """
        if color_range is None:
            return image

        if (not isinstance(color_range, (list, tuple)) or len(color_range) != 2
                or not all(isinstance(bound, (list, tuple)) for bound in color_range)):
            raise ValueError(f'颜色过滤配置格式有误 应为 [[下界],[上界]] 实际 {color_range}')

        image_channels: int = image.shape[2] if image.ndim == 3 else 1
        if len(color_range[0]) != image_channels or len(color_range[1]) != image_channels:
            raise ValueError(
                f'颜色过滤配置的通道数与图片不匹配 图片为 {image_channels} 通道 '
                f'下界 {color_range[0]} 上界 {color_range[1]} 请检查画面配置里该区域的 color_range'
            )

        try:
            lower_bound: np.ndarray = np.array(color_range[0])
            upper_bound: np.ndarray = np.array(color_range[1])
            mask = cv2.inRange(image, lower_bound, upper_bound)
        except Exception as e:
            raise ValueError(
                f'颜色过滤执行失败 下界 {color_range[0]} 上界 {color_range[1]} '
                f'请检查画面配置里该区域的 color_range 原始错误 {e}'
            ) from e
        if np.any(lower_bound.ravel() > upper_bound.ravel()):
            raise ValueError(
                f'颜色过滤配置的下界不能高于上界 下界 {color_range[0]} 上界 {color_range[1]} '
                f'请检查画面配置里该区域的 color_range'
            )
        return cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)

    def _get_ocr_result_list_from_cache(
        self,
        image: MatLike,
        color_range: list[list[int]] | None = None,
        rect: Rect | None = None,
        crop_first: bool = True,
        model_generation: int = 0,
        matcher_id: int = 0,
    ) -> OcrCacheEntry | None:
        """
        从缓存中获取OCR结果
        Args:
            image: 输入图片
            color_range: 颜色范围过滤 [[lower], [upper]]
            rect: 指定区域。识别结果后，筛选在指定区域中出现的结果，即文本所在的矩形有70%以上在指定区域内
            crop_first: 先裁剪再识别 用于从连续文本中只提取特定区域的文本
            model_generation: OCR 模型代数
            matcher_id: 当前 ocr_matcher 实例标识

        Returns:
            缓存条目
        """
        image_id = id(image)
        cache_list = self._cache.get(image_id)
        if cache_list is None:
            return None

        for cache_entry in cache_list:
            if cache_entry.matcher_id != matcher_id:
                continue
            if cache_entry.model_generation != model_generation:
                continue
            # Python 的列表 == 操作符会自动处理嵌套结构和值的比较 包括None
            if cache_entry.color_range != color_range:
                continue
            if cache_entry.crop_first != crop_first:
                continue
            if crop_first and cache_entry.rect != rect:
                continue
            return cache_entry

        return None

    def get_ocr_result_list(
        self,
        image: MatLike,
        color_range: list[list[int]] | None = None,
        rect: Rect | None = None,
        crop_first: bool = True,
        threshold: float = 0,
        merge_line_distance: float = -1,
    ) -> list[OcrMatchResult]:
        """
        获取全图OCR结果，优先从缓存获取

        Args:
            image: 输入图片
            color_range: 颜色范围过滤 [[lower], [upper]]
            rect: 指定区域。识别结果后，筛选在指定区域中出现的结果，即文本所在的矩形有70%以上在指定区域内
            crop_first: 先裁剪再识别 用于从连续文本中只提取指定区域的文本
            threshold: OCR阈值
            merge_line_distance: 行合并距离

        Returns:
            ocr_result_list: OCR识别结果列表
        """
        image_id = id(image)
        with self._cache_lock:
            matcher = self.ocr_matcher
            if self._last_matcher is not matcher:
                self.clear_cache()
                self._last_matcher = matcher
            matcher_id = id(matcher)
            model_gen = int(getattr(matcher, 'model_generation', 0))
            cache_entity = self._get_ocr_result_list_from_cache(
                image=image,
                color_range=color_range,
                rect=rect,
                crop_first=crop_first,
                model_generation=model_gen,
                matcher_id=matcher_id,
            )

        # 检查缓存（缓存存 threshold=0 的全量原始结果，返回时再按调用方 threshold 过滤）
        if cache_entity is not None:
            raw_ocr_result_list = cache_entity.ocr_result_list
        else:
            # 过滤和缓存共用同一份范围快照，避免调用方原地修改缓存中的配置。
            color_range = deepcopy(color_range)

            def _invoke_ocr(target_img: MatLike) -> tuple[list[OcrMatchResult], int | None]:
                if hasattr(matcher, 'ocr_with_generation'):
                    return matcher.ocr_with_generation(target_img, 0, merge_line_distance)
                res = matcher.ocr(target_img, 0, merge_line_distance)
                gen = int(getattr(matcher, 'model_generation', model_gen))
                return res, gen

            # 执行OCR：先裁剪再做颜色过滤，避免对整张 1080p 大图执行无谓的 cv2.inRange
            if crop_first and rect is not None:
                crop_image, crop_rect = cv2_utils.crop_image(image, rect)
                processed_crop = self._apply_color_filter(crop_image, color_range)
                bus = getattr(matcher, 'debug_trace_bus', None)
                if bus is not None:
                    parent_x, parent_y = bus.crop_offset
                    bus.set_crop_offset(parent_x + crop_rect.x1, parent_y + crop_rect.y1)
                try:
                    raw_ocr_result_list, used_gen = _invoke_ocr(processed_crop)
                finally:
                    if bus is not None:
                        bus.reset_crop_offset()
                for ocr_result in raw_ocr_result_list:
                    ocr_result.add_offset(crop_rect.left_top)
            else:
                processed_image = self._apply_color_filter(image, color_range)
                raw_ocr_result_list, used_gen = _invoke_ocr(processed_image)

            # 仅当推理确实基于已加载模型执行、matcher 未替换且模型代数未发生变化时才写入缓存
            with self._cache_lock:
                cur_gen = int(getattr(matcher, 'model_generation', used_gen if used_gen is not None else -1))
                if (
                    used_gen is not None
                    and self.ocr_matcher is matcher
                    and self._last_matcher is matcher
                    and cur_gen == used_gen
                ):
                    cache_entry = OcrCacheEntry(
                        ocr_result_list=raw_ocr_result_list,
                        create_time=time.time(),
                        color_range=color_range,
                        image_id=image_id,
                        image=image,
                        rect=rect,
                        crop_first=crop_first,
                        model_generation=used_gen,
                        matcher_id=matcher_id,
                    )
                    if image_id not in self._cache:
                        self._cache[image_id] = []
                    self._cache[image_id].append(cache_entry)
                    self._cache_list.append(cache_entry)
                    self._clean_expired_cache()

        if threshold > 0:
            ocr_result_list = [r for r in raw_ocr_result_list if r.confidence >= threshold]
        else:
            ocr_result_list = list(raw_ocr_result_list)

        if rect is not None:
            # 过滤出指定区域内的结果
            area_result_list: list[OcrMatchResult] = []

            for ocr_result in ocr_result_list:
                # 检查匹配结果是否和指定区域重叠
                if cal_utils.cal_overlap_percent(ocr_result.rect, rect, base=ocr_result.rect) > 0.7:
                    area_result_list.append(ocr_result)

            return area_result_list
        else:
            return ocr_result_list

    def get_ocr_result_map(
        self,
        image: MatLike,
        color_range: list[list[int]] | None = None,
        rect: Rect | None = None,
        crop_first: bool = True,
        threshold: float = 0,
        merge_line_distance: float = -1,
    ) -> dict[str, MatchResultList]:
        """"
        获取全图OCR结果，优先从缓存获取

        Args:
            image: 输入图片
            color_range: 颜色范围过滤 [[lower], [upper]]
            rect: 指定区域。识别结果后，筛选在指定区域中出现的结果，即文本所在的矩形有70%以上在指定区域内
            crop_first: 先裁剪再识别 用于从连续文本中只提取特定区域的文本
            threshold: OCR阈值
            merge_line_distance: 行合并距离

        Returns:
            ocr_result_map: key=识别文本 value=识别结果列表
        """
        ocr_result_list = self.get_ocr_result_list(
            image=image,
            color_range=color_range,
            rect=rect,
            crop_first=crop_first,
            threshold=threshold,
            merge_line_distance=merge_line_distance
        )
        return self.convert_list_to_map(ocr_result_list)

    def convert_list_to_map(self, ocr_result_list: list[OcrMatchResult]) -> dict[str, MatchResultList]:
        """
        转换OCR识别结果 list -> map
        Args:
            ocr_result_list: OCR识别结果列表

        Returns:
            ocr_result_map: key=识别文本 value=识别结果列表
        """
        result_map: dict[str, MatchResultList] = {}
        for mr in ocr_result_list:
            word: str = mr.data
            if word not in result_map:
                result_map[word] = MatchResultList(only_best=False)
            result_map[word].append(mr, auto_merge=False)
        return result_map

    def find_text_in_area(
        self,
        image: MatLike,
        rect: Rect,
        crop_first: bool,
        target_text: str,
        color_range: list[list[int]] = None,
        threshold: float = 0.6
    ) -> bool:
        """
        在指定区域内查找目标文本

        Args:
            image: 输入图片
            rect: 目标区域
            crop_first: 先裁剪再识别 用于从连续文本中只提取特定区域的文本
            target_text: 要查找的文本
            color_range: 颜色范围过滤
            threshold: 文本匹配阈值

        Returns:
            是否找到目标文本
        """
        ocr_result_list: list[OcrMatchResult] = self.get_ocr_result_list(
            image=image,
            rect=rect,
            crop_first=crop_first,
            color_range=color_range,
        )
        ocr_word_list: list[str] = [i.data for i in ocr_result_list]

        target_word = gt(target_text, 'game')
        target_idx = str_utils.find_best_match_by_difflib(target_word, ocr_word_list, cutoff=threshold)
        return target_idx is not None and target_idx >= 0

    def clear_cache(self) -> None:
        """清空所有缓存并释放图片引用"""
        with self._cache_lock:
            self._cache.clear()
            self._cache_list.clear()
        log.debug("OCR缓存已清空")
