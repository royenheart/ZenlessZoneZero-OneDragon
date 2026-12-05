import itertools
import os
import threading
import time
from collections.abc import Callable
from logging import DEBUG
from typing import Any

from cv2.typing import MatLike

from one_dragon.base.debug.debug_trace_bus import (
    DebugTraceBus,
    PerfTraceItem,
    TimelineTraceItem,
    VisionTraceItem,
)
from one_dragon.base.matcher.match_result import MatchResult, MatchResultList
from one_dragon.base.matcher.ocr import ocr_utils
from one_dragon.base.matcher.ocr.ocr_match_result import OcrMatchResult
from one_dragon.base.matcher.ocr.ocr_matcher import OcrMatcher
from one_dragon.base.web.common_downloader import CommonDownloaderParam
from one_dragon.base.web.zip_downloader import ZipDownloader
from one_dragon.utils import os_utils, str_utils
from one_dragon.utils.i18_utils import gt
from one_dragon.utils.log_utils import log

_GLOBAL_MODEL_GEN = itertools.count(1)

DEFAULT_OCR_MODEL_NAME: str = 'ppocrv6'
PPOCRV6_MODEL_NAME: str = 'ppocrv6'
DEPRECATED_OCR_MODEL_NAMES: frozenset[str] = frozenset({'ppocrv5'})

# OneDragon-Env 仓库各源的 release 下载地址
OCR_DOWNLOAD_URLS: dict[str, str] = {
    'github': 'https://github.com/OneDragon-Anything/OneDragon-Env/releases/download',
    'cnb': 'https://cnb.cool/OneDragon-Anything/OneDragon-Env/-/releases/download',
    'gitee': 'https://gitee.com/OneDragon-Anything/OneDragon-Env/releases/download',
}


def get_ocr_model_dir(ocr_model_name: str) -> str:
    return os_utils.get_path_under_work_dir('assets', 'models', 'onnx_ocr', ocr_model_name)


def get_ocr_download_urls(ocr_model_name: str) -> dict[str, str]:
    """获取OCR模型各源的下载地址。"""
    return {
        source_id: f'{website}/{ocr_model_name}/{ocr_model_name}.zip'
        for source_id, website in OCR_DOWNLOAD_URLS.items()
    }


def get_ocr_model_dict_name(ocr_model_name: str) -> str | None:
    """
    获取模型对应的字典文件名。直接扫描本地文件夹中的字典文件。
    """
    base_dir = get_ocr_model_dir(ocr_model_name)
    if os.path.exists(base_dir):
        for f in os.listdir(base_dir):
            if f.endswith('_dict.txt'):
                return f
    return None


def get_final_file_list(ocr_model_name: str) -> list[str]:
    """
    下载成功后 整个模型的所有文件
    :param ocr_model_name: 模型名称
    :return:
    """
    base_dir = get_ocr_model_dir(ocr_model_name)
    files = [
        os.path.join(base_dir, 'det.onnx'),
        os.path.join(base_dir, 'rec.onnx'),
        os.path.join(base_dir, 'cls.onnx'),
        os.path.join(base_dir, 'simfang.ttf'),
    ]
    dict_name = get_ocr_model_dict_name(ocr_model_name)
    if dict_name is not None:
        files.append(os.path.join(base_dir, dict_name))
    return files


class OnnxOcrParam:
    """
    OCR配置实体类，包含OCR引擎的各项参数设置
    默认值见 onnxocr.utils
    """

    def __init__(
            self,
            ocr_model_name: str = DEFAULT_OCR_MODEL_NAME,
            det_model_name: str = 'det.onnx',
            rec_model_name: str = 'rec.onnx',
            cls_model_name: str = 'cls.onnx',
            dict_name: str | None = None,
            font_name: str = 'simfang.ttf',
            use_gpu: bool = False,
            use_angle_cls: bool = False,
            det_limit_side_len: float = 960.0,
            ocr_model_size: str | None = None,
            hybrid_dispatch: bool = False,
            gpu_min_pixels: int = 64_000,
    ):
        self.ocr_model_name: str = ocr_model_name
        self.models_dir: str = get_ocr_model_dir(ocr_model_name)
        if dict_name is None:
            dict_name = get_ocr_model_dict_name(ocr_model_name)
            if dict_name is None:
                # 首次运行未下载时，根据模型名推导一个默认的字典文件名，避免崩溃
                dict_name = f"{self.ocr_model_name}_dict.txt"
        # ===================================================================
        # I. 设备与性能 (Device & Performance)
        # ===================================================================
        self.use_gpu = use_gpu  # 是否使用GPU进行计算
        self.hybrid_dispatch: bool = bool(hybrid_dispatch)  # 显式开关：是否启用 CPU+GPU 按面积分流
        self.gpu_min_pixels: int = max(0, int(gpu_min_pixels))  # 启用混合分流时路由至 GPU 的最小像素面积

        # ===================================================================
        # II. 模型路径 (Model Paths)
        # ===================================================================
        self.det_model_dir = os.path.join(self.models_dir, det_model_name)  # 文字检测模型文件路径
        self.rec_model_dir = os.path.join(self.models_dir, rec_model_name)  # 文字识别模型文件路径
        self.cls_model_dir = os.path.join(self.models_dir, cls_model_name)  # 方向分类模型文件路径
        self.rec_char_dict_path = os.path.join(self.models_dir, dict_name)  # 字符字典文件路径
        self.vis_font_path = os.path.join(self.models_dir, font_name)  # 可视化字体文件路径

        # ===================================================================
        # III. 核心功能开关 (Core Feature Switches)
        # ===================================================================
        self.use_angle_cls = use_angle_cls  # 是否加载并使用方向分类模型
        if self.ocr_model_name == PPOCRV6_MODEL_NAME or ocr_model_size is None:
            ocr_model_size = 'small'
        self.ocr_model_size: str | None = ocr_model_size

        # ===================================================================
        # IV. 文字检测超参数 (Detection Hyperparameters)
        # ===================================================================
        self.det_limit_side_len = det_limit_side_len  # 输入图像的长边限制

    def to_dict(self) -> dict[str, Any]:
        """将OCR配置转换为字典格式"""
        return {
            'use_gpu': self.use_gpu,
            'det_model_dir': self.det_model_dir,
            'rec_model_dir': self.rec_model_dir,
            'cls_model_dir': self.cls_model_dir,
            'rec_char_dict_path': self.rec_char_dict_path,
            'vis_font_path': self.vis_font_path,
            'use_angle_cls': self.use_angle_cls,
            'det_limit_side_len': self.det_limit_side_len,
            'ocr_model_size': self.ocr_model_size,
        }



class OnnxOcrMatcher(OcrMatcher, ZipDownloader):
    """
    使用onnx的ocr模型 速度更快
    """

    def __init__(
        self,
        ocr_param: OnnxOcrParam | None = None,
        debug_trace_bus: DebugTraceBus | None = None,
    ) -> None:
        if ocr_param is None:
            ocr_param = OnnxOcrParam()
        OcrMatcher.__init__(self)
        self.debug_trace_bus: DebugTraceBus | None = debug_trace_bus
        param = CommonDownloaderParam(
            save_file_path=ocr_param.models_dir,
            save_file_name=f'{ocr_param.ocr_model_name}.zip',
            download_urls=get_ocr_download_urls(ocr_param.ocr_model_name),
            check_existed_list=get_final_file_list(ocr_param.ocr_model_name)
        )
        ZipDownloader.__init__(
            self,
            param=param,
        )
        self._ocr_param: OnnxOcrParam = ocr_param
        self._model = None
        self._cpu_model = None
        self._gpu_model = None
        self._model_generation: int = next(_GLOBAL_MODEL_GEN)

        env_hybrid = os.environ.get('OD_OCR_HYBRID_DISPATCH', '').strip().lower()
        if env_hybrid in {'1', 'true', 'yes', 'on'}:
            self._hybrid_dispatch: bool = True
        elif env_hybrid in {'0', 'false', 'no', 'off'}:
            self._hybrid_dispatch = False
        else:
            self._hybrid_dispatch = bool(ocr_param.hybrid_dispatch)

        env_min_px = os.environ.get('OD_OCR_GPU_MIN_PIXELS', '').strip()
        if env_min_px.isdigit():
            self._gpu_min_pixels: int = int(env_min_px)
        else:
            self._gpu_min_pixels = max(0, int(ocr_param.gpu_min_pixels))

        self._init_lock = threading.Lock()
        self._infer_lock = threading.RLock()
        self._loading: bool = False

    @property
    def model_generation(self) -> int:
        return self._model_generation

    @staticmethod
    def _rect_from_anchor(anchor_position) -> tuple[int, int, int, int] | None:
        """
        Convert OCR detector quadrilateral points to an axis-aligned rectangle.

        Some models return rotated polygons; using only point[0]/point[1]/point[3]
        can produce shifted overlay boxes. We normalize to min/max bounds.
        """
        if anchor_position is None:
            return None

        try:
            xs: list[int] = []
            ys: list[int] = []
            for point in anchor_position:
                if point is None or len(point) < 2:
                    continue
                xs.append(int(round(float(point[0]))))
                ys.append(int(round(float(point[1]))))

            if len(xs) == 0 or len(ys) == 0:
                return None

            x1 = min(xs)
            y1 = min(ys)
            x2 = max(xs)
            y2 = max(ys)
            return x1, y1, max(1, x2 - x1), max(1, y2 - y1)
        except Exception:
            return None

    def init_model(
            self,
            source_order: list[str] | None = None,
            proxy_url: str | None = None,
            ghproxy_url: str | None = None,
            skip_if_existed: bool = True,
            progress_callback: Callable[[float, str], None] | None = None,
            on_source_success: Callable[[str], None] | None = None,
            on_source_failure: Callable[[str], None] | None = None,
            fallback_on_slow: bool = False,
            ) -> bool:
        # 仅在下载/文件校验阶段持有 _init_lock，构建 ONNX 会话前释放，彻底避免与 DirectML gpu_executor 形成锁环死锁
        with self._init_lock:
            log.info('正在加载OCR模型')
            with self._infer_lock:
                if self._cpu_model is not None or self._model is not None:
                    log.info('加载OCR模型完毕')
                    return True
            done: bool = self.download(
                source_order=source_order,
                proxy_url=proxy_url,
                ghproxy_url=ghproxy_url,
                skip_if_existed=skip_if_existed,
                progress_callback=progress_callback,
                on_source_success=on_source_success,
                on_source_failure=on_source_failure,
                fallback_on_slow=fallback_on_slow,
            )
            if not done:
                log.error('下载OCR模型失败')
                return False

        with self._infer_lock:
            if self._cpu_model is not None or self._model is not None:
                log.info('加载OCR模型完毕')
                return True
            start_gen = self._model_generation
            want_gpu = bool(self._ocr_param.use_gpu)
            want_hybrid = bool(self._hybrid_dispatch)
            min_px = self._gpu_min_pixels
            base_args = self._ocr_param.to_dict()
            check_cls = bool(self._ocr_param.use_angle_cls)

        from onnxocr.onnx_paddleocr import ONNXPaddleOcr

        def _build_cpu_model():
            cpu_args = dict(base_args)
            cpu_args['use_gpu'] = False
            return ONNXPaddleOcr(**cpu_args)

        try:
            cpu_model = None
            gpu_model = None

            if want_gpu:
                try:
                    cand_gpu = ONNXPaddleOcr(**base_args)
                    if self._is_gpu_backed(cand_gpu, check_cls=check_cls):
                        gpu_model = cand_gpu
                    else:
                        del cand_gpu
                        log.info('GPU Provider 未生效，OCR 保持使用 CPUExecutionProvider')
                except Exception:
                    log.warning('GPU OCR模型加载失败，自动回退至 CPUExecutionProvider', exc_info=True)

                if gpu_model is not None and want_hybrid:
                    cpu_model = _build_cpu_model()
                    log.info(
                        '已启用混合 OCR 调度(opt-in): 大图(>=%dpx)->GPU, 小裁片/单行->CPU',
                        min_px,
                    )
                elif gpu_model is None:
                    cpu_model = _build_cpu_model()
            else:
                cpu_model = _build_cpu_model()

            with self._infer_lock:
                if self._model_generation != start_gen:
                    # 若并发 init 已率先发布有效模型则直接复用；若是 cleanup/update_use_gpu 重置则丢弃过时会话
                    return self._cpu_model is not None or self._model is not None
                self._cpu_model = cpu_model
                self._gpu_model = gpu_model
                self._model = gpu_model if gpu_model is not None else cpu_model
                self._model_generation = next(_GLOBAL_MODEL_GEN)
                log.info('加载OCR模型完毕')
                return True
        except Exception:
            log.error('OCR模型加载出错', exc_info=True)
            return False

    @staticmethod
    def _is_gpu_backed(model, *, check_cls: bool = False) -> bool:
        try:
            det_provs = model.text_detector.det_onnx_session.get_providers()
            rec_provs = model.text_recognizer.rec_onnx_session.get_providers()
            if not det_provs or det_provs[0] == 'CPUExecutionProvider':
                return False
            if not rec_provs or rec_provs[0] == 'CPUExecutionProvider':
                return False
            if check_cls and getattr(model, 'text_classifier', None) is not None:
                cls_provs = model.text_classifier.cls_onnx_session.get_providers()
                if not cls_provs or cls_provs[0] == 'CPUExecutionProvider':
                    return False
            return True
        except Exception:
            return False

    def _get_or_create_cpu_fallback(self, expected_gen: int):
        """GPU 运行时异常时的按需懒加载 CPU 回退（无锁构建，仅在代数未变时发布）。"""
        with self._infer_lock:
            if self._model_generation != expected_gen:
                return self._cpu_model, None
            if self._cpu_model is not None:
                self._gpu_model = None
                self._model = self._cpu_model
                self._model_generation = next(_GLOBAL_MODEL_GEN)
                return self._cpu_model, self._model_generation
            cpu_args = dict(self._ocr_param.to_dict())
            cpu_args['use_gpu'] = False

        from onnxocr.onnx_paddleocr import ONNXPaddleOcr
        cpu_model = ONNXPaddleOcr(**cpu_args)

        with self._infer_lock:
            if self._model_generation != expected_gen:
                return (self._cpu_model if self._cpu_model is not None else cpu_model), None
            self._cpu_model = cpu_model
            self._gpu_model = None
            self._model = cpu_model
            self._model_generation = next(_GLOBAL_MODEL_GEN)
            return cpu_model, self._model_generation

    def _run_model_ocr_with_gen(
        self,
        image: MatLike,
        *,
        det: bool = True,
        rec: bool = True,
        cls: bool = False,
    ) -> tuple[list, int | None]:
        """统一 OCR 推理入口：返回 (结果, 实际执行时的模型代数)；若因并发重置未执行推理则代数为 None。

        _infer_lock 仅用于快照模型引用与代数，不跨 session.run() 持有，既避免与 DirectML
        gpu_executor 发生锁序反转死锁，也不让纯 CPU / CUDA OCR 阻塞在单线程 gpu_executor 上。
        """
        with self._infer_lock:
            need_init = self._cpu_model is None and self._model is None
        if need_init:
            if not self.init_model():
                return [], None

        with self._infer_lock:
            cpu_model = self._cpu_model
            gpu_model = self._gpu_model
            primary = self._model
            used_gen = self._model_generation
            hybrid = self._hybrid_dispatch
            min_px = self._gpu_min_pixels

        if cpu_model is None and primary is None:
            return [], None

        use_gpu_path = False
        if gpu_model is not None:
            if not hybrid:
                use_gpu_path = True
            elif det:
                if min_px == 0:
                    use_gpu_path = True
                elif image is not None and hasattr(image, 'shape') and len(image.shape) >= 2:
                    if (int(image.shape[0]) * int(image.shape[1])) >= min_px:
                        use_gpu_path = True

        chosen = gpu_model if use_gpu_path else (cpu_model if cpu_model is not None else primary)
        try:
            res = chosen.ocr(image, det=det, rec=rec, cls=cls)
            return res, used_gen
        except Exception:
            if use_gpu_path:
                log.warning('GPU OCR 运行异常，该模型周期内按需回退并重试 CPU', exc_info=True)
                fb_model, fb_gen = self._get_or_create_cpu_fallback(used_gen)
                if fb_model is not None:
                    res = fb_model.ocr(image, det=det, rec=rec, cls=cls)
                    return res, fb_gen
            raise

    def _run_model_ocr(
        self,
        image: MatLike,
        *,
        det: bool = True,
        rec: bool = True,
        cls: bool = False,
    ) -> list:
        res, _gen = self._run_model_ocr_with_gen(image, det=det, rec=rec, cls=cls)
        return res

    def _reset_models_locked(self, *, new_use_gpu: bool | None = None) -> None:
        with self._infer_lock:
            if new_use_gpu is not None:
                self._ocr_param.use_gpu = new_use_gpu
            self._gpu_model = None
            self._cpu_model = None
            self._model = None
            self._model_generation = next(_GLOBAL_MODEL_GEN)

    def cleanup(self) -> None:
        """
        释放底层模型实例资源，协助 GC 回收 ONNX 会话
        """
        self._reset_models_locked()

    def update_use_gpu(self, use_gpu: bool) -> None:
        """
        更新是否使用GPU

        Args:
            use_gpu: 是否使用GPU
        """
        if self._ocr_param.use_gpu == use_gpu:
            return
        self._reset_models_locked(new_use_gpu=use_gpu)

    def is_use_gpu(self) -> bool:
        return self._ocr_param.use_gpu

    def run_ocr_single_line(self, image: MatLike, threshold: float = 0, strict_one_line: bool = True) -> str:
        """
        单行文本识别 手动合成一行 按匹配结果从左到右 从上到下
        理论中文情况不会出现过长分行的 这里只是为了兼容英语的情况
        :param image: 图片
        :param threshold: 阈值
        :param strict_one_line: True时认为当前只有单行文本 False时依赖程序合并成一行
        :return:
        """
        if strict_one_line:
            return self._run_ocr_without_det(image, threshold)
        else:
            ocr_map: dict = self.run_ocr(image, threshold)
            tmp = ocr_utils.merge_ocr_result_to_single_line(ocr_map, join_space=False)
            return tmp

    def run_ocr(self, image: MatLike, threshold: float | None = 0,
                merge_line_distance: float = -1) -> dict[str, MatchResultList]:
        """
        对图片进行OCR 返回所有匹配结果
        :param image: 图片
        :param threshold: 匹配阈值
        :param merge_line_distance: 多少行距内合并结果 -1为不合并 理论中文情况不会出现过长分行的 这里只是为了兼容英语的情况
        :return: {key_word: []}
        """
        if image is None:
            log.warning('OCR输入的图片为None')
            return {}
        start_time = time.time()
        result_map: dict = {}
        scan_result_list: list = self._run_model_ocr(
            image,
            det=True,
            rec=True,
            cls=self._ocr_param.use_angle_cls
        )
        if len(scan_result_list) == 0:
            if log.isEnabledFor(DEBUG):
                log.debug('OCR结果 %s 耗时 %.2f', result_map.keys(), time.time() - start_time)
            return result_map

        scan_result = scan_result_list[0]
        for anchor in scan_result:
            anchor_position = anchor[0]
            anchor_text = anchor[1][0]
            anchor_score = anchor[1][1]
            if anchor_score < threshold:
                continue
            rect = self._rect_from_anchor(anchor_position)
            if rect is None:
                continue
            if anchor_text not in result_map:
                result_map[anchor_text] = MatchResultList(only_best=False)
            result_map[anchor_text].append(
                MatchResult(
                    anchor_score,
                    rect[0],
                    rect[1],
                    rect[2],
                    rect[3],
                    data=anchor_text,
                )
            )

        if merge_line_distance != -1:
            result_map = ocr_utils.merge_ocr_result_to_multiple_line(result_map, join_space=True,
                                                                     merge_line_distance=merge_line_distance)

        elapsed_ms = (time.time() - start_time) * 1000.0
        self._emit_debug_vision(result_map)
        self._emit_debug_perf_and_timeline(elapsed_ms, len(result_map))

        if log.isEnabledFor(DEBUG):
            log.debug('OCR结果 %s 耗时 %.2f', result_map.keys(), time.time() - start_time)
        return result_map

    def _run_ocr_without_det(self, image: MatLike, threshold: float = 0) -> str:
        """
        不使用检测模型分析图片内文字的分布
        默认传入的图片仅有文字信息
        :param image: 图片
        :param threshold: 匹配阈值
        :return: [[("text", "score"),]] 由于禁用了空格，可以直接取第一个元素
        """
        start_time = time.time()
        scan_result: list = self._run_model_ocr(
            image,
            det=False,
            rec=True,
            cls=self._ocr_param.use_angle_cls
        )
        if not scan_result or not scan_result[0]:
            return ""
        img_result = scan_result[0]  # 取第一张图片
        if len(img_result) > 1:
            log.debug("禁检测的OCR模型返回多个识别结果")  # 目前没有出现这种情况

        if img_result[0][1] < threshold:
            log.debug("OCR模型返回的识别结果置信度低于阈值")
            return ""
        if log.isEnabledFor(DEBUG):
            log.debug('OCR结果 %s 耗时 %.2f', scan_result, time.time() - start_time)
        return img_result[0][0]

    def match_words(
            self,
            image: MatLike, words: list[str],
            threshold: float = 0,
            same_word: bool = False,
            ignore_case: bool = True,
            lcs_percent: float = -1,
            merge_line_distance: float = -1,
    ) -> dict[str, MatchResultList]:
        """
        在图片中查找关键词 返回所有词对应的位置
        :param image: 图片
        :param words: 关键词
        :param threshold: 匹配阈值
        :param same_word: 要求整个词一样
        :param ignore_case: 忽略大小写
        :param lcs_percent: 最长公共子序列长度百分比 -1代表不使用 same_word=True时不生效
        :param merge_line_distance: 多少行距内合并结果 -1为不合并
        :return: {key_word: []}
        """
        all_match_result: dict = self.run_ocr(image, threshold, merge_line_distance=merge_line_distance)
        match_key = set()
        for k in all_match_result:
            for w in words:
                ocr_result: str = k
                ocr_target = gt(w, 'ocr')
                if ignore_case:
                    ocr_result = ocr_result.lower()
                    ocr_target = ocr_target.lower()

                if same_word:
                    if ocr_result == ocr_target:
                        match_key.add(k)
                else:
                    if lcs_percent == -1:
                        if ocr_result.find(ocr_target) != -1:
                            match_key.add(k)
                    else:
                        if str_utils.find_by_lcs(ocr_target, ocr_result, percent=lcs_percent):
                            match_key.add(k)

        return {key: all_match_result[key] for key in match_key if key in all_match_result}

    def ocr_with_generation(
            self,
            image: MatLike,
            threshold: float = 0,
            merge_line_distance: float = -1,
    ) -> tuple[list[OcrMatchResult], int | None]:
        """执行 OCR 并原子返回结果与实际使用的模型代数（若因并发重置未执行推理，代数为 None）。"""
        if image is None:
            return [], None
        start_time = time.time()
        ocr_result_list: list[OcrMatchResult] = []

        scan_result_list, used_gen = self._run_model_ocr_with_gen(image, det=True, rec=True, cls=False)
        if len(scan_result_list) == 0:
            if log.isEnabledFor(DEBUG):
                log.debug('OCR结果 [] 耗时 %.2f', time.time() - start_time)
            return ocr_result_list, used_gen

        scan_result = scan_result_list[0]  # 只取第一张图片
        for anchor in scan_result:
            anchor_position = anchor[0]
            anchor_text = anchor[1][0]
            anchor_score = anchor[1][1]
            if anchor_score < threshold:
                continue
            rect = self._rect_from_anchor(anchor_position)
            if rect is None:
                continue

            result = OcrMatchResult(
                anchor_score,
                rect[0],
                rect[1],
                rect[2],
                rect[3],
                data=anchor_text)
            ocr_result_list.append(result)

        if merge_line_distance != -1:
            pass  # TODO

        elapsed_ms = (time.time() - start_time) * 1000.0
        self._emit_debug_vision_from_ocr_results(ocr_result_list)
        self._emit_debug_perf_and_timeline(elapsed_ms, len(ocr_result_list))

        if log.isEnabledFor(DEBUG):
            log.debug('OCR结果 %s 耗时 %.2f', [i.data for i in ocr_result_list], time.time() - start_time)

        return ocr_result_list, used_gen

    def ocr(
            self,
            image: MatLike,
            threshold: float = 0,
            merge_line_distance: float = -1,
    ) -> list[OcrMatchResult]:
        """
        对图片进行OCR 返回所有识别结果

        Args:
            image: 图片
            threshold: 匹配阈值
            merge_line_distance: 多少行距内合并结果 -1为不合并 理论中文情况不会出现过长分行的 这里只是为了兼容英语的情况

        Returns:
            ocr_result_list: 识别结果列表
        """
        ocr_result_list, _used_gen = self.ocr_with_generation(
            image,
            threshold=threshold,
            merge_line_distance=merge_line_distance,
        )
        return ocr_result_list

    def _emit_debug_vision(
        self,
        result_map: dict[str, MatchResultList],
    ) -> None:
        bus = self.debug_trace_bus
        if bus is None or not bus.enabled or not result_map:
            return

        pushed = 0
        max_items = 60
        for text, match_list in result_map.items():
            if match_list is None:
                continue
            for match in match_list.arr:
                if pushed >= max_items:
                    return
                label = str(text or "").strip()
                if len(label) > 32:
                    label = label[:29] + "..."
                bus.add_vision(
                    VisionTraceItem(
                        source="ocr",
                        label=label,
                        x1=match.x,
                        y1=match.y,
                        x2=match.x + match.w,
                        y2=match.y + match.h,
                        score=match.confidence,
                    )
                )
                pushed += 1

    def _emit_debug_vision_from_ocr_results(
        self,
        ocr_results: list[OcrMatchResult],
    ) -> None:
        bus = self.debug_trace_bus
        if bus is None or not bus.enabled or not ocr_results:
            return

        for result in ocr_results[:60]:
            label = str(result.data or "").strip()
            if len(label) > 32:
                label = label[:29] + "..."
            bus.add_vision(
                VisionTraceItem(
                    source="ocr",
                    label=label,
                    x1=result.x,
                    y1=result.y,
                    x2=result.x + result.w,
                    y2=result.y + result.h,
                    score=result.confidence,
                )
            )

    def _emit_debug_perf_and_timeline(self, elapsed_ms: float, item_count: int) -> None:
        bus = self.debug_trace_bus
        if bus is None or not bus.enabled:
            return
        bus.add_perf(
            PerfTraceItem(
                metric="ocr_ms",
                value=float(elapsed_ms),
                unit="ms",
                meta={"text_items": item_count},
            )
        )
        bus.add_timeline(
            TimelineTraceItem(
                category="vision",
                title="ocr",
                detail=f"{item_count} items / {elapsed_ms:.1f}ms",
                level="DEBUG",
            )
        )


def __debug():
    ocr = OnnxOcrMatcher()
    ocr.init_model(source_order=['gitee'])

    from one_dragon.utils import debug_utils
    img = debug_utils.get_debug_image('1')
    print(ocr.run_ocr(img))


if __name__ == '__main__':
    __debug()
