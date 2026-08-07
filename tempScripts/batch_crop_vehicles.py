"""批量检测图片中的车辆，输出车辆 crop 和对应的 YOLO 标注。

本脚本不接收命令行参数。请直接修改文件末尾 ``__main__`` 示例中的
数据集路径和文件夹列表，然后运行本文件。
"""

from __future__ import annotations

import os
import io
import json
import statistics
import sys
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, redirect_stdout
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator, TextIO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEPLOY_DIR = PROJECT_ROOT / "deploy"

# 直接运行 tempScripts 下的脚本时，项目根目录不一定在 sys.path 中。
for import_path in (PROJECT_ROOT, DEPLOY_DIR):
    import_path_text = str(import_path)
    if import_path_text not in sys.path:
        sys.path.insert(0, import_path_text)

from testbench import CONFIG, DEVICE


def _configure_windows_dll_paths() -> list[Any]:
    """在导入 Paddle 前注册 uv 环境中的 NVIDIA DLL 目录。"""
    if sys.platform != "win32":
        return []

    nvidia_root = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    if not nvidia_root.is_dir():
        return []

    dll_directories = sorted(
        {dll_path.parent for dll_path in nvidia_root.rglob("*.dll")},
        key=lambda path: str(path).casefold(),
    )
    if not dll_directories:
        return []

    current_path = os.environ.get("PATH", "")
    os.environ["PATH"] = os.pathsep.join(
        [*(str(path) for path in dll_directories), current_path]
    )

    # 必须保留 add_dll_directory 返回的句柄，否则目录会被移出搜索路径。
    if not hasattr(os, "add_dll_directory"):
        return []
    return [os.add_dll_directory(str(path)) for path in dll_directories]


_DLL_DIRECTORY_HANDLES = _configure_windows_dll_paths()

# 这些模块会导入 Paddle/CUDA，必须放在 DLL 路径配置之后。
import cv2
import numpy as np
import paddle
import yaml
from python.infer import Detector
from keypoint_preprocess import expand_crop


SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
EXPAND_RATIO = 0.1
MODE_ORIGINAL = "original"
MODE_TRANSFORMED = "transformed"
DEFAULT_IOU_THRESHOLD = 0.8
DEFAULT_DETECTION_THRESHOLD = 0.8
DEFAULT_MIN_CROP_SHORT_SIDE = 300
DEFAULT_INFERENCE_BATCH_SIZE = 16
DEFAULT_DECODE_WORKERS = 12
DEFAULT_OPENCV_THREADS = 8
DEFAULT_WRITE_WORKERS = 4
DEFAULT_PREFETCH_BATCHES = 2
DEFAULT_WRITE_QUEUE_SIZE = 64
DEFAULT_LOG_INTERVAL = 100
DEFAULT_RESUME = True
LABELS_DIR_NAME = "labels"
DEFAULT_REPORT_NAME = "vehicle_crop_summary.md"
RESUME_MANIFEST_NAME = ".vehicle_crop_resume.jsonl"


def _project_path(value: str | os.PathLike[str]) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _load_detector_settings() -> tuple[Path, str]:
    """读取 testbench.py 指向的 PP-Vehicle 检测配置。"""
    config_path = _project_path(CONFIG)
    if not config_path.is_file():
        raise FileNotFoundError(f"PP-Vehicle 配置文件不存在: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    try:
        det_config = config["DET"]
        model_dir = _project_path(det_config["model_dir"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"PP-Vehicle 检测配置不完整: {config_path}") from exc

    if not model_dir.is_dir():
        raise FileNotFoundError(f"本地车辆检测模型不存在: {model_dir}")
    device = DEVICE.upper()
    if device not in {"CPU", "GPU", "XPU", "NPU", "GCU"}:
        raise ValueError(f"testbench.py 中的 DEVICE 不受支持: {DEVICE}")
    return model_dir, device


def _find_images(input_dir: Path) -> list[Path]:
    """仅返回输入目录当前层的受支持图片。"""
    return sorted(
        (
            path
            for path in input_dir.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
        ),
        key=lambda path: path.name.casefold(),
    )


def _read_image_rgb(image_path: Path) -> np.ndarray:
    """使用二进制读取以支持 Windows 中文路径。"""
    with image_path.open("rb") as file:
        encoded_data = np.frombuffer(file.read(), dtype=np.uint8)
    if encoded_data.size == 0:
        raise ValueError("图片文件为空")

    image_bgr = cv2.imdecode(encoded_data, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError("OpenCV 无法解码图片")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def _write_image_rgb(output_path: Path, image_rgb: np.ndarray) -> None:
    """按原扩展名编码并以二进制方式写入，已有文件会被覆盖。"""
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    success, encoded_data = cv2.imencode(output_path.suffix, image_bgr)
    if not success:
        raise OSError(f"OpenCV 无法编码 {output_path.suffix} 格式")
    with output_path.open("wb") as file:
        file.write(encoded_data.tobytes())


def _split_detection_result(
    result: dict[str, np.ndarray],
) -> list[dict[str, np.ndarray]]:
    """根据 boxes_num 将批量检测结果拆成逐图结果。"""
    boxes = result["boxes"]
    boxes_num = result["boxes_num"]
    split_results = []
    start_index = 0
    for box_count_value in boxes_num:
        box_count = int(box_count_value)
        end_index = start_index + box_count
        split_results.append(
            {
                "boxes": boxes[start_index:end_index],
                "boxes_num": np.asarray([box_count], dtype=np.int32),
            }
        )
        start_index = end_index
    if start_index != len(boxes):
        raise ValueError(
            f"批量检测结果无法拆分: boxes={len(boxes)}, boxes_num={start_index}"
        )
    return split_results


def _batched_detection_records(
    detector: Detector,
    image_paths: list[Path],
    batch_size: int,
    detection_threshold: float,
    decode_executor: ThreadPoolExecutor,
    prefetch_batches: int,
) -> Iterator[
    tuple[
        Path,
        np.ndarray | None,
        dict[str, np.ndarray] | None,
        dict[str, np.ndarray] | None,
        Exception | None,
    ]
]:
    """有界预取图片并分批推理，按原输入顺序返回逐图结果。"""
    max_prefetched_images = max(batch_size, batch_size * prefetch_batches)
    path_iterator = iter(image_paths)
    pending_reads: deque[tuple[Path, Future[np.ndarray]]] = deque()

    def fill_read_queue() -> None:
        while len(pending_reads) < max_prefetched_images:
            try:
                image_path = next(path_iterator)
            except StopIteration:
                break
            pending_reads.append(
                (image_path, decode_executor.submit(_read_image_rgb, image_path))
            )

    fill_read_queue()
    while pending_reads:
        batch_entries = [
            pending_reads.popleft()
            for _ in range(min(batch_size, len(pending_reads)))
        ]
        batch_paths = [image_path for image_path, _ in batch_entries]
        images_by_position: list[np.ndarray | None] = [None] * len(batch_entries)
        read_errors: dict[int, Exception] = {}
        inference_images = []
        for position, (_, read_future) in enumerate(batch_entries):
            try:
                image_rgb = read_future.result()
            except Exception as exc:
                read_errors[position] = exc
                continue
            images_by_position[position] = image_rgb
            inference_images.append(image_rgb)
        fill_read_queue()

        raw_results = []
        filtered_results = []
        inference_error = None
        if inference_images:
            try:
                # PaddleDetection 默认每批打印 ``Test iter 0``。十万张图片时会
                # 产生大量终端输出，因此只屏蔽该内部进度信息。
                with redirect_stdout(io.StringIO()):
                    batch_result = detector.predict_image(
                        inference_images, visual=False
                    )
                raw_results = _split_detection_result(batch_result)
                filtered_batch_result = detector.filter_box(
                    batch_result, detection_threshold
                )
                filtered_results = _split_detection_result(filtered_batch_result)
                if (
                    len(raw_results) != len(inference_images)
                    or len(filtered_results) != len(inference_images)
                ):
                    raise ValueError(
                        "检测结果图片数与输入批次图片数不一致: "
                        f"raw={len(raw_results)}, filtered={len(filtered_results)}, "
                        f"inputs={len(inference_images)}"
                    )
            except Exception as exc:
                inference_error = exc

        result_index = 0
        for position, image_path in enumerate(batch_paths):
            if position in read_errors:
                yield image_path, None, None, None, read_errors[position]
                continue
            image_rgb = images_by_position[position]
            assert image_rgb is not None
            if inference_error is not None:
                yield image_path, image_rgb, None, None, inference_error
                continue
            yield (
                image_path,
                image_rgb,
                raw_results[result_index],
                filtered_results[result_index],
                None,
            )
            result_index += 1


def _normalize_box(
    box: list[int] | tuple[int, int, int, int],
    image_width: int,
    image_height: int,
) -> tuple[float, float, float, float]:
    """将绝对坐标 xyxy 转为归一化 xyxy。"""
    xmin, ymin, xmax, ymax = box
    return (
        max(0.0, min(1.0, xmin / image_width)),
        max(0.0, min(1.0, ymin / image_height)),
        max(0.0, min(1.0, xmax / image_width)),
        max(0.0, min(1.0, ymax / image_height)),
    )


def _box_to_yolo_line(
    class_id: int,
    box: list[int] | tuple[int, int, int, int],
    image_width: int,
    image_height: int,
) -> str:
    """将绝对坐标 xyxy 转为标准 YOLO 的 class/x_center/y_center/w/h。"""
    xmin, ymin, xmax, ymax = _normalize_box(box, image_width, image_height)
    center_x = (xmin + xmax) / 2.0
    center_y = (ymin + ymax) / 2.0
    width = xmax - xmin
    height = ymax - ymin
    return f"{class_id} {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}"


def _yolo_line_to_box(line: str) -> tuple[int, tuple[float, float, float, float]]:
    """将一行 YOLO 标注转换为 class 和归一化 xyxy。"""
    parts = line.split()
    if len(parts) != 5:
        raise ValueError(f"YOLO 标注应有 5 列，实际为 {len(parts)} 列: {line!r}")
    class_id = int(parts[0])
    center_x, center_y, width, height = map(float, parts[1:])
    return class_id, (
        center_x - width / 2.0,
        center_y - height / 2.0,
        center_x + width / 2.0,
        center_y + height / 2.0,
    )


def _write_yolo_labels(label_path: Path, lines: list[str]) -> None:
    """写入与源图片同名的 YOLO 标注；无框时写入空文件。"""
    label_path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(lines)
    if content:
        content += "\n"
    label_path.write_text(content, encoding="utf-8")


@lru_cache(maxsize=None)
def _load_reference_boxes_cached(
    label_path_text: str,
    modified_time_ns: int,
    file_size: int,
) -> tuple[tuple[int, int, tuple[float, float, float, float]], ...]:
    """按路径和文件版本缓存基准标注，避免变换图重复打开小文件。"""
    del modified_time_ns, file_size  # 仅用于构成缓存键。
    label_path = Path(label_path_text)
    reference_boxes = []
    for vehicle_number, line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        class_id, box = _yolo_line_to_box(line)
        reference_boxes.append((vehicle_number, class_id, box))
    return tuple(reference_boxes)


def _load_reference_boxes(
    label_path: Path,
) -> tuple[tuple[int, int, tuple[float, float, float, float]], ...]:
    """读取基准 YOLO 标注；同一文件版本在进程内只解析一次。"""
    if not label_path.is_file():
        raise FileNotFoundError(f"找不到原图基准标注: {label_path}")
    file_stat = label_path.stat()
    return _load_reference_boxes_cached(
        str(label_path.resolve()), file_stat.st_mtime_ns, file_stat.st_size
    )


def _intersection_over_union(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> float:
    """计算两个 xyxy 框的 IoU。"""
    intersection_width = max(0.0, min(first[2], second[2]) - max(first[0], second[0]))
    intersection_height = max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
    intersection = intersection_width * intersection_height
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0.0 else 0.0


def _match_vehicle_numbers(
    detected_boxes: list[tuple[float, float, float, float]],
    reference_boxes: list[tuple[int, int, tuple[float, float, float, float]]],
    iou_threshold: float,
) -> tuple[list[int], list[float | None]]:
    """按一对一最大 IoU 匹配基准编号，未匹配框从基准编号之后继续编号。"""
    candidates = []
    for detected_index, detected_box in enumerate(detected_boxes):
        for vehicle_number, _, reference_box in reference_boxes:
            iou = _intersection_over_union(detected_box, reference_box)
            if iou >= iou_threshold:
                candidates.append((iou, detected_index, vehicle_number))

    assigned: dict[int, tuple[int, float | None]] = {}
    used_reference_numbers: set[int] = set()
    for iou, detected_index, vehicle_number in sorted(
        candidates, key=lambda item: (-item[0], item[1], item[2])
    ):
        if detected_index in assigned or vehicle_number in used_reference_numbers:
            continue
        assigned[detected_index] = (vehicle_number, iou)
        used_reference_numbers.add(vehicle_number)

    next_vehicle_number = max(
        (vehicle_number for vehicle_number, _, _ in reference_boxes), default=0
    ) + 1
    vehicle_numbers = []
    matched_ious = []
    for detected_index in range(len(detected_boxes)):
        if detected_index not in assigned:
            assigned[detected_index] = (next_vehicle_number, None)
            next_vehicle_number += 1
        vehicle_number, matched_iou = assigned[detected_index]
        vehicle_numbers.append(vehicle_number)
        matched_ious.append(matched_iou)
    return vehicle_numbers, matched_ious


def _original_stem(transformed_stem: str) -> str:
    """从 ``原图stem__变换名__v001`` 中取出原图 stem。"""
    return transformed_stem.split("__", maxsplit=1)[0]


def _transformation_variant(transformed_stem: str) -> str:
    """从变换图 stem 中取出 ``v001`` 等强度编号。"""
    suffix = transformed_stem.rsplit("__", maxsplit=1)[-1]
    return suffix if suffix.startswith("v") and suffix[1:].isdigit() else "unknown"


def _increment(mapping: dict[str, int], key: str, amount: int = 1) -> None:
    mapping[key] = mapping.get(key, 0) + amount


STAT_COUNTER_KEYS = (
    "processed_image_count",
    "processing_failure_count",
    "raw_detection_count",
    "threshold_detection_count",
    "invalid_crop_count",
    "too_small_crop_count",
    "eligible_crop_count",
    "no_detection_image_count",
    "no_eligible_crop_image_count",
    "crop_count",
    "crop_write_failure_count",
    "label_file_count",
    "label_write_failure_count",
    "reference_label_failure_count",
    "resume_manifest_failure_count",
    "expected_reference_crop_count",
    "matched_crop_count",
    "missing_crop_count",
    "new_crop_count",
    "failure_count",
)
STAT_LIST_KEYS = (
    "confidence_values",
    "crop_width_values",
    "crop_height_values",
    "crop_short_side_values",
    "matched_iou_values",
)


def _new_run_stats() -> dict[str, Any]:
    stats: dict[str, Any] = {key: 0 for key in STAT_COUNTER_KEYS}
    stats.update(
        {
            key: []
            for key in STAT_LIST_KEYS
        }
    )
    stats.update(
        {
            "skipped_existing_image_count": 0,
            "newly_exported_crop_count": 0,
            "resumed_crop_count": 0,
            "variant_stats": {},
        }
    )
    return stats


def _merge_image_stats(
    run_stats: dict[str, Any],
    image_stats: dict[str, Any],
    *,
    resumed: bool = False,
) -> None:
    """合并一张图片的统计；断点记录也通过同一入口恢复。"""
    for key in STAT_COUNTER_KEYS:
        run_stats[key] += int(image_stats.get(key, 0))
    for key in STAT_LIST_KEYS:
        run_stats[key].extend(image_stats.get(key, []))

    if resumed:
        run_stats["skipped_existing_image_count"] += 1
        run_stats["resumed_crop_count"] += int(image_stats.get("crop_count", 0))

    variant = image_stats.get("variant")
    if variant is None:
        return
    variant_record = run_stats["variant_stats"].setdefault(
        variant,
        {
            "image_count": 0,
            "eligible_crop_count": 0,
            "exported_crop_count": 0,
            "expected_reference_crop_count": 0,
            "matched_crop_count": 0,
            "missing_crop_count": 0,
            "new_crop_count": 0,
        },
    )
    variant_record["image_count"] += 1
    variant_record["eligible_crop_count"] += int(
        image_stats.get("eligible_crop_count", 0)
    )
    variant_record["exported_crop_count"] += int(
        image_stats.get("crop_count", 0)
    )
    for key in (
        "expected_reference_crop_count",
        "matched_crop_count",
        "missing_crop_count",
        "new_crop_count",
    ):
        variant_record[key] += int(image_stats.get(key, 0))


def _resume_settings(
    *,
    mode: str,
    model_dir: Path,
    detection_threshold: float,
    min_crop_short_side: int,
    iou_threshold: float,
) -> dict[str, Any]:
    """构造影响检测结果的设置签名，参数改变后自动重新处理。"""
    model_file = model_dir / "model.pdiparams"
    model_stat = model_file.stat() if model_file.is_file() else model_dir.stat()
    return {
        "version": 1,
        "mode": mode,
        "model_dir": str(model_dir),
        "model_size": model_stat.st_size,
        "model_mtime_ns": model_stat.st_mtime_ns,
        "detection_threshold": detection_threshold,
        "min_crop_short_side": min_crop_short_side,
        "iou_threshold": iou_threshold,
        "expand_ratio": EXPAND_RATIO,
    }


def _load_resume_manifest(
    manifest_path: Path,
) -> tuple[dict[str, dict[str, Any]], int]:
    """读取 JSONL 断点清单；同一图片以最后一条有效记录为准。"""
    records: dict[str, dict[str, Any]] = {}
    invalid_line_count = 0
    if not manifest_path.is_file():
        return records, invalid_line_count
    with manifest_path.open("r", encoding="utf-8") as manifest_file:
        for line in manifest_file:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                source_name = record["source_name"]
                if not isinstance(source_name, str):
                    raise TypeError("source_name 不是字符串")
            except (json.JSONDecodeError, KeyError, TypeError):
                invalid_line_count += 1
                continue
            records[source_name] = record
    return records, invalid_line_count


def _resume_record_is_valid(
    record: dict[str, Any],
    image_path: Path,
    output_path: Path,
    settings: dict[str, Any],
    reference_label_path: Path | None,
) -> bool:
    """确认输入、参数、基准标注和全部输出均未变化。"""
    try:
        source_stat = image_path.stat()
        if record.get("settings") != settings:
            return False
        if record.get("source_name") != image_path.name:
            return False
        if record.get("source_size") != source_stat.st_size:
            return False
        if record.get("source_mtime_ns") != source_stat.st_mtime_ns:
            return False

        label_path = output_path / LABELS_DIR_NAME / f"{image_path.stem}.txt"
        if not label_path.is_file():
            return False
        crop_files = record.get("crop_files")
        if not isinstance(crop_files, list):
            return False
        if int(record.get("stats", {}).get("crop_count", -1)) != len(crop_files):
            return False
        for crop_name in crop_files:
            if not isinstance(crop_name, str) or Path(crop_name).name != crop_name:
                return False
            if not (output_path / crop_name).is_file():
                return False

        recorded_reference_mtime = record.get("reference_label_mtime_ns")
        if reference_label_path is None:
            return recorded_reference_mtime is None
        if not reference_label_path.is_file():
            return False
        return recorded_reference_mtime == reference_label_path.stat().st_mtime_ns
    except (OSError, TypeError, ValueError):
        return False


def _make_resume_record(
    image_path: Path,
    crop_names: list[str],
    settings: dict[str, Any],
    image_stats: dict[str, Any],
    reference_label_path: Path | None,
) -> dict[str, Any]:
    source_stat = image_path.stat()
    return {
        "source_name": image_path.name,
        "source_size": source_stat.st_size,
        "source_mtime_ns": source_stat.st_mtime_ns,
        "reference_label_mtime_ns": (
            reference_label_path.stat().st_mtime_ns
            if reference_label_path is not None
            else None
        ),
        "settings": settings,
        "crop_files": crop_names,
        "stats": image_stats,
    }


def _append_resume_record(manifest_file: TextIO, record: dict[str, Any]) -> None:
    manifest_file.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
    manifest_file.write("\n")
    manifest_file.flush()


def _write_image_outputs(
    crop_jobs: list[tuple[Path, np.ndarray]],
    label_path: Path,
    label_lines: list[str],
) -> dict[str, Any]:
    """在线程池中写完一张源图的全部 crop，再提交对应标注。"""
    crop_errors = []
    written_crop_names = []
    for crop_path, vehicle_crop in crop_jobs:
        try:
            _write_image_rgb(crop_path, vehicle_crop)
        except Exception as exc:
            crop_errors.append(f"{crop_path}: {exc}")
        else:
            written_crop_names.append(crop_path.name)

    label_error = None
    if not crop_errors:
        try:
            _write_yolo_labels(label_path, label_lines)
        except Exception as exc:
            label_error = f"{label_path}: {exc}"

    return {
        "success": not crop_errors and label_error is None,
        "written_crop_names": written_crop_names,
        "crop_errors": crop_errors,
        "label_error": label_error,
    }


def _percentage(numerator: int | float, denominator: int | float) -> str:
    if denominator == 0:
        return "-"
    return f"{numerator / denominator:.2%}"


def _describe_values(values: list[float | int]) -> tuple[str, str, str, str, str]:
    if not values:
        return ("0", "-", "-", "-", "-")
    numeric_values = [float(value) for value in values]
    return (
        str(len(numeric_values)),
        f"{min(numeric_values):.3f}",
        f"{max(numeric_values):.3f}",
        f"{statistics.mean(numeric_values):.3f}",
        f"{statistics.median(numeric_values):.3f}",
    )


def _markdown_table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend(
        "| " + " | ".join(str(value) for value in row) + " |" for row in rows
    )
    return lines


def write_markdown_report(
    report_path: str | os.PathLike[str],
    summaries: list[dict[str, Any]],
    parameters: dict[str, Any],
) -> Path:
    """将整批检测统计写入 Markdown 汇总报告。"""
    resolved_report_path = _project_path(report_path)
    resolved_report_path.parent.mkdir(parents=True, exist_ok=True)

    original_summaries = [
        summary for summary in summaries if summary["mode"] == MODE_ORIGINAL
    ]
    transformed_summaries = [
        summary for summary in summaries if summary["mode"] == MODE_TRANSFORMED
    ]

    def total(key: str, selected: list[dict[str, Any]] = summaries) -> int:
        return sum(int(summary.get(key, 0)) for summary in selected)

    original_image_count = total("image_count", original_summaries)
    transformed_image_count = total("image_count", transformed_summaries)
    all_image_count = original_image_count + transformed_image_count
    raw_detection_count = total("raw_detection_count")
    threshold_detection_count = total("threshold_detection_count")
    exported_crop_count = total("crop_count")
    expected_reference_crop_count = total(
        "expected_reference_crop_count", transformed_summaries
    )
    matched_crop_count = total("matched_crop_count", transformed_summaries)
    missing_crop_count = total("missing_crop_count", transformed_summaries)
    new_crop_count = total("new_crop_count", transformed_summaries)

    lines = [
        "# 车辆 Crop 批处理汇总报告",
        "",
        f"- 生成时间：`{datetime.now().astimezone().isoformat(timespec='seconds')}`",
        f"- 报告路径：`{resolved_report_path}`",
        "",
        "## 运行参数",
        "",
    ]
    lines.extend(
        _markdown_table(
            ["参数", "值"],
            [[name, f"`{value}`"] for name, value in parameters.items()],
        )
    )
    lines.extend(
        [
            "",
            "## 总体统计",
            "",
            f"- 原图数量：**{original_image_count}**",
            f"- 变换图数量：**{transformed_image_count}**",
            f"- 总输入图片数：**{all_image_count}**",
            f"- 断点续跑跳过图片：**{total('skipped_existing_image_count')}**",
            f"- 阈值过滤前检测框：**{raw_detection_count}**",
            f"- 达到置信度阈值的检测框：**{threshold_detection_count}** "
            f"（保留率 {_percentage(threshold_detection_count, raw_detection_count)}）",
            f"- 因 crop 最短边不足而过滤：**{total('too_small_crop_count')}**",
            f"- 本次新导出的 crop：**{total('newly_exported_crop_count')}**",
            f"- 从断点恢复的已有 crop：**{total('resumed_crop_count')}**",
            f"- 验证可用的 crop 合计：**{exported_crop_count}**",
            f"- 原图 crop：**{total('crop_count', original_summaries)}**",
            f"- 变换图 crop：**{total('crop_count', transformed_summaries)}**",
            f"- 变换图应匹配的基准 crop 次数：**{expected_reference_crop_count}**",
            f"- 成功继承原编号的 crop：**{matched_crop_count}** "
            f"（匹配率 {_percentage(matched_crop_count, expected_reference_crop_count)}）",
            f"- 丢失 crop：**{missing_crop_count}** "
            f"（丢失率 {_percentage(missing_crop_count, expected_reference_crop_count)}）",
            f"- 新增 crop：**{new_crop_count}**",
            f"- 图片处理失败：**{total('processing_failure_count')}**",
            f"- crop 写入失败：**{total('crop_write_failure_count')}**",
            f"- 标注写入失败：**{total('label_write_failure_count')}**",
            f"- 基准标注读取失败：**{total('reference_label_failure_count')}**",
            f"- 断点记录写入失败：**{total('resume_manifest_failure_count')}**",
            f"- 总耗时：**{sum(float(summary['elapsed_seconds']) for summary in summaries):.2f} 秒**",
            "",
            "## 各目录统计",
            "",
        ]
    )

    folder_rows = []
    for summary in summaries:
        folder_rows.append(
            [
                summary["folder_name"],
                summary["mode"],
                summary["image_count"],
                summary["processed_image_count"],
                summary["skipped_existing_image_count"],
                summary["raw_detection_count"],
                summary["threshold_detection_count"],
                summary["too_small_crop_count"],
                summary["eligible_crop_count"],
                summary["newly_exported_crop_count"],
                summary["resumed_crop_count"],
                summary["crop_count"],
                summary["label_file_count"],
                summary["expected_reference_crop_count"],
                summary["matched_crop_count"],
                summary["missing_crop_count"],
                summary["new_crop_count"],
                _percentage(summary["crop_count"], summary["image_count"]),
                f"{summary['elapsed_seconds']:.2f}",
            ]
        )
    lines.extend(
        _markdown_table(
            [
                "目录",
                "模式",
                "图片",
                "成功处理",
                "断点跳过",
                "原始框",
                "阈值后框",
                "尺寸过滤",
                "合格 crop",
                "本次新导出",
                "断点已有",
                "可用 crop",
                "标注文件",
                "应匹配",
                "已匹配",
                "丢失",
                "新增",
                "每图 crop",
                "耗时(s)",
            ],
            folder_rows,
        )
    )

    filter_rows = []
    for summary in summaries:
        filter_rows.append(
            [
                summary["folder_name"],
                summary["below_threshold_detection_count"],
                summary["invalid_crop_count"],
                summary["too_small_crop_count"],
                summary["no_detection_image_count"],
                summary["no_eligible_crop_image_count"],
                summary["processing_failure_count"],
                summary["crop_write_failure_count"],
                summary["label_write_failure_count"],
                summary["reference_label_failure_count"],
                summary["resume_manifest_failure_count"],
                summary["failure_count"],
            ]
        )
    lines.extend(["", "## 各目录过滤与异常统计", ""])
    lines.extend(
        _markdown_table(
            [
                "目录",
                "低置信度过滤",
                "无效框",
                "尺寸过滤",
                "无阈值后框图片",
                "无合格 crop 图片",
                "处理失败",
                "crop 写入失败",
                "标注写入失败",
                "基准标注失败",
                "断点记录失败",
                "失败项合计",
            ],
            filter_rows,
        )
    )

    variant_rows = []
    for summary in transformed_summaries:
        for variant, variant_stats in sorted(summary["variant_stats"].items()):
            variant_rows.append(
                [
                    summary["folder_name"],
                    variant,
                    variant_stats["image_count"],
                    variant_stats["eligible_crop_count"],
                    variant_stats["exported_crop_count"],
                    variant_stats["expected_reference_crop_count"],
                    variant_stats["matched_crop_count"],
                    variant_stats["missing_crop_count"],
                    variant_stats["new_crop_count"],
                    _percentage(
                        variant_stats["matched_crop_count"],
                        variant_stats["expected_reference_crop_count"],
                    ),
                ]
            )
    lines.extend(["", "## 各变换强度统计", ""])
    if variant_rows:
        lines.extend(
            _markdown_table(
                [
                    "变换目录",
                    "强度",
                    "图片",
                    "合格 crop",
                    "导出 crop",
                    "应匹配",
                    "已匹配",
                    "丢失",
                    "新增",
                    "匹配率",
                ],
                variant_rows,
            )
        )
    else:
        lines.append("本次运行没有变换图统计。")

    distribution_sources = {
        "检测置信度": [
            value for summary in summaries for value in summary["confidence_values"]
        ],
        "导出候选 crop 宽度（像素）": [
            value for summary in summaries for value in summary["crop_width_values"]
        ],
        "导出候选 crop 高度（像素）": [
            value for summary in summaries for value in summary["crop_height_values"]
        ],
        "导出候选 crop 最短边（像素）": [
            value
            for summary in summaries
            for value in summary["crop_short_side_values"]
        ],
        "成功匹配框 IoU": [
            value for summary in summaries for value in summary["matched_iou_values"]
        ],
    }
    distribution_rows = []
    for metric, values in distribution_sources.items():
        count, minimum, maximum, average, median = _describe_values(values)
        distribution_rows.append([metric, count, minimum, maximum, average, median])
    lines.extend(["", "## 数值分布", ""])
    lines.extend(
        _markdown_table(
            ["指标", "样本数", "最小值", "最大值", "平均值", "中位数"],
            distribution_rows,
        )
    )

    folder_distribution_rows = []
    for summary in summaries:
        confidence_description = _describe_values(summary["confidence_values"])
        short_side_description = _describe_values(summary["crop_short_side_values"])
        iou_description = _describe_values(summary["matched_iou_values"])
        folder_distribution_rows.append(
            [
                summary["folder_name"],
                confidence_description[3],
                confidence_description[4],
                short_side_description[3],
                short_side_description[4],
                iou_description[3],
                iou_description[4],
                f"{summary['crop_count'] / summary['image_count']:.3f}"
                if summary["image_count"]
                else "-",
            ]
        )
    lines.extend(["", "## 各目录常用统计量", ""])
    lines.extend(
        _markdown_table(
            [
                "目录",
                "平均置信度",
                "置信度中位数",
                "平均最短边",
                "最短边中位数",
                "平均匹配 IoU",
                "匹配 IoU 中位数",
                "平均每图 crop",
            ],
            folder_distribution_rows,
        )
    )

    lines.extend(
        [
            "",
            "## 统计口径",
            "",
            "- **阈值后框**：置信度达到模型检测阈值的检测框。",
            "- **合格 crop**：检测框有效，且 crop 最短边严格大于最短边阈值。",
            "- **应匹配**：对每张变换图，基准原图标注中可供匹配的 crop 数量；同一原图的不同 v 版本分别统计。",
            "- **已匹配**：变换图 crop 与原图 crop 一对一 IoU 达到阈值，并继承原编号。",
            "- **丢失 crop**：应匹配数量减去已匹配数量，包含未检出、置信度不足、尺寸不足或 IoU 不足。",
            "- **新增 crop**：变换图中没有达到 IoU 阈值的基准框，使用新的 vehicle 编号。",
            "- **断点跳过**：输入、模型、阈值、基准标注以及全部输出文件均通过断点清单校验，因此不重复推理。",
            "- **可用 crop**：本次成功写入与断点校验通过的已有 crop 之和。",
            "- YOLO 标注坐标对应源图坐标系中的外扩 crop 框，格式为 `class x_center y_center width height`。",
            "",
        ]
    )
    resolved_report_path.write_text("\n".join(lines), encoding="utf-8")
    return resolved_report_path


def crop_vehicles(
    input_dir: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    *,
    mode: str = MODE_ORIGINAL,
    reference_output_dir: str | os.PathLike[str] | None = None,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
    detection_threshold: float = DEFAULT_DETECTION_THRESHOLD,
    min_crop_short_side: int = DEFAULT_MIN_CROP_SHORT_SIDE,
    inference_batch_size: int = DEFAULT_INFERENCE_BATCH_SIZE,
    decode_workers: int = DEFAULT_DECODE_WORKERS,
    opencv_threads: int = DEFAULT_OPENCV_THREADS,
    write_workers: int = DEFAULT_WRITE_WORKERS,
    prefetch_batches: int = DEFAULT_PREFETCH_BATCHES,
    write_queue_size: int = DEFAULT_WRITE_QUEUE_SIZE,
    log_interval: int = DEFAULT_LOG_INTERVAL,
    resume: bool = DEFAULT_RESUME,
    detector: Detector | None = None,
    decode_executor: ThreadPoolExecutor | None = None,
    write_executor: ThreadPoolExecutor | None = None,
) -> dict[str, Any]:
    """通过有界读取/推理/写入流水线输出 crop 和 YOLO 标注。

    ``original`` 模式按检测结果顺序从 001 开始编号。
    ``transformed`` 模式读取原图模式生成的标注，IoU 达到阈值时继承原编号，
    否则从原图最大编号之后继续编号。

    ``detector``、``decode_executor`` 和 ``write_executor`` 可由调用方共享，
    从而避免多个目录反复加载模型和创建线程池。

    Returns:
        包含图片、检测框、crop、匹配结果、失败项和数值分布的统计字典。
    """
    input_path = _project_path(input_dir)
    output_path = _project_path(output_dir)
    if mode not in {MODE_ORIGINAL, MODE_TRANSFORMED}:
        raise ValueError(f"不支持的检测模式: {mode}")
    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError(f"iou_threshold 必须在 0 到 1 之间: {iou_threshold}")
    if not 0.0 <= detection_threshold <= 1.0:
        raise ValueError(
            f"detection_threshold 必须在 0 到 1 之间: {detection_threshold}"
        )
    if min_crop_short_side < 0:
        raise ValueError(
            f"min_crop_short_side 不能小于 0: {min_crop_short_side}"
        )
    if inference_batch_size < 1:
        raise ValueError(
            f"inference_batch_size 必须大于 0: {inference_batch_size}"
        )
    for parameter_name, parameter_value in (
        ("decode_workers", decode_workers),
        ("opencv_threads", opencv_threads),
        ("write_workers", write_workers),
        ("prefetch_batches", prefetch_batches),
        ("write_queue_size", write_queue_size),
        ("log_interval", log_interval),
    ):
        if parameter_value < 1:
            raise ValueError(f"{parameter_name} 必须大于 0: {parameter_value}")

    reference_output_path = None
    if mode == MODE_TRANSFORMED:
        if reference_output_dir is None:
            raise ValueError("transformed 模式必须指定 reference_output_dir")
        reference_output_path = _project_path(reference_output_dir)
        if not reference_output_path.is_dir():
            raise NotADirectoryError(
                f"原图输出文件夹不存在或不是文件夹: {reference_output_path}"
            )

    if not input_path.is_dir():
        raise NotADirectoryError(f"输入文件夹不存在或不是文件夹: {input_path}")
    if input_path == output_path:
        raise ValueError("输入文件夹和输出文件夹不能是同一个目录")
    if output_path.exists() and not output_path.is_dir():
        raise NotADirectoryError(f"输出路径已存在但不是文件夹: {output_path}")

    started_at = time.perf_counter()
    image_paths = _find_images(input_path)
    if not image_paths:
        raise ValueError(f"输入文件夹当前层没有 jpg/jpeg/png/bmp 图片: {input_path}")

    output_path.mkdir(parents=True, exist_ok=True)
    (output_path / LABELS_DIR_NAME).mkdir(parents=True, exist_ok=True)
    model_dir, device = _load_detector_settings()
    settings = _resume_settings(
        mode=mode,
        model_dir=model_dir,
        detection_threshold=detection_threshold,
        min_crop_short_side=min_crop_short_side,
        iou_threshold=iou_threshold,
    )
    manifest_path = output_path / RESUME_MANIFEST_NAME
    manifest_records, invalid_manifest_lines = _load_resume_manifest(manifest_path)
    if invalid_manifest_lines:
        print(
            f"[vehicle-crop] 警告：断点清单忽略了 {invalid_manifest_lines} 条无效记录",
            file=sys.stderr,
        )

    def reference_label_for(image_path: Path) -> Path | None:
        if mode == MODE_ORIGINAL:
            return None
        assert reference_output_path is not None
        return (
            reference_output_path
            / LABELS_DIR_NAME
            / f"{_original_stem(image_path.stem)}.txt"
        )

    run_stats = _new_run_stats()
    pending_image_paths = []
    for image_path in image_paths:
        record = manifest_records.get(image_path.name) if resume else None
        reference_label_path = reference_label_for(image_path)
        if (
            record is not None
            and _resume_record_is_valid(
                record,
                image_path,
                output_path,
                settings,
                reference_label_path,
            )
            and isinstance(record.get("stats"), dict)
        ):
            _merge_image_stats(run_stats, record["stats"], resumed=True)
        else:
            pending_image_paths.append(image_path)

    print(f"[vehicle-crop] 目录: {input_path}")
    print(
        f"[vehicle-crop] 图片 {len(image_paths)} 张，断点跳过 "
        f"{run_stats['skipped_existing_image_count']} 张，本次处理 "
        f"{len(pending_image_paths)} 张"
    )
    print(
        f"[vehicle-crop] 设备 {device}，batch {inference_batch_size}，"
        f"解码线程 {decode_workers}，OpenCV 线程 {opencv_threads}，"
        f"写入线程 {write_workers}"
    )
    print(
        f"[vehicle-crop] 检测阈值 {detection_threshold}，crop 最短边 > "
        f"{min_crop_short_side}，模式 {mode}"
    )

    cv2.setNumThreads(opencv_threads)
    if pending_image_paths and detector is None:
        print(f"[vehicle-crop] 加载模型: {model_dir}")
        paddle.enable_static()
        detector = Detector(
            str(model_dir),
            device=device,
            run_mode="paddle",
            batch_size=inference_batch_size,
        )
    if detector is not None:
        detector.batch_size = inference_batch_size

    with ExitStack() as stack:
        if decode_executor is None:
            decode_executor = stack.enter_context(
                ThreadPoolExecutor(
                    max_workers=decode_workers,
                    thread_name_prefix="vehicle-decode",
                )
            )
        if write_executor is None:
            write_executor = stack.enter_context(
                ThreadPoolExecutor(
                    max_workers=write_workers,
                    thread_name_prefix="vehicle-write",
                )
            )
        manifest_file = stack.enter_context(
            manifest_path.open("a", encoding="utf-8", buffering=1)
        )
        pending_outputs: deque[tuple[Future[dict[str, Any]], dict[str, Any]]] = (
            deque()
        )

        def finish_output_job(
            output_future: Future[dict[str, Any]],
            context: dict[str, Any],
        ) -> None:
            image_path = context["image_path"]
            image_stats = context["image_stats"]
            try:
                output_result = output_future.result()
            except Exception as exc:
                failed_crop_count = max(1, len(context["crop_jobs"]))
                run_stats["crop_write_failure_count"] += failed_crop_count
                run_stats["failure_count"] += failed_crop_count
                print(
                    f"[vehicle-crop] 异步写入失败: {image_path} ({exc})",
                    file=sys.stderr,
                )
                return

            written_crop_count = len(output_result["written_crop_names"])
            run_stats["crop_count"] += written_crop_count
            run_stats["newly_exported_crop_count"] += written_crop_count
            variant = image_stats.get("variant")
            if variant is not None:
                run_stats["variant_stats"][variant][
                    "exported_crop_count"
                ] += written_crop_count

            crop_errors = output_result["crop_errors"]
            label_error = output_result["label_error"]
            run_stats["crop_write_failure_count"] += len(crop_errors)
            run_stats["failure_count"] += len(crop_errors)
            if label_error is not None:
                run_stats["label_write_failure_count"] += 1
                run_stats["failure_count"] += 1
            if crop_errors:
                print(
                    f"[vehicle-crop] {image_path.name} 有 {len(crop_errors)} 个 "
                    f"crop 写入失败；首个错误: {crop_errors[0]}",
                    file=sys.stderr,
                )
            if label_error is not None:
                print(
                    f"[vehicle-crop] 标注写入失败: {label_error}",
                    file=sys.stderr,
                )
            if not output_result["success"]:
                return

            run_stats["label_file_count"] += 1
            completed_stats = dict(image_stats)
            for key in STAT_LIST_KEYS:
                completed_stats[key] = list(image_stats.get(key, []))
            completed_stats["crop_count"] = written_crop_count
            completed_stats["label_file_count"] = 1
            try:
                resume_record = _make_resume_record(
                    image_path,
                    output_result["written_crop_names"],
                    settings,
                    completed_stats,
                    context["reference_label_path"],
                )
                _append_resume_record(manifest_file, resume_record)
            except Exception as exc:
                run_stats["resume_manifest_failure_count"] += 1
                run_stats["failure_count"] += 1
                print(
                    f"[vehicle-crop] 断点记录写入失败: {image_path} ({exc})",
                    file=sys.stderr,
                )

        if pending_image_paths:
            assert detector is not None
            detection_records = _batched_detection_records(
                detector,
                pending_image_paths,
                inference_batch_size,
                detection_threshold,
                decode_executor,
                prefetch_batches,
            )
            for image_index, detection_record in enumerate(
                detection_records, start=1
            ):
                (
                    image_path,
                    image_rgb,
                    raw_detection_result,
                    detection_result,
                    detection_error,
                ) = detection_record
                variant = (
                    _transformation_variant(image_path.stem)
                    if mode == MODE_TRANSFORMED
                    else None
                )
                image_stats: dict[str, Any] = {
                    key: 0 for key in STAT_COUNTER_KEYS
                }
                image_stats.update({key: [] for key in STAT_LIST_KEYS})
                image_stats["variant"] = variant

                if (
                    image_index == 1
                    or image_index % log_interval == 0
                    or image_index == len(pending_image_paths)
                ):
                    progress_seconds = time.perf_counter() - started_at
                    print(
                        f"[vehicle-crop] 进度 {image_index}/"
                        f"{len(pending_image_paths)}，耗时 {progress_seconds:.1f}s，"
                        f"当前 {image_path.name}"
                    )

                if detection_error is not None:
                    image_stats["processing_failure_count"] = 1
                    image_stats["failure_count"] = 1
                    _merge_image_stats(run_stats, image_stats)
                    print(
                        f"[vehicle-crop] 处理失败: {image_path} "
                        f"({detection_error})",
                        file=sys.stderr,
                    )
                    continue

                assert image_rgb is not None
                assert raw_detection_result is not None
                assert detection_result is not None
                raw_boxes = raw_detection_result["boxes"]
                detected_boxes = detection_result["boxes"]
                image_stats["processed_image_count"] = 1
                image_stats["raw_detection_count"] = len(raw_boxes)
                image_stats["threshold_detection_count"] = len(detected_boxes)
                image_stats["confidence_values"] = [
                    float(box[1]) for box in detected_boxes
                ]
                image_stats["no_detection_image_count"] = int(
                    len(detected_boxes) == 0
                )

                image_height, image_width = image_rgb.shape[:2]
                detected_items = []
                for box in detected_boxes:
                    vehicle_crop, crop_box, _ = expand_crop(
                        image_rgb, box, expand_ratio=EXPAND_RATIO
                    )
                    if (
                        vehicle_crop is None
                        or vehicle_crop.size == 0
                        or crop_box is None
                    ):
                        image_stats["invalid_crop_count"] += 1
                        image_stats["failure_count"] += 1
                        continue
                    crop_height, crop_width = vehicle_crop.shape[:2]
                    crop_short_side = min(crop_width, crop_height)
                    if crop_short_side <= min_crop_short_side:
                        image_stats["too_small_crop_count"] += 1
                        continue
                    detected_items.append((box, vehicle_crop, crop_box))
                    image_stats["crop_width_values"].append(crop_width)
                    image_stats["crop_height_values"].append(crop_height)
                    image_stats["crop_short_side_values"].append(crop_short_side)

                image_stats["eligible_crop_count"] = len(detected_items)
                image_stats["no_eligible_crop_image_count"] = int(
                    not detected_items
                )
                reference_label_path = reference_label_for(image_path)
                if mode == MODE_ORIGINAL:
                    vehicle_numbers = list(range(1, len(detected_items) + 1))
                    matched_ious: list[float | None] = [None] * len(detected_items)
                else:
                    assert reference_label_path is not None
                    try:
                        reference_boxes = _load_reference_boxes(
                            reference_label_path
                        )
                    except Exception as exc:
                        image_stats["reference_label_failure_count"] = 1
                        image_stats["failure_count"] += 1
                        _merge_image_stats(run_stats, image_stats)
                        print(
                            f"[vehicle-crop] 无法读取基准标注，跳过图片: "
                            f"{image_path.name} ({exc})",
                            file=sys.stderr,
                        )
                        continue
                    normalized_detected_boxes = [
                        _normalize_box(crop_box, image_width, image_height)
                        for _, _, crop_box in detected_items
                    ]
                    vehicle_numbers, matched_ious = _match_vehicle_numbers(
                        normalized_detected_boxes,
                        reference_boxes,
                        iou_threshold,
                    )
                    image_matched_count = sum(
                        iou is not None for iou in matched_ious
                    )
                    image_stats["expected_reference_crop_count"] = len(
                        reference_boxes
                    )
                    image_stats["matched_crop_count"] = image_matched_count
                    image_stats["missing_crop_count"] = (
                        len(reference_boxes) - image_matched_count
                    )
                    image_stats["new_crop_count"] = (
                        len(matched_ious) - image_matched_count
                    )
                    image_stats["matched_iou_values"] = [
                        iou for iou in matched_ious if iou is not None
                    ]

                _merge_image_stats(run_stats, image_stats)
                crop_jobs = []
                yolo_entries = []
                for vehicle_number, (box, vehicle_crop, crop_box) in sorted(
                    zip(vehicle_numbers, detected_items), key=lambda item: item[0]
                ):
                    class_id = int(box[0])
                    yolo_entries.append(
                        (
                            vehicle_number,
                            _box_to_yolo_line(
                                class_id, crop_box, image_width, image_height
                            ),
                        )
                    )
                    crop_name = (
                        f"{image_path.stem}_vehicle{vehicle_number:03d}"
                        f"{image_path.suffix}"
                    )
                    # expand_crop 返回原图视图。异步写盘前复制，避免一个小 crop
                    # 令整张 4K 原图在队列中长期无法释放。
                    crop_jobs.append(
                        (output_path / crop_name, vehicle_crop.copy())
                    )

                label_path = (
                    output_path / LABELS_DIR_NAME / f"{image_path.stem}.txt"
                )
                output_future = write_executor.submit(
                    _write_image_outputs,
                    crop_jobs,
                    label_path,
                    [
                        line
                        for _, line in sorted(
                            yolo_entries, key=lambda item: item[0]
                        )
                    ],
                )
                pending_outputs.append(
                    (
                        output_future,
                        {
                            "image_path": image_path,
                            "image_stats": image_stats,
                            "reference_label_path": reference_label_path,
                            "crop_jobs": crop_jobs,
                        },
                    )
                )
                while len(pending_outputs) >= write_queue_size:
                    finish_output_job(*pending_outputs.popleft())

        while pending_outputs:
            finish_output_job(*pending_outputs.popleft())

    elapsed_seconds = time.perf_counter() - started_at
    summary: dict[str, Any] = {
        "folder_name": input_path.name,
        "mode": mode,
        "input_dir": str(input_path),
        "output_dir": str(output_path),
        "model_dir": str(model_dir),
        "device": device,
        "batch_size": inference_batch_size,
        "detection_threshold": detection_threshold,
        "iou_threshold": iou_threshold,
        "min_crop_short_side": min_crop_short_side,
        "expand_ratio": EXPAND_RATIO,
        "decode_workers": decode_workers,
        "opencv_threads": opencv_threads,
        "write_workers": write_workers,
        "prefetch_batches": prefetch_batches,
        "write_queue_size": write_queue_size,
        "log_interval": log_interval,
        "resume": resume,
        "resume_manifest": str(manifest_path),
        "image_count": len(image_paths),
        **run_stats,
        "below_threshold_detection_count": max(
            0,
            run_stats["raw_detection_count"]
            - run_stats["threshold_detection_count"],
        ),
        "elapsed_seconds": elapsed_seconds,
    }
    print(
        "[vehicle-crop] 完成："
        f"图片 {summary['image_count']} 张，"
        f"断点跳过 {summary['skipped_existing_image_count']} 张，"
        f"本次新导出 {summary['newly_exported_crop_count']} 个 crop，"
        f"可用 crop {summary['crop_count']} 个，"
        f"失败 {summary['failure_count']} 项，"
        f"耗时 {summary['elapsed_seconds']:.2f} 秒"
    )
    return summary


if __name__ == "__main__":
    # 可在这里直接调整模型检测阈值。
    detection_threshold = 0.8
    # 仅导出最短边严格大于该值的 crop，单位为像素。
    min_crop_short_side = 400
    # 当前 4090 D + 4K 数据实测 batch 8/16 最快，继续增大反而会降速。
    inference_batch_size = 8
    # 14900K 建议 12；可尝试 16，若与其他任务争抢 CPU 则降到 8。
    decode_workers = 16
    # 与解码线程配合使用；实测 8 能兼顾 JPEG 解码和模型 Resize。
    opencv_threads = 8
    # crop 编码/写盘线程。相同物理磁盘上不建议设置得过大。
    write_workers = 4
    # GPU 推理当前批次时，后台提前解码的批次数。
    prefetch_batches = 3
    # 限制异步写入积压，防止 crop 数组无限占用内存。
    write_queue_size = 96
    # 每处理多少张打印一次；错误仍会立即打印。
    log_interval = 100
    # 校验断点清单、输入和输出，完整图片直接跳过。
    resume = True
    # 汇总报告默认生成在 crop_root 下。
    report_name = DEFAULT_REPORT_NAME

    # 先处理原图并生成基准标注，再处理各变换目录。
    dataset_root = Path(r"C:\Users\imnew\projects\databases\llcom-reid-20260805")
    crop_root = dataset_root / "vehicle-crop"
    original_folder = "front_view"
    transformed_folders = ["p0_tone", "p2_night", "p3_rain", "p4_fog", "p5_degrade"]

    model_dir, device = _load_detector_settings()
    cv2.setNumThreads(opencv_threads)
    paddle.enable_static()
    print(f"[vehicle-crop] 仅加载一次共享模型: {model_dir}")
    shared_detector = Detector(
        str(model_dir),
        device=device,
        run_mode="paddle",
        batch_size=inference_batch_size,
    )

    common_options = {
        "detection_threshold": detection_threshold,
        "min_crop_short_side": min_crop_short_side,
        "inference_batch_size": inference_batch_size,
        "decode_workers": decode_workers,
        "opencv_threads": opencv_threads,
        "write_workers": write_workers,
        "prefetch_batches": prefetch_batches,
        "write_queue_size": write_queue_size,
        "log_interval": log_interval,
        "resume": resume,
        "detector": shared_detector,
    }
    summaries = []
    original_output_dir = crop_root / original_folder
    with (
        ThreadPoolExecutor(
            max_workers=decode_workers,
            thread_name_prefix="vehicle-decode",
        ) as shared_decode_executor,
        ThreadPoolExecutor(
            max_workers=write_workers,
            thread_name_prefix="vehicle-write",
        ) as shared_write_executor,
    ):
        common_options["decode_executor"] = shared_decode_executor
        common_options["write_executor"] = shared_write_executor
        summaries.append(
            crop_vehicles(
                input_dir=dataset_root / original_folder,
                output_dir=original_output_dir,
                mode=MODE_ORIGINAL,
                **common_options,
            )
        )
        for folder in transformed_folders:
            summaries.append(
                crop_vehicles(
                    input_dir=dataset_root / folder,
                    output_dir=crop_root / folder,
                    mode=MODE_TRANSFORMED,
                    reference_output_dir=original_output_dir,
                    iou_threshold=DEFAULT_IOU_THRESHOLD,
                    **common_options,
                )
            )

    report_path = write_markdown_report(
        crop_root / report_name,
        summaries,
        parameters={
            "数据集根目录": dataset_root,
            "crop 输出根目录": crop_root,
            "模型配置": CONFIG,
            "模型目录": summaries[0]["model_dir"],
            "设备": summaries[0]["device"],
            "推理 batch size": inference_batch_size,
            "JPEG 解码线程": decode_workers,
            "OpenCV 内部线程": opencv_threads,
            "crop 写入线程": write_workers,
            "预取批次数": prefetch_batches,
            "最大待写图片任务": write_queue_size,
            "进度日志间隔（图片）": log_interval,
            "断点续跑": resume,
            "断点清单文件名": RESUME_MANIFEST_NAME,
            "模型检测置信度阈值": detection_threshold,
            "crop 最短边阈值（严格大于）": min_crop_short_side,
            "变换图编号匹配 IoU 阈值": DEFAULT_IOU_THRESHOLD,
            "crop 外扩比例": EXPAND_RATIO,
            "原图目录": original_folder,
            "变换图目录": ", ".join(transformed_folders),
            "支持的图片格式": ", ".join(sorted(SUPPORTED_IMAGE_SUFFIXES)),
            "YOLO 标注子目录": LABELS_DIR_NAME,
            "YOLO 格式": "class x_center y_center width height",
            "编号匹配方式": "归一化外扩框的一对一最大 IoU 匹配",
        },
    )
    print(f"[vehicle-crop] 汇总报告已保存: {report_path}")
