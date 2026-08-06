"""批量检测图片中的车辆，输出车辆 crop 和对应的 YOLO 标注。

本脚本不接收命令行参数。请直接修改文件末尾 ``__main__`` 示例中的
数据集路径和文件夹列表，然后运行本文件。
"""

from __future__ import annotations

import os
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any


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
DEFAULT_INFERENCE_BATCH_SIZE = 8
LABELS_DIR_NAME = "labels"
DEFAULT_REPORT_NAME = "vehicle_crop_summary.md"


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
):
    """分批读取和推理，并按原输入顺序返回逐图检测结果。"""
    batch_count = (len(image_paths) + batch_size - 1) // batch_size
    for batch_index, batch_start in enumerate(
        range(0, len(image_paths), batch_size), start=1
    ):
        batch_paths = image_paths[batch_start:batch_start + batch_size]
        print(
            f"[vehicle-crop] 推理批次 {batch_index}/{batch_count}，"
            f"图片 {len(batch_paths)} 张"
        )

        images_by_position: dict[int, np.ndarray] = {}
        read_errors: dict[int, Exception] = {}
        inference_images = []
        for position, image_path in enumerate(batch_paths):
            try:
                image_rgb = _read_image_rgb(image_path)
            except Exception as exc:
                read_errors[position] = exc
                continue
            images_by_position[position] = image_rgb
            inference_images.append(image_rgb)

        raw_results = []
        filtered_results = []
        inference_error = None
        if inference_images:
            try:
                batch_result = detector.predict_image(
                    inference_images, visual=False
                )
                raw_results = _split_detection_result(batch_result)
                filtered_batch_result = detector.filter_box(
                    batch_result, detection_threshold
                )
                filtered_results = _split_detection_result(filtered_batch_result)
                if len(raw_results) != len(inference_images):
                    raise ValueError(
                        "检测结果图片数与输入批次图片数不一致: "
                        f"{len(raw_results)} != {len(inference_images)}"
                    )
            except Exception as exc:
                inference_error = exc

        result_index = 0
        for position, image_path in enumerate(batch_paths):
            if position in read_errors:
                yield image_path, None, None, None, read_errors[position]
                continue
            image_rgb = images_by_position[position]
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


def _load_reference_boxes(
    label_path: Path,
) -> list[tuple[int, int, tuple[float, float, float, float]]]:
    """读取基准 YOLO 标注，行号即 vehicle 编号。"""
    if not label_path.is_file():
        raise FileNotFoundError(f"找不到原图基准标注: {label_path}")

    reference_boxes = []
    for vehicle_number, line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        class_id, box = _yolo_line_to_box(line)
        reference_boxes.append((vehicle_number, class_id, box))
    return reference_boxes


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
            f"- 阈值过滤前检测框：**{raw_detection_count}**",
            f"- 达到置信度阈值的检测框：**{threshold_detection_count}** "
            f"（保留率 {_percentage(threshold_detection_count, raw_detection_count)}）",
            f"- 因 crop 最短边不足而过滤：**{total('too_small_crop_count')}**",
            f"- 成功导出的 crop：**{exported_crop_count}**",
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
                summary["raw_detection_count"],
                summary["threshold_detection_count"],
                summary["too_small_crop_count"],
                summary["eligible_crop_count"],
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
                "原始框",
                "阈值后框",
                "尺寸过滤",
                "合格 crop",
                "导出 crop",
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
) -> dict[str, Any]:
    """检测当前层图片，输出外扩 crop 和源图坐标系下的 YOLO 标注。

    ``original`` 模式按检测结果顺序从 001 开始编号。
    ``transformed`` 模式读取原图模式生成的标注，IoU 达到阈值时继承原编号，
    否则从原图最大编号之后继续编号。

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

    image_paths = _find_images(input_path)
    if not image_paths:
        raise ValueError(f"输入文件夹当前层没有 jpg/jpeg/png/bmp 图片: {input_path}")

    output_path.mkdir(parents=True, exist_ok=True)
    model_dir, device = _load_detector_settings()

    print(f"[vehicle-crop] 找到 {len(image_paths)} 张图片")
    print(f"[vehicle-crop] 加载模型: {model_dir}")
    print(f"[vehicle-crop] 设备: {device}，检测阈值: {detection_threshold}")
    print(f"[vehicle-crop] 推理 batch size: {inference_batch_size}")
    print(f"[vehicle-crop] crop 最短边必须大于: {min_crop_short_side} 像素")
    print(f"[vehicle-crop] 模式: {mode}")
    if mode == MODE_TRANSFORMED:
        print(f"[vehicle-crop] 编号匹配 IoU 阈值: {iou_threshold:.0%}")

    paddle.enable_static()
    detector = Detector(
        str(model_dir),
        device=device,
        run_mode="paddle",
        batch_size=inference_batch_size,
    )

    started_at = time.perf_counter()
    crop_count = 0
    failure_count = 0
    processed_image_count = 0
    processing_failure_count = 0
    raw_detection_count = 0
    threshold_detection_count = 0
    invalid_crop_count = 0
    too_small_crop_count = 0
    eligible_crop_count = 0
    no_detection_image_count = 0
    no_eligible_crop_image_count = 0
    crop_write_failure_count = 0
    label_file_count = 0
    label_write_failure_count = 0
    reference_label_failure_count = 0
    expected_reference_crop_count = 0
    matched_crop_count = 0
    missing_crop_count = 0
    new_crop_count = 0
    confidence_values: list[float] = []
    crop_width_values: list[int] = []
    crop_height_values: list[int] = []
    crop_short_side_values: list[int] = []
    matched_iou_values: list[float] = []
    variant_stats: dict[str, dict[str, int]] = {}
    detection_records = _batched_detection_records(
        detector,
        image_paths,
        inference_batch_size,
        detection_threshold,
    )
    for image_index, detection_record in enumerate(detection_records, start=1):
        (
            image_path,
            image_rgb,
            raw_detection_result,
            detection_result,
            detection_error,
        ) = detection_record
        variant_record = None
        if mode == MODE_TRANSFORMED:
            variant = _transformation_variant(image_path.stem)
            variant_record = variant_stats.setdefault(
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
        print(
            f"[vehicle-crop] ({image_index}/{len(image_paths)}) "
            f"处理 {image_path.name}"
        )
        if detection_error is not None:
            failure_count += 1
            processing_failure_count += 1
            print(
                f"[vehicle-crop] 失败: {image_path} ({detection_error})",
                file=sys.stderr,
            )
            continue

        assert image_rgb is not None
        assert raw_detection_result is not None
        assert detection_result is not None
        raw_detection_count += len(raw_detection_result["boxes"])
        processed_image_count += 1
        threshold_detection_count += len(detection_result["boxes"])
        confidence_values.extend(
            float(box[1]) for box in detection_result["boxes"]
        )
        if len(detection_result["boxes"]) == 0:
            no_detection_image_count += 1

        image_height, image_width = image_rgb.shape[:2]
        detected_items = []
        for box in detection_result["boxes"]:
            vehicle_crop, crop_box, _ = expand_crop(
                image_rgb, box, expand_ratio=EXPAND_RATIO
            )
            if vehicle_crop is None or vehicle_crop.size == 0 or crop_box is None:
                failure_count += 1
                invalid_crop_count += 1
                print(
                    f"[vehicle-crop] 跳过无效检测框: {image_path.name} {box.tolist()}",
                    file=sys.stderr,
                )
                continue
            crop_height, crop_width = vehicle_crop.shape[:2]
            crop_short_side = min(crop_width, crop_height)
            if crop_short_side <= min_crop_short_side:
                too_small_crop_count += 1
                print(
                    f"[vehicle-crop] 跳过过小 crop: {image_path.name} "
                    f"{crop_width}x{crop_height}，最短边需大于 "
                    f"{min_crop_short_side}"
                )
                continue
            detected_items.append((box, vehicle_crop, crop_box))
            crop_width_values.append(crop_width)
            crop_height_values.append(crop_height)
            crop_short_side_values.append(crop_short_side)

        eligible_crop_count += len(detected_items)
        if variant_record is not None:
            variant_record["eligible_crop_count"] += len(detected_items)
        if not detected_items:
            no_eligible_crop_image_count += 1

        if mode == MODE_ORIGINAL:
            vehicle_numbers = list(range(1, len(detected_items) + 1))
            matched_ious: list[float | None] = [None] * len(detected_items)
        else:
            assert reference_output_path is not None
            reference_label_path = (
                reference_output_path
                / LABELS_DIR_NAME
                / f"{_original_stem(image_path.stem)}.txt"
            )
            try:
                reference_boxes = _load_reference_boxes(reference_label_path)
            except Exception as exc:
                failure_count += 1
                reference_label_failure_count += 1
                print(
                    f"[vehicle-crop] 无法读取基准标注，跳过图片: {image_path.name} ({exc})",
                    file=sys.stderr,
                )
                continue
            normalized_detected_boxes = [
                _normalize_box(crop_box, image_width, image_height)
                for _, _, crop_box in detected_items
            ]
            vehicle_numbers, matched_ious = _match_vehicle_numbers(
                normalized_detected_boxes, reference_boxes, iou_threshold
            )
            image_matched_count = sum(iou is not None for iou in matched_ious)
            image_new_count = len(matched_ious) - image_matched_count
            image_expected_count = len(reference_boxes)
            image_missing_count = image_expected_count - image_matched_count
            expected_reference_crop_count += image_expected_count
            matched_crop_count += image_matched_count
            new_crop_count += image_new_count
            missing_crop_count += image_missing_count
            matched_iou_values.extend(
                iou for iou in matched_ious if iou is not None
            )
            assert variant_record is not None
            variant_record["expected_reference_crop_count"] += image_expected_count
            variant_record["matched_crop_count"] += image_matched_count
            variant_record["missing_crop_count"] += image_missing_count
            variant_record["new_crop_count"] += image_new_count

        yolo_entries = []
        exported_for_image = 0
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
                f"{image_path.stem}_vehicle{vehicle_number:03d}{image_path.suffix}"
            )
            crop_path = output_path / crop_name
            try:
                _write_image_rgb(crop_path, vehicle_crop)
            except Exception as exc:
                failure_count += 1
                crop_write_failure_count += 1
                print(f"[vehicle-crop] 保存失败: {crop_path} ({exc})", file=sys.stderr)
                continue

            crop_count += 1
            exported_for_image += 1
            print(f"[vehicle-crop] 已保存: {crop_path}")

        if variant_record is not None:
            variant_record["exported_crop_count"] += exported_for_image

        label_path = output_path / LABELS_DIR_NAME / f"{image_path.stem}.txt"
        try:
            _write_yolo_labels(
                label_path,
                [line for _, line in sorted(yolo_entries, key=lambda item: item[0])],
            )
            label_file_count += 1
            print(f"[vehicle-crop] 已保存标注: {label_path}")
        except Exception as exc:
            failure_count += 1
            label_write_failure_count += 1
            print(f"[vehicle-crop] 标注保存失败: {label_path} ({exc})", file=sys.stderr)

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
        "image_count": len(image_paths),
        "processed_image_count": processed_image_count,
        "processing_failure_count": processing_failure_count,
        "raw_detection_count": raw_detection_count,
        "threshold_detection_count": threshold_detection_count,
        "below_threshold_detection_count": max(
            0, raw_detection_count - threshold_detection_count
        ),
        "invalid_crop_count": invalid_crop_count,
        "too_small_crop_count": too_small_crop_count,
        "eligible_crop_count": eligible_crop_count,
        "no_detection_image_count": no_detection_image_count,
        "no_eligible_crop_image_count": no_eligible_crop_image_count,
        "crop_count": crop_count,
        "crop_write_failure_count": crop_write_failure_count,
        "label_file_count": label_file_count,
        "label_write_failure_count": label_write_failure_count,
        "reference_label_failure_count": reference_label_failure_count,
        "expected_reference_crop_count": expected_reference_crop_count,
        "matched_crop_count": matched_crop_count,
        "missing_crop_count": missing_crop_count,
        "new_crop_count": new_crop_count,
        "failure_count": failure_count,
        "confidence_values": confidence_values,
        "crop_width_values": crop_width_values,
        "crop_height_values": crop_height_values,
        "crop_short_side_values": crop_short_side_values,
        "matched_iou_values": matched_iou_values,
        "variant_stats": variant_stats,
        "elapsed_seconds": elapsed_seconds,
    }
    print(
        "[vehicle-crop] 完成："
        f"图片 {summary['image_count']} 张，"
        f"车辆 crop {summary['crop_count']} 张，"
        f"失败 {summary['failure_count']} 项，"
        f"耗时 {summary['elapsed_seconds']:.2f} 秒"
    )
    return summary


if __name__ == "__main__":
    # 可在这里直接调整模型检测阈值。
    detection_threshold = 0.8
    # 仅导出最短边严格大于该值的 crop，单位为像素。
    min_crop_short_side = 400
    # RTX 4090 D（24GB）建议从 8 开始，可按显存和吞吐尝试 16。
    inference_batch_size = 32
    # 汇总报告默认生成在 crop_root 下。
    report_name = DEFAULT_REPORT_NAME

    # 先处理原图并生成基准标注，再处理各变换目录。
    dataset_root = Path(r"C:\Users\imnew\projects\databases\llcom-reid-20260806")
    crop_root = dataset_root / "vehicle-crop"
    original_folder = "front_view"
    transformed_folders = ["p0_tone", "p2_night", "p3_rain", "p4_fog", "p5_degrade"]

    summaries = []
    original_output_dir = crop_root / original_folder
    summaries.append(
        crop_vehicles(
            input_dir=dataset_root / original_folder,
            output_dir=original_output_dir,
            mode=MODE_ORIGINAL,
            detection_threshold=detection_threshold,
            min_crop_short_side=min_crop_short_side,
            inference_batch_size=inference_batch_size,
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
                detection_threshold=detection_threshold,
                min_crop_short_side=min_crop_short_side,
                inference_batch_size=inference_batch_size,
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
