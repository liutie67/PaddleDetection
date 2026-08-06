"""批量检测图片中的车辆，输出车辆 crop 和对应的 YOLO 标注。

本脚本不接收命令行参数。请直接修改文件末尾 ``__main__`` 示例中的
数据集路径和文件夹列表，然后运行本文件。
"""

from __future__ import annotations

import os
import sys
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
LABELS_DIR_NAME = "labels"


def _project_path(value: str | os.PathLike[str]) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _load_detector_settings() -> tuple[Path, str, int]:
    """读取 testbench.py 指向的 PP-Vehicle 检测配置。"""
    config_path = _project_path(CONFIG)
    if not config_path.is_file():
        raise FileNotFoundError(f"PP-Vehicle 配置文件不存在: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    try:
        det_config = config["DET"]
        model_dir = _project_path(det_config["model_dir"])
        batch_size = int(det_config["batch_size"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"PP-Vehicle 检测配置不完整: {config_path}") from exc

    if not model_dir.is_dir():
        raise FileNotFoundError(f"本地车辆检测模型不存在: {model_dir}")
    if batch_size < 1:
        raise ValueError(f"DET.batch_size 必须大于 0，当前值: {batch_size}")

    device = DEVICE.upper()
    if device not in {"CPU", "GPU", "XPU", "NPU", "GCU"}:
        raise ValueError(f"testbench.py 中的 DEVICE 不受支持: {DEVICE}")
    return model_dir, device, batch_size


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
) -> list[int]:
    """按一对一最大 IoU 匹配基准编号，未匹配框从基准编号之后继续编号。"""
    candidates = []
    for detected_index, detected_box in enumerate(detected_boxes):
        for vehicle_number, _, reference_box in reference_boxes:
            iou = _intersection_over_union(detected_box, reference_box)
            if iou >= iou_threshold:
                candidates.append((iou, detected_index, vehicle_number))

    assigned: dict[int, int] = {}
    used_reference_numbers: set[int] = set()
    for _, detected_index, vehicle_number in sorted(
        candidates, key=lambda item: (-item[0], item[1], item[2])
    ):
        if detected_index in assigned or vehicle_number in used_reference_numbers:
            continue
        assigned[detected_index] = vehicle_number
        used_reference_numbers.add(vehicle_number)

    next_vehicle_number = max(
        (vehicle_number for vehicle_number, _, _ in reference_boxes), default=0
    ) + 1
    result = []
    for detected_index in range(len(detected_boxes)):
        if detected_index not in assigned:
            assigned[detected_index] = next_vehicle_number
            next_vehicle_number += 1
        result.append(assigned[detected_index])
    return result


def _original_stem(transformed_stem: str) -> str:
    """从 ``原图stem__变换名__v001`` 中取出原图 stem。"""
    return transformed_stem.split("__", maxsplit=1)[0]


def crop_vehicles(
    input_dir: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    *,
    mode: str = MODE_ORIGINAL,
    reference_output_dir: str | os.PathLike[str] | None = None,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
    detection_threshold: float = DEFAULT_DETECTION_THRESHOLD,
    min_crop_short_side: int = DEFAULT_MIN_CROP_SHORT_SIDE,
) -> dict[str, int]:
    """检测当前层图片，输出外扩 crop 和源图坐标系下的 YOLO 标注。

    ``original`` 模式按检测结果顺序从 001 开始编号。
    ``transformed`` 模式读取原图模式生成的标注，IoU 达到阈值时继承原编号，
    否则从原图最大编号之后继续编号。

    Returns:
        包含 ``image_count``、``crop_count`` 和 ``failure_count`` 的统计字典。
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
    model_dir, device, batch_size = _load_detector_settings()

    print(f"[vehicle-crop] 找到 {len(image_paths)} 张图片")
    print(f"[vehicle-crop] 加载模型: {model_dir}")
    print(f"[vehicle-crop] 设备: {device}，检测阈值: {detection_threshold}")
    print(f"[vehicle-crop] crop 最短边必须大于: {min_crop_short_side} 像素")
    print(f"[vehicle-crop] 模式: {mode}")
    if mode == MODE_TRANSFORMED:
        print(f"[vehicle-crop] 编号匹配 IoU 阈值: {iou_threshold:.0%}")

    paddle.enable_static()
    detector = Detector(
        str(model_dir),
        device=device,
        run_mode="paddle",
        batch_size=batch_size,
    )

    crop_count = 0
    failure_count = 0
    for image_index, image_path in enumerate(image_paths, start=1):
        print(
            f"[vehicle-crop] ({image_index}/{len(image_paths)}) "
            f"处理 {image_path.name}"
        )
        try:
            image_rgb = _read_image_rgb(image_path)
            detection_result = detector.predict_image([image_rgb], visual=False)
            detection_result = detector.filter_box(
                detection_result, detection_threshold
            )
        except Exception as exc:
            failure_count += 1
            print(f"[vehicle-crop] 失败: {image_path} ({exc})", file=sys.stderr)
            continue

        image_height, image_width = image_rgb.shape[:2]
        detected_items = []
        for box in detection_result["boxes"]:
            vehicle_crop, crop_box, _ = expand_crop(
                image_rgb, box, expand_ratio=EXPAND_RATIO
            )
            if vehicle_crop is None or vehicle_crop.size == 0 or crop_box is None:
                failure_count += 1
                print(
                    f"[vehicle-crop] 跳过无效检测框: {image_path.name} {box.tolist()}",
                    file=sys.stderr,
                )
                continue
            crop_height, crop_width = vehicle_crop.shape[:2]
            crop_short_side = min(crop_width, crop_height)
            if crop_short_side <= min_crop_short_side:
                print(
                    f"[vehicle-crop] 跳过过小 crop: {image_path.name} "
                    f"{crop_width}x{crop_height}，最短边需大于 "
                    f"{min_crop_short_side}"
                )
                continue
            detected_items.append((box, vehicle_crop, crop_box))

        if mode == MODE_ORIGINAL:
            vehicle_numbers = list(range(1, len(detected_items) + 1))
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
                print(
                    f"[vehicle-crop] 无法读取基准标注，跳过图片: {image_path.name} ({exc})",
                    file=sys.stderr,
                )
                continue
            normalized_detected_boxes = [
                _normalize_box(crop_box, image_width, image_height)
                for _, _, crop_box in detected_items
            ]
            vehicle_numbers = _match_vehicle_numbers(
                normalized_detected_boxes, reference_boxes, iou_threshold
            )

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
                f"{image_path.stem}_vehicle{vehicle_number:03d}{image_path.suffix}"
            )
            crop_path = output_path / crop_name
            try:
                _write_image_rgb(crop_path, vehicle_crop)
            except Exception as exc:
                failure_count += 1
                print(f"[vehicle-crop] 保存失败: {crop_path} ({exc})", file=sys.stderr)
                continue

            crop_count += 1
            print(f"[vehicle-crop] 已保存: {crop_path}")

        label_path = output_path / LABELS_DIR_NAME / f"{image_path.stem}.txt"
        try:
            _write_yolo_labels(
                label_path,
                [line for _, line in sorted(yolo_entries, key=lambda item: item[0])],
            )
            print(f"[vehicle-crop] 已保存标注: {label_path}")
        except Exception as exc:
            failure_count += 1
            print(f"[vehicle-crop] 标注保存失败: {label_path} ({exc})", file=sys.stderr)

    summary = {
        "image_count": len(image_paths),
        "crop_count": crop_count,
        "failure_count": failure_count,
    }
    print(
        "[vehicle-crop] 完成："
        f"图片 {summary['image_count']} 张，"
        f"车辆 crop {summary['crop_count']} 张，"
        f"失败 {summary['failure_count']} 项"
    )
    return summary


if __name__ == "__main__":
    # 可在这里直接调整模型检测阈值。
    detection_threshold = 0.8
    # 仅导出最短边严格大于该值的 crop，单位为像素。
    min_crop_short_side = 400

    # 先处理原图并生成基准标注，再处理各变换目录。
    dataset_root = Path(r"C:\Users\imnew\projects\databases\llcom-reid-20260806")
    crop_root = dataset_root / "vehicle-crop"
    original_folder = "front_view"
    transformed_folders = ["p0_tone", "p2_night", "p3_rain", "p4_fog", "p5_degrade"]

    original_output_dir = crop_root / original_folder
    crop_vehicles(
        input_dir=dataset_root / original_folder,
        output_dir=original_output_dir,
        mode=MODE_ORIGINAL,
        detection_threshold=detection_threshold,
        min_crop_short_side=min_crop_short_side,
    )

    for folder in transformed_folders:
        crop_vehicles(
            input_dir=dataset_root / folder,
            output_dir=crop_root / folder,
            mode=MODE_TRANSFORMED,
            reference_output_dir=original_output_dir,
            iou_threshold=DEFAULT_IOU_THRESHOLD,
            detection_threshold=detection_threshold,
            min_crop_short_side=min_crop_short_side,
        )
