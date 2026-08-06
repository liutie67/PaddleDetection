"""批量检测图片中的车辆并输出车辆 crop。

本脚本不接收命令行参数。请直接修改文件末尾 ``__main__`` 示例中的
``input_dir`` 和 ``output_dir``，然后运行本文件。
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


def _project_path(value: str | os.PathLike[str]) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _load_detector_settings() -> tuple[Path, str, int, float]:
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
        threshold = float(config["crop_thresh"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"PP-Vehicle 检测配置不完整: {config_path}") from exc

    if not model_dir.is_dir():
        raise FileNotFoundError(f"本地车辆检测模型不存在: {model_dir}")
    if batch_size < 1:
        raise ValueError(f"DET.batch_size 必须大于 0，当前值: {batch_size}")

    device = DEVICE.upper()
    if device not in {"CPU", "GPU", "XPU", "NPU", "GCU"}:
        raise ValueError(f"testbench.py 中的 DEVICE 不受支持: {DEVICE}")
    return model_dir, device, batch_size, threshold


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


def crop_vehicles(
    input_dir: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
) -> dict[str, int]:
    """检测输入目录当前层的所有图片，并输出外扩后的车辆 crop。

    Returns:
        包含 ``image_count``、``crop_count`` 和 ``failure_count`` 的统计字典。
    """
    input_path = _project_path(input_dir)
    output_path = _project_path(output_dir)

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
    model_dir, device, batch_size, threshold = _load_detector_settings()

    print(f"[vehicle-crop] 找到 {len(image_paths)} 张图片")
    print(f"[vehicle-crop] 加载模型: {model_dir}")
    print(f"[vehicle-crop] 设备: {device}，检测阈值: {threshold}")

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
            detection_result = detector.filter_box(detection_result, threshold)
        except Exception as exc:
            failure_count += 1
            print(f"[vehicle-crop] 失败: {image_path} ({exc})", file=sys.stderr)
            continue

        boxes = detection_result["boxes"]
        if len(boxes) == 0:
            continue

        # PaddleDetection 的检测框格式为 [类别 ID, 置信度, xmin, ymin, xmax, ymax]。
        # 每张图片只裁剪置信度最高的一个检测框。
        box = max(boxes, key=lambda candidate: float(candidate[1]))
        vehicle_crop, _, _ = expand_crop(
            image_rgb, box, expand_ratio=EXPAND_RATIO
        )
        if vehicle_crop is None or vehicle_crop.size == 0:
            failure_count += 1
            print(
                f"[vehicle-crop] 跳过无效检测框: {image_path.name} {box.tolist()}",
                file=sys.stderr,
            )
            continue

        crop_name = f"{image_path.stem}_vehicle001{image_path.suffix}"
        crop_path = output_path / crop_name
        try:
            _write_image_rgb(crop_path, vehicle_crop)
        except Exception as exc:
            failure_count += 1
            print(f"[vehicle-crop] 保存失败: {crop_path} ({exc})", file=sys.stderr)
            continue

        crop_count += 1
        print(f"[vehicle-crop] 已保存: {crop_path}")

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
    # 直接修改下面两个路径，然后运行本脚本即可。
    folders = ['front_view', 'p0_tone', 'p2_night', 'p3_rain', 'p4_fog', 'p5_degrade']
    # folder = r"\p5_degrade"

    for folder in folders:
        input_dir = r"C:\Users\imnew\projects\databases\llcom-reid-20260806\\" + folder
        output_dir = r"C:\Users\imnew\projects\databases\llcom-reid-20260806\vehicle-crop\\" + folder

        crop_vehicles(input_dir=input_dir, output_dir=output_dir)
