"""PP-Vehicle pipeline 本地测试入口。

常用方式：
    python testbench.py          # 运行 ACTIVE_JOB
    python testbench.py image    # 运行单张图片
    python testbench.py images   # 运行图片文件夹
    python testbench.py video    # 运行单个视频
    python testbench.py videos   # 运行视频文件夹

输入路径默认相对于项目根目录。通常只需修改下方的“常用配置”。
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Sequence


# ============================== 常用配置 ==============================

# 无参数运行 `python testbench.py` 时执行哪一项。
ACTIVE_JOB = "images"

# 在这里修改常用输入路径。
JOBS: dict[str, tuple[str, str]] = {
    "image": ("image_file", r"E:\门架摄像头视频（抓拍图+视频）\内宜数据20260709\data\images\group1\20260612\19\0b83165f55e64448bcb4c0a0cad8bd5c.jpg"),
    "images": ("image_dir", r"E:\门架摄像头视频（抓拍图+视频）\内宜数据20260709\data\images\group1\20260612\19"),
    "video": ("video_file", r"E:\门架摄像头视频（抓拍图+视频）\内宜数据20260709\WinNaviData\10.92.161.40\H264\20260708101033045_20260708101533031.avi"),
    "videos": ("video_dir", "test_videos"),
}

CONFIG = "deploy/pipeline/config/infer_cfg_ppvehicle.yml"
DEVICE = "gpu"
OUTPUT_DIR = "output"

# 需要 pipeline.py 的其他参数时放到这里，例如：
# EXTRA_ARGS = ["--run_mode=trt_fp16"]
EXTRA_ARGS: list[str] = []

# ====================================================================

PROJECT_ROOT = Path(__file__).resolve().parent
PIPELINE_SCRIPT = PROJECT_ROOT / "deploy" / "pipeline" / "pipeline.py"


def project_path(value: str) -> Path:
    """将相对路径按项目根目录解析。"""
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def build_command(
    job_name: str,
    input_override: str | None = None,
    device: str = DEVICE,
    config: str = CONFIG,
    output_dir: str = OUTPUT_DIR,
    extra_args: Sequence[str] = (),
) -> list[str]:
    """生成 pipeline.py 的命令参数。"""
    input_flag, default_input = JOBS[job_name]
    input_path = project_path(input_override or default_input)

    expected_kind = "文件夹" if input_flag.endswith("_dir") else "文件"
    if not input_path.exists():
        raise FileNotFoundError(f"输入{expected_kind}不存在: {input_path}")
    if input_flag.endswith("_dir") and not input_path.is_dir():
        raise NotADirectoryError(f"输入应为文件夹: {input_path}")
    if input_flag.endswith("_file") and not input_path.is_file():
        raise FileNotFoundError(f"输入应为文件: {input_path}")

    config_path = project_path(config)
    if not config_path.is_file():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    if not PIPELINE_SCRIPT.is_file():
        raise FileNotFoundError(f"pipeline.py 不存在: {PIPELINE_SCRIPT}")

    return [
        sys.executable,
        str(PIPELINE_SCRIPT),
        f"--config={config_path}",
        f"--{input_flag}={input_path}",
        f"--device={device}",
        f"--output_dir={project_path(output_dir)}",
        *EXTRA_ARGS,
        *extra_args,
    ]


def build_runtime_environment() -> dict[str, str]:
    """让 Windows 子进程能找到 uv 安装的 CUDA/cuDNN DLL。"""
    environment = os.environ.copy()
    if sys.platform != "win32":
        return environment

    nvidia_root = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    if not nvidia_root.is_dir():
        return environment

    dll_directories = sorted(
        {str(dll_path.parent) for dll_path in nvidia_root.rglob("*.dll")}
    )
    if dll_directories:
        current_path = environment.get("PATH", "")
        environment["PATH"] = os.pathsep.join([*dll_directories, current_path])
    return environment


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description="一键运行 PP-Vehicle 图片/视频 pipeline。"
    )
    parser.add_argument(
        "job",
        nargs="?",
        default=ACTIVE_JOB,
        choices=JOBS,
        help=f"测试项目（默认: {ACTIVE_JOB}）",
    )
    parser.add_argument(
        "input",
        nargs="?",
        help="临时覆盖 JOBS 中的输入路径",
    )
    parser.add_argument("--device", default=DEVICE, choices=("cpu", "gpu", "xpu", "npu", "gcu"))
    parser.add_argument("--config", default=CONFIG, help="pipeline YAML 配置文件")
    parser.add_argument("--output-dir", default=OUTPUT_DIR, help="结果输出目录")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只显示将要执行的命令，不运行推理",
    )
    args, pipeline_args = parser.parse_known_args()
    return args, pipeline_args


def main() -> int:
    args, extra_args = parse_args()
    if extra_args and extra_args[0] == "--":
        extra_args = extra_args[1:]

    try:
        command = build_command(
            job_name=args.job,
            input_override=args.input,
            device=args.device,
            config=args.config,
            output_dir=args.output_dir,
            extra_args=extra_args,
        )
    except (FileNotFoundError, NotADirectoryError) as exc:
        print(f"[testbench] {exc}", file=sys.stderr)
        return 2

    print("[testbench] 即将执行:")
    print(subprocess.list2cmdline(command))
    if args.dry_run:
        return 0

    completed = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        env=build_runtime_environment(),
        check=False,
    )
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
