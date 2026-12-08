#!/usr/bin/env python3
"""输入：主线模块名；输出：动态加载模块；作用：让07版本复用学长主线源码。"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def find_access_root(start: Path) -> Path:
    """输入：当前脚本路径；输出：ACCESS工程根目录；作用：兼容07版本多层目录。"""
    for parent in start.resolve().parents:
        if (parent / "access" / "model" / "model.py").exists():
            return parent
    raise FileNotFoundError("无法从当前脚本位置定位ACCESS工程根目录。")


ACCESS_ROOT = find_access_root(Path(__file__))
SOURCE_PATHS = {
    "data_loader": ACCESS_ROOT / "access" / "data" / "data_loader.py",
    "model": ACCESS_ROOT / "access" / "model" / "model.py",
    "train": ACCESS_ROOT / "access" / "training" / "train.py",
}


def load_senior_module(name: str):
    """输入：模块别名；输出：主线模块对象；作用：避免复制无关主线代码。"""
    access_package_root = ACCESS_ROOT / "access"
    if str(access_package_root) not in sys.path:
        sys.path.insert(0, str(access_package_root))
    path = SOURCE_PATHS[name]
    spec = importlib.util.spec_from_file_location(f"esmc_senior_{name}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载学长主线模块：{path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
