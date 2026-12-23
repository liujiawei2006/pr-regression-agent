"""作为独立 pytest 文件在目标镜像内运行，不在宿主导入仓库代码。"""

from importlib import import_module, metadata
import json
from pathlib import Path
import platform
import sys
import tomllib

from packaging.requirements import InvalidRequirement, Requirement
from packaging.specifiers import InvalidSpecifier, SpecifierSet
import pytest


def test_environment(capsys):
    """检查当前快照的必需依赖并通过独立标记返回容器内的测试环境。"""
    root = Path("/app")
    errors = []
    warnings = []
    versions = {}
    python = platform.python_version()
    project = {}
    manifest = root / "pyproject.toml"
    if manifest.is_file():
        try:
            with manifest.open("rb") as file:
                project = tomllib.load(file).get("project", {})
        except (OSError, ValueError):
            errors.append("无法读取 pyproject.toml")

    # 在容器内计算平台标记，避免把 Windows 宿主所需的包误判为 Linux 缺失。
    try:
        required = SpecifierSet(project.get("requires-python", ""))
        if python not in required:
            warnings.append(f"Python {python} 不符合声明的 {required}")
        for raw in project.get("dependencies", []):
            dependency = Requirement(raw)
            if dependency.marker and not dependency.marker.evaluate():
                continue
            name = dependency.name
            try:
                versions[name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                errors.append(f"缺少依赖 {name}")
                continue
            if not dependency.specifier.contains(versions[name], prereleases=True):
                errors.append(f"{name} {versions[name]} 不符合 {dependency.specifier}")
    except (AttributeError, TypeError, InvalidRequirement, InvalidSpecifier):
        # 不回显原始声明，直接引用的依赖地址可能带有凭证。
        errors.append("pyproject.toml 的运行依赖或 Python 版本声明无效")

    # 旧版 Django 可能没有静态依赖声明，另外实测基础模块与 SQLite 能否导入。
    if (root / "django/__init__.py").is_file():
        for name in ("asgiref", "sqlparse", "sqlite3", "django"):
            try:
                module = import_module(name)
            except ImportError:
                if f"缺少依赖 {name}" not in errors:
                    errors.append(f"无法导入 {name}")
                continue
            if name == "django" and not Path(module.__file__).resolve().is_relative_to(root):
                errors.append("django 未从 /app 加载")
            versions[name] = module.sqlite_version if name == "sqlite3" else module.__version__

    info = {
        "python": python,
        "pytest": pytest.__version__,
        "import_roots": [p for p in sys.path if p in ("/app", "/app/src", "/app/tests", "/tests")],
        "repository_tests": "/app/tests" if (root / "tests").is_dir() else None,
        "dependencies": versions,
        "warnings": warnings,
        "errors": errors,
    }
    # pytest 默认捕获成功用例的输出，只在发送这一条结构化记录时退出捕获。
    with capsys.disabled():
        print("\nPR_REGRESSION_ENV " + json.dumps(info), flush=True)
