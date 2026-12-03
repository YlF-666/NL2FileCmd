"""Validation, risk analysis, command previews, and safe file operations."""

from __future__ import annotations

import os
import platform
import shlex
import shutil
from dataclasses import dataclass
from pathlib import Path


class PlanValidationError(ValueError):
    """Raised when an untrusted model plan does not match the supported schema."""


@dataclass(frozen=True)
class Operation:
    action: str
    path: str | None = None
    source: str | None = None
    destination: str | None = None
    pattern: str | None = None
    recursive: bool = False
    overwrite: bool = False


@dataclass(frozen=True)
class Plan:
    summary: str
    operations: tuple[Operation, ...]


@dataclass(frozen=True)
class ExecutionResult:
    index: int
    operation: Operation
    command: str
    risk: str
    return_code: int
    stdout: str
    stderr: str


_REQUIRED_FIELDS: dict[str, set[str]] = {
    "list_dir": {"path"},
    "mkdir": {"path"},
    "copy": {"source", "destination"},
    "move": {"source", "destination"},
    "search": {"path", "pattern"},
    "delete": {"path"},
}
_OPTIONAL_FIELDS: dict[str, set[str]] = {
    "list_dir": set(),
    "mkdir": set(),
    "copy": {"overwrite"},
    "move": {"overwrite"},
    "search": set(),
    "delete": {"recursive"},
}


def validate_plan(raw_plan: object) -> Plan:
    """Validate all model output before any command is shown or executed."""
    if not isinstance(raw_plan, dict):
        raise PlanValidationError("计划必须是 JSON 对象。")
    if set(raw_plan) != {"summary", "operations"}:
        raise PlanValidationError("计划必须且只能包含 summary 和 operations 字段。")

    summary = raw_plan["summary"]
    raw_operations = raw_plan["operations"]
    if not isinstance(summary, str) or not summary.strip() or len(summary) > 500:
        # Summary is display-only metadata. Replace a malformed model summary with
        # a neutral reminder; operation fields remain strictly validated below.
        summary = "模型未返回有效摘要，请仔细核对下方操作及路径。"
    if not isinstance(raw_operations, list) or len(raw_operations) > 20:
        raise PlanValidationError("operations 必须是最多包含 20 个操作的数组。")

    operations: list[Operation] = []
    for index, value in enumerate(raw_operations, start=1):
        if not isinstance(value, dict) or not isinstance(value.get("action"), str):
            raise PlanValidationError(f"第 {index} 项不是有效的操作对象。")

        action = value["action"]
        if action not in _REQUIRED_FIELDS:
            raise PlanValidationError(f"第 {index} 项使用了不支持的操作：{action!r}。")
        allowed = _REQUIRED_FIELDS[action] | _OPTIONAL_FIELDS[action] | {"action"}
        missing = _REQUIRED_FIELDS[action] - value.keys()
        extra = value.keys() - allowed
        if missing:
            raise PlanValidationError(
                f"第 {index} 项缺少字段：{', '.join(sorted(missing))}。"
            )
        if extra:
            raise PlanValidationError(
                f"第 {index} 项包含禁止或未知字段：{', '.join(sorted(extra))}。"
            )

        string_fields = _REQUIRED_FIELDS[action]
        for field in string_fields:
            field_value = value[field]
            if not isinstance(field_value, str) or not field_value.strip():
                raise PlanValidationError(
                    f"第 {index} 项的 {field} 必须是非空字符串。"
                )
            if "\x00" in field_value:
                raise PlanValidationError(f"第 {index} 项的 {field} 含非法字符。")

        recursive = value.get("recursive", False)
        overwrite = value.get("overwrite", False)
        if not isinstance(recursive, bool) or not isinstance(overwrite, bool):
            raise PlanValidationError(f"第 {index} 项的风险选项必须是布尔值。")
        if action != "delete" and "recursive" in value:
            raise PlanValidationError("recursive 选项只能用于 delete 操作。")
        if action not in {"copy", "move"} and "overwrite" in value:
            raise PlanValidationError("overwrite 选项只能用于 copy 或 move 操作。")

        operations.append(
            Operation(
                action=action,
                path=value.get("path"),
                source=value.get("source"),
                destination=value.get("destination"),
                pattern=value.get("pattern"),
                recursive=recursive,
                overwrite=overwrite,
            )
        )
    return Plan(summary=summary.strip(), operations=tuple(operations))


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def resolve_in_root(path_text: str, root: Path) -> Path:
    """Resolve a model-supplied path and reject anything outside the work root."""
    candidate = Path(path_text)
    if not candidate.is_absolute():
        candidate = root / candidate
    lexical_candidate = Path(os.path.abspath(candidate))
    try:
        relative_candidate = lexical_candidate.relative_to(root)
    except ValueError as exc:
        raise PlanValidationError(
            f"路径超出工作目录范围：{path_text!r}"
        ) from exc

    current = root
    for part in relative_candidate.parts:
        current = current / part
        if current.is_symlink():
            raise PlanValidationError(f"不支持通过符号链接访问路径：{path_text!r}")

    try:
        resolved = lexical_candidate.resolve()
    except OSError as exc:
        raise PlanValidationError(f"无法解析路径 {path_text!r}: {exc}") from exc
    if not _is_within(resolved, root):
        raise PlanValidationError(f"路径超出工作目录范围：{path_text!r}")
    return resolved


def risk_for(operation: Operation) -> str:
    if operation.action == "delete":
        return "高风险：删除操作"
    if operation.overwrite:
        return "高风险：覆盖已有文件"
    return "低风险"


def _powershell_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _display_path(path: Path, root: Path) -> str:
    return str(path.relative_to(root)) if path != root else "."


def command_preview(operation: Operation, root: Path) -> str:
    """Render a platform-specific command for review only; never invoke a shell."""
    windows = platform.system() == "Windows"

    def quote(path: Path) -> str:
        text = str(path)
        return _powershell_quote(text) if windows else shlex.quote(text)

    action = operation.action
    if action in {"list_dir", "mkdir", "search", "delete"}:
        assert operation.path is not None
        target = resolve_in_root(operation.path, root)
        path_arg = quote(target)
        if action == "list_dir":
            return f"Get-ChildItem -LiteralPath {path_arg}" if windows else f"ls -la -- {path_arg}"
        if action == "mkdir":
            return (
                f"New-Item -ItemType Directory -Path {path_arg}"
                if windows else f"mkdir -p -- {path_arg}"
            )
        if action == "search":
            assert operation.pattern is not None
            pattern_arg = (
                _powershell_quote(operation.pattern)
                if windows else shlex.quote(operation.pattern)
            )
            return (
                f"Get-ChildItem -LiteralPath {path_arg} -Filter {pattern_arg} -Recurse"
                if windows else f"find {path_arg} -name {pattern_arg}"
            )
        if windows:
            recurse = " -Recurse" if operation.recursive else ""
            return f"Remove-Item -LiteralPath {path_arg}{recurse}"
        recurse = " -r" if operation.recursive else ""
        return f"rm{recurse} -- {path_arg}"

    assert operation.source is not None and operation.destination is not None
    source = resolve_in_root(operation.source, root)
    destination = resolve_in_root(operation.destination, root)
    if action == "copy":
        return (
            f"Copy-Item -LiteralPath {quote(source)} -Destination {quote(destination)}"
            if windows else f"cp -- {quote(source)} {quote(destination)}"
        )
    if action == "move":
        return (
            f"Move-Item -LiteralPath {quote(source)} -Destination {quote(destination)}"
            if windows else f"mv -- {quote(source)} {quote(destination)}"
        )
    raise PlanValidationError(f"不支持的操作：{action}")


def _check_path(path: Path, root: Path, label: str) -> None:
    if not _is_within(path, root):
        raise PlanValidationError(f"{label} 超出工作目录范围：{path}")


def _destination_for(source: Path, destination: Path) -> Path:
    if destination.exists() and destination.is_dir():
        return destination / source.name
    return destination


def _execute(operation: Operation, root: Path) -> str:
    action = operation.action
    if action == "list_dir":
        assert operation.path is not None
        target = resolve_in_root(operation.path, root)
        if not target.is_dir():
            raise FileNotFoundError(f"目录不存在：{target}")
        return "\n".join(sorted(item.name for item in target.iterdir()))

    if action == "mkdir":
        assert operation.path is not None
        target = resolve_in_root(operation.path, root)
        target.mkdir(parents=True, exist_ok=True)
        return f"目录已创建或已存在：{_display_path(target, root)}"

    if action in {"copy", "move"}:
        assert operation.source is not None and operation.destination is not None
        source = resolve_in_root(operation.source, root)
        destination = resolve_in_root(operation.destination, root)
        _check_path(source, root, "源路径")
        if not source.exists():
            raise FileNotFoundError(f"源路径不存在：{source}")
        target = _destination_for(source, destination)
        _check_path(target.resolve(), root, "目标路径")
        if target.exists() and not operation.overwrite:
            raise FileExistsError(f"目标已存在；未授权覆盖：{target}")
        if target.exists() and target.is_dir():
            raise IsADirectoryError(f"不允许覆盖目录：{target}")
        if not target.parent.is_dir():
            raise FileNotFoundError(f"目标父目录不存在：{target.parent}")
        if action == "copy":
            if not source.is_file():
                raise IsADirectoryError("首版仅支持复制文件，不支持复制目录。")
            shutil.copy2(source, target)
        else:
            shutil.move(os.fspath(source), os.fspath(target))
        return f"{action} 完成：{_display_path(source, root)} -> {_display_path(target, root)}"

    if action == "search":
        assert operation.path is not None and operation.pattern is not None
        if Path(operation.pattern).is_absolute() or ".." in Path(operation.pattern).parts:
            raise PlanValidationError("搜索 pattern 不得包含绝对路径或 ..。")
        base = resolve_in_root(operation.path, root)
        if not base.is_dir():
            raise NotADirectoryError(f"搜索目录不存在：{base}")
        matches = []
        for match in base.glob(operation.pattern):
            resolved_match = match.resolve()
            _check_path(resolved_match, root, "搜索结果")
            matches.append(_display_path(resolved_match, root))
        return "\n".join(sorted(matches)) if matches else "没有匹配项。"

    if action == "delete":
        assert operation.path is not None
        target = resolve_in_root(operation.path, root)
        if target == root:
            raise PlanValidationError("禁止删除工作目录本身。")
        if not target.exists():
            raise FileNotFoundError(f"待删除路径不存在：{target}")
        if target.is_dir():
            if operation.recursive:
                shutil.rmtree(target)
            else:
                target.rmdir()
        else:
            target.unlink()
        return f"已删除：{_display_path(target, root)}"

    raise PlanValidationError(f"不支持的操作：{action}")


def execute_operation(
    index: int, operation: Operation, root: Path
) -> ExecutionResult:
    """Run one validated action and return a process-like result record."""
    command = command_preview(operation, root)
    risk = risk_for(operation)
    try:
        output = _execute(operation, root)
    except (OSError, PlanValidationError, ValueError) as exc:
        return ExecutionResult(index, operation, command, risk, 1, "", str(exc))
    return ExecutionResult(index, operation, command, risk, 0, output, "")


def validate_plan_paths(plan: Plan, root: Path) -> None:
    """Check all referenced paths before presenting a batch for confirmation."""
    for operation in plan.operations:
        if operation.action in {"list_dir", "mkdir", "search", "delete"}:
            assert operation.path is not None
            resolved = resolve_in_root(operation.path, root)
            if operation.action == "delete" and resolved == root:
                raise PlanValidationError("禁止删除工作目录本身。")
            if operation.action == "search":
                assert operation.pattern is not None
                if (
                    Path(operation.pattern).is_absolute()
                    or ".." in Path(operation.pattern).parts
                ):
                    raise PlanValidationError("搜索 pattern 不得包含绝对路径或 ..。")
        else:
            assert operation.source is not None and operation.destination is not None
            resolve_in_root(operation.source, root)
            resolve_in_root(operation.destination, root)
