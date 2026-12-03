"""Interactive command-line entry point for the file management assistant."""

from __future__ import annotations

import argparse
import platform
import sys
from pathlib import Path

from cmd_executor import (
    Plan,
    PlanValidationError,
    command_preview,
    execute_operation,
    risk_for,
    validate_plan,
    validate_plan_paths,
)
from llm_client import OllamaClient, OllamaError


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="基于 Ollama 的 CLI 文件管理助手")
    parser.add_argument(
        "--root",
        default=".",
        help="允许管理的工作目录，默认为当前目录",
    )
    parser.add_argument(
        "--model",
        default="qwen2.5:3b",
        help="本地 Ollama 模型名称，默认使用 qwen2.5:3b，可被 --model 覆盖",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Ollama 请求超时秒数，默认为 120",
    )
    return parser


def _show_plan(plan: Plan, root: Path) -> None:
    print("\n需求解析：")
    print(plan.summary)
    print(f"\n目标系统：{platform.system()}")
    print("操作预览（以下仅展示，不会直接交给 Shell 执行）：")
    for index, operation in enumerate(plan.operations, start=1):
        print(f"  {index}. [{risk_for(operation)}] {command_preview(operation, root)}")
    print("\n删除和覆盖属于高风险操作；请核对每条路径及影响范围。")


def _confirm_choice() -> str:
    choices = {
        "确认执行": "execute",
        "修改需求": "revise",
        "取消任务": "cancel",
    }
    while True:
        answer = input("\n请输入【确认执行 / 修改需求 / 取消任务】：").strip()
        if answer in choices:
            return choices[answer]
        print("无效选项。只有输入“确认执行”才会执行操作。")


def _run_batch(plan: Plan, root: Path) -> None:
    print("\n执行结果：")
    for index, operation in enumerate(plan.operations, start=1):
        result = execute_operation(index, operation, root)
        print(f"\n[{result.index}] 返回码：{result.return_code}")
        print(f"命令预览：{result.command}")
        if result.stdout:
            print(f"输出：\n{result.stdout}")
        if result.stderr:
            print(f"错误：{result.stderr}", file=sys.stderr)
        if result.return_code != 0:
            print("本项失败，剩余操作已停止，避免扩大影响。", file=sys.stderr)
            break


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        root = Path(args.root).expanduser().resolve(strict=True)
    except OSError as exc:
        print(f"无法访问工作目录：{exc}", file=sys.stderr)
        return 2
    if not root.is_dir():
        print(f"工作路径不是目录：{root}", file=sys.stderr)
        return 2

    client = OllamaClient(model=args.model, timeout=args.timeout)
    print(f"文件管理助手已启动。工作目录：{root}")
    print("输入 exit 或 quit 退出。")

    while True:
        try:
            request_text = input("\n请描述文件操作需求：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出；未确认的计划不会执行。")
            return 0
        if request_text.lower() in {"exit", "quit"}:
            print("已退出。")
            return 0
        if not request_text:
            print("需求不能为空，请重新输入。")
            continue

        try:
            raw_plan = client.generate_plan(request_text)
            plan = validate_plan(raw_plan)
            validate_plan_paths(plan, root)
        except OllamaError as exc:
            print(f"模型请求失败：{exc}", file=sys.stderr)
            continue
        except PlanValidationError as exc:
            print(f"计划被拒绝：{exc}", file=sys.stderr)
            continue

        if not plan.operations:
            print(f"没有可执行操作：{plan.summary}")
            continue

        _show_plan(plan, root)
        choice = _confirm_choice()
        if choice == "revise":
            continue
        if choice == "cancel":
            print("任务已取消，未执行任何操作。")
            continue

        # Revalidate after confirmation so stale or changed paths are not trusted.
        try:
            validate_plan_paths(plan, root)
        except PlanValidationError as exc:
            print(f"确认后复核失败，计划未执行：{exc}", file=sys.stderr)
            continue
        _run_batch(plan, root)


if __name__ == "__main__":
    raise SystemExit(main())
