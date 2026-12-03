"""Ollama 客户端：把用户自然语言转成结构化、可验证的文件操作计划。

本模块重点满足三个要求：
1) 默认固定使用 qwen2.5:3b 模型；
2) 给 qwen2.5:3b 量身定制严格 JSON 提示词，避免 markdown / 解释文字导致解析失败；
3) 对 Ollama 404 / 模型不存在情况做兜底处理，自动调用 `ollama list` 打印已下载模型。

设计上仅负责与 Ollama 通信和解析模型输出，真正的安全执行仍在 cmd_executor.py 中完成，
严格按“人工确认后才执行”的规则实现。
"""

from __future__ import annotations

import json
import re
import subprocess
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"

# qwen2.5:3b 在中文文件管理场景中对 JSON 输出最稳定，故默认固定为该模型。
# 但同时保留 --model 启动参数覆盖能力，允许用户手动指定其它本地模型。
DEFAULT_MODEL_NAME = "qwen2.5:3b"

SYSTEM_PROMPT = """你是一个严格的文件管理计划生成器。你的唯一任务是把用户需求转换成安全的 JSON 对象。

必须遵循以下规则：
1. 只能输出一段纯 JSON，不要输出任何 Markdown 代码块，不要输出解释文字，不要输出说明文字，不要输出前后缀内容。
2. 输出必须是严格有效的 JSON，且必须符合以下结构：
{
  "summary": "简短总结",
  "operations": [
    {"action": "list_dir", "path": "."},
    {"action": "mkdir", "path": "reports"},
    {"action": "copy", "source": "a.txt", "destination": "backup/a.txt", "overwrite": false},
    {"action": "move", "source": "old.txt", "destination": "new.txt", "overwrite": false},
    {"action": "search", "path": ".", "pattern": "*.txt"},
    {"action": "delete", "path": "temp.txt", "recursive": false}
  ]
}
3. summary 必须是 1 到 120 个字符的非空字符串；operations 必须是数组。
4. 允许的 action 只能是：list_dir、mkdir、copy、move、search、delete。
5. 路径必须是相对于工作目录的相对路径；禁止使用绝对路径、父目录路径（..）和工作目录之外的路径。
6. 绝不能生成 shell 命令、管道符、重定向符、关机命令、格式化命令或修改系统配置等操作。
7. delete 是允许的文件操作。用户明确要求删除文件夹及其全部内容时，将 recursive 设为 true；
   用户明确要求递归删除时，不要把该请求判为超出范围。删除会被程序标为高风险并等待用户确认。
8. 覆盖文件必须由用户明确要求，否则 overwrite 必须为 false；不得自行推断覆盖。
9. 例如用户要求“递归删除 reports 文件夹及其全部内容”，应返回：
{"summary":"递归删除 reports 文件夹及其内容","operations":[{"action":"delete","path":"reports","recursive":true}]}
10. 如果需求模糊、超出支持范围、或无法安全表示，则返回：
{"summary": "需求不明确或超出支持范围", "operations": []}
11. 最多返回 20 个操作。
12. 不要声称已执行任何操作，不要输出任何额外文字。
13. 你的最终输出必须是可直接被 json.loads() 解析的字符串。
"""


class OllamaError(RuntimeError):
    """与 Ollama 通信失败或模型输出不合法时抛出。"""


class OllamaClient:
    """与 Ollama `/api/chat` 交互的客户端，返回 JSON 计划对象。"""

    def __init__(
        self,
        model: str = DEFAULT_MODEL_NAME,
        endpoint: str = OLLAMA_CHAT_URL,
        timeout: float = 120.0,
    ) -> None:
        # 默认模型固定为 qwen2.5:3b，确保项目行为一致。
        # 但在启动参数中仍允许传入 --model 覆盖默认值。
        self.model = model
        self.endpoint = endpoint
        self.timeout = timeout

    def _extract_json_text(self, content: Any) -> str:
        """从 Ollama 的返回文本中抽取出纯 JSON 内容。

        qwen2.5:3b 在某些场景下可能返回 ```json ... ``` 包裹的文本，
        这类内容不能直接被 json.loads() 使用，因此要做清洗。
        """
        if not isinstance(content, str):
            raise TypeError("message.content 不是文本")

        text = content.strip()
        if not text:
            raise ValueError("Ollama 返回空内容")

        # 去掉 Markdown 代码围栏，如 ```json ... ```
        match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL | re.IGNORECASE)
        if match:
            text = match.group(1)

        # 若模型返回前后还有多余文字，需要提取首个 { 和最后一个 } 之间的 JSON
        if text.startswith("```"):
            text = text.strip("`")
            text = text.replace("json\n", "", 1).strip()

        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and start < end:
            text = text[start : end + 1]

        return text

    def _list_local_models(self) -> str:
        """调用本地 `ollama list`，返回已下载模型列表，便于用户排查 404 问题。"""
        try:
            result = subprocess.run(
                ["ollama", "list"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except FileNotFoundError:
            return "无法调用 ollama 命令：系统 PATH 中未找到 'ollama'。"

        output = (result.stdout or "") + (result.stderr or "")
        if not output.strip():
            return "ollama list 未返回任何结果。"
        return output.strip()

    def generate_plan(self, request_text: str) -> object:
        """向 Ollama 请求 JSON 操作计划，并返回解析结果对象。"""
        payload = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": request_text},
            ],
        }

        request = Request(
            self.endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urlopen(request, timeout=self.timeout) as response:
                body = response.read().decode("utf-8")
        except HTTPError as exc:
            # Ollama 404 是典型的“模型不存在”错误，直接提示用户本地模型列表。
            detail = exc.read().decode("utf-8", errors="replace")
            if exc.code == 404:
                model_list = self._list_local_models()
                raise OllamaError(
                    f"Ollama 返回 404：模型 '{self.model}' 不存在或尚未下载。"
                    f"\n本地已下载模型：\n{model_list}\n"
                    f"请先执行： ollama pull {self.model}"
                ) from exc

            raise OllamaError(
                f"Ollama 返回 HTTP {exc.code}: {detail or exc.reason}"
            ) from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise OllamaError(f"无法连接 Ollama 服务: {exc}") from exc

        try:
            response_data = json.loads(body)
            content = response_data["message"]["content"]
            cleaned_text = self._extract_json_text(content)
            parsed = json.loads(cleaned_text)
            if not isinstance(parsed, dict):
                raise TypeError("JSON 顶层不是对象")
            return parsed
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise OllamaError(
                "Ollama 响应不是有效的 JSON 操作计划，可能是模型返回了额外说明文字或格式错误。"
                f" 详情: {exc}"
            ) from exc
