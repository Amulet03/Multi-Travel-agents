"""大模型调用层：可替换提供方 + Pydantic 结构校验 + 有限重试 + 调用计量。

提供方：
- openai_compat：OpenAI 兼容接口（通义千问 / DeepSeek / OpenAI 等）
- anthropic：Anthropic Messages API
- replay：演示回放。按（任务名 + 输入哈希）查找预存结果；查不到就报“不可用”，
  绝不临时编造。回放文件是固定样本的预存结果，不代表实时模型能力。
- none：未配置，任何调用都抛 LLMUnavailable。
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Optional, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from travel_agent.config import PROJECT_ROOT, Settings, get_settings

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

REPLAY_DIR = PROJECT_ROOT / "demo_data" / "llm_replay"


class LLMUnavailable(RuntimeError):
    """没有可用的大模型（未配置密钥，或回放库里没有这条输入）。"""


class LLMOutputError(RuntimeError):
    """模型输出在有限重试后仍不符合结构要求。"""


class Usage(BaseModel):
    tokens_in: int = 0
    tokens_out: int = 0


class LLMClient(Protocol):
    name: str
    is_real: bool

    def complete(self, task: str, system: str, user: str, replay_id: str = "") -> tuple[str, Usage]: ...


class OpenAICompatClient:
    is_real = True

    def __init__(self, s: Settings):
        from openai import OpenAI
        self.model = s.llm_model or "qwen-plus"
        self.name = f"openai_compat:{self.model}"
        self._c = OpenAI(api_key=s.llm_api_key, base_url=s.llm_base_url or None, timeout=s.llm_timeout_s, max_retries=1)

    def complete(self, task: str, system: str, user: str, replay_id: str = "") -> tuple[str, Usage]:
        r = self._c.chat.completions.create(
            model=self.model, temperature=0,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format={"type": "json_object"})
        u = r.usage
        return r.choices[0].message.content or "", Usage(tokens_in=getattr(u, "prompt_tokens", 0) or 0,
                                                         tokens_out=getattr(u, "completion_tokens", 0) or 0)


class AnthropicClient:
    is_real = True

    def __init__(self, s: Settings):
        import anthropic
        self.model = s.llm_model or "claude-sonnet-5-5"
        self.name = f"anthropic:{self.model}"
        kw: dict[str, Any] = {"api_key": s.llm_api_key, "timeout": s.llm_timeout_s, "max_retries": 1}
        if s.llm_base_url:
            kw["base_url"] = s.llm_base_url
        self._c = anthropic.Anthropic(**kw)

    def complete(self, task: str, system: str, user: str, replay_id: str = "") -> tuple[str, Usage]:
        r = self._c.messages.create(model=self.model, max_tokens=8000, system=system,
                                    messages=[{"role": "user", "content": user}])
        text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
        return text, Usage(tokens_in=r.usage.input_tokens, tokens_out=r.usage.output_tokens)


def replay_key(task: str, user: str) -> str:
    return hashlib.sha256((task + "\n" + user).encode("utf-8")).hexdigest()[:20]


class ReplayClient:
    """演示回放：只返回预存结果。"""
    is_real = False
    name = "replay(演示回放，非实时模型)"

    def __init__(self, directory: Path = REPLAY_DIR):
        self.dir = directory

    def complete(self, task: str, system: str, user: str, replay_id: str = "") -> tuple[str, Usage]:
        # 优先按稳定的 replay_id（如笔记编号）查找：OCR 文本在不同机器上可能有细微差异
        f = self.dir / task / f"{replay_id or replay_key(task, user)}.json"
        if not f.exists():
            raise LLMUnavailable(
                f"当前是演示回放模式，回放库中没有这条输入（任务 {task}）。"
                "请在 .env 中配置 LLM_API_KEY 使用真实模型。")
        return json.loads(f.read_text(encoding="utf-8"))["output"], Usage()


class NoneClient:
    is_real = False
    name = "none(未配置)"

    def complete(self, task: str, system: str, user: str, replay_id: str = "") -> tuple[str, Usage]:
        raise LLMUnavailable("未配置大模型：请在 .env 中设置 LLM_PROVIDER / LLM_API_KEY。")


_client: Optional[LLMClient] = None


def get_llm() -> LLMClient:
    global _client
    if _client is None:
        s = get_settings()
        if s.llm_provider == "openai_compat":
            _client = OpenAICompatClient(s)
        elif s.llm_provider == "anthropic":
            _client = AnthropicClient(s)
        elif s.llm_provider == "replay":
            _client = ReplayClient()
        else:
            _client = NoneClient()
    return _client


def set_llm(client: Optional[LLMClient]) -> None:
    """测试或评测时替换模型客户端；传 None 则按配置重新创建。"""
    global _client
    _client = client


_JSON_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def _extract_json(text: str) -> str:
    m = _JSON_FENCE.search(text)
    if m:
        return m.group(1).strip()
    i, j = text.find("{"), text.rfind("}")
    return text[i:j + 1] if i != -1 and j > i else text.strip()


def structured_call(task: str, system: str, user: str, schema: type[T], trace_id: str = "",
                    max_retries: Optional[int] = None, client: Optional[LLMClient] = None, replay_id: str = "") -> T:
    """调用模型并用 Pydantic 校验输出；不合格时把错误反馈给模型，有限次重试。"""
    from travel_agent.storage.db import get_store

    client = client or get_llm()
    retries = get_settings().llm_max_retries if max_retries is None else max_retries
    sys_prompt = (system.rstrip() + "\n\n只输出一个 JSON 对象，必须符合下面的 JSON Schema，不要输出其他文字：\n"
                  + json.dumps(schema.model_json_schema(), ensure_ascii=False))
    prompt, last_err = user, ""
    for attempt in range(retries + 1):
        t0 = time.time()
        try:
            text, usage = client.complete(task, sys_prompt, prompt, replay_id=replay_id)
        except LLMUnavailable:
            raise
        except Exception as e:  # 网络/限流等
            get_store().log_call(trace_id, "llm", task, False, time.time() - t0, detail=f"{type(e).__name__}")
            last_err = f"调用失败：{type(e).__name__}: {e}"
            log.warning("LLM 调用失败 task=%s attempt=%d: %s", task, attempt, type(e).__name__)
            continue
        try:
            obj = schema.model_validate_json(_extract_json(text))
            get_store().log_call(trace_id, "llm", task, True, time.time() - t0, usage.tokens_in, usage.tokens_out, client.name)
            if os.getenv("LLM_RECORD_REPLAY") == "1" and client.is_real:
                save_replay(task, user, obj.model_dump_json(), source=f"真实模型输出录制：{client.name}")
            return obj
        except ValidationError as e:
            get_store().log_call(trace_id, "llm", task, False, time.time() - t0, usage.tokens_in, usage.tokens_out, "schema_invalid")
            last_err = str(e)[:1500]
            prompt = (user + "\n\n【上一次输出不符合结构要求，请只修正格式问题并重新输出完整 JSON；不要增添原文没有的信息】\n"
                      + last_err)
    raise LLMOutputError(f"任务 {task} 在 {retries + 1} 次尝试后仍未得到合格输出：{last_err[:300]}")


def save_replay(task: str, user: str, output_json: str, source: str, directory: Path = REPLAY_DIR) -> Path:
    d = directory / task
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{replay_key(task, user)}.json"
    f.write_text(json.dumps({"task": task, "source": source, "output": output_json}, ensure_ascii=False, indent=1), encoding="utf-8")
    return f
