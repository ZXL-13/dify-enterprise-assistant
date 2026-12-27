"""大模型层：离线模板 LLM（默认，零依赖）+ DeepSeek（可选，OpenAI 兼容接口）。

工作流里的 llm 节点统一调用 `llm.generate(system, prompt, variables)`：
- OfflineLLM 从 variables 里取检索到的 chunks，直接摘录知识库原文作答（保证不编造）；
- DeepSeekLLM 调用真实模型总结，失败自动回退 OfflineLLM。
"""
from __future__ import annotations

from dataclasses import dataclass

import httpx

CONTACT = {
    "hr": "HRBP（人力资源业务伙伴）",
    "it": "IT 服务台（分机 8000）",
    "finance": "财务共享中心（分机 8200）",
    "admin": "行政前台（分机 8100）",
    "general": "综合服务台（分机 8000）",
}


@dataclass
class LLMResult:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    provider: str = "offline-template"

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def _estimate_tokens(text: str) -> int:
    # 中文约 1 字 ≈ 1 token，英文约 4 字符 ≈ 1 token，粗估即可
    cjk = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
    return max(1, cjk + (len(text) - cjk) // 4)


class OfflineLLM:
    provider = "offline-template"

    def generate(self, system: str, prompt: str, variables: dict) -> LLMResult:
        start = variables.get("start") or {}
        classify = variables.get("classify") or {}
        retrieve = variables.get("retrieve") or {}
        query = start.get("query", "")
        category = classify.get("category", "general")
        chunks = retrieve.get("chunks") or []

        if "没有检索到依据" in prompt or not chunks:
            contact = CONTACT.get(category, CONTACT["general"])
            text = (f"抱歉，公司知识库里暂时没有查到与「{query}」直接相关的制度依据。\n"
                    f"建议联系{contact}进一步确认，或者换个更具体的说法再问我一次。")
        else:
            top = chunks[0]
            parts = [f"根据《{top['doc']}》中「{top['section']}」的规定：\n{top['text']}"]
            if len(chunks) > 1 and chunks[1]["score"] >= top["score"] * 0.85:
                second = chunks[1]
                parts.append(f"另外，《{second['doc']}》「{second['section']}」提到：\n{second['text']}")
            text = "\n\n".join(parts)
        return LLMResult(text=text, prompt_tokens=_estimate_tokens(system + prompt),
                         completion_tokens=_estimate_tokens(text), provider=self.provider)


class DeepSeekLLM:
    provider = "deepseek"

    def __init__(self, api_key: str, base_url: str = "https://api.deepseek.com",
                 model: str = "deepseek-chat", timeout: float = 40.0, fallback: OfflineLLM | None = None) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.fallback = fallback or OfflineLLM()

    def generate(self, system: str, prompt: str, variables: dict) -> LLMResult:
        payload = {"model": self.model, "temperature": 0.2,
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
        try:
            resp = httpx.post(f"{self.base_url}/chat/completions", json=payload, timeout=self.timeout,
                              headers={"Authorization": f"Bearer {self.api_key}"})
            resp.raise_for_status()
            data = resp.json()
            text = data["choices"][0]["message"]["content"].strip()
            usage = data.get("usage") or {}
            return LLMResult(text=text, prompt_tokens=usage.get("prompt_tokens", 0),
                             completion_tokens=usage.get("completion_tokens", 0), provider=self.provider)
        except Exception:  # noqa: BLE001 - 任何异常回退离线模板，保证工作流能走完
            res = self.fallback.generate(system, prompt, variables)
            res.provider = "offline-fallback"
            return res


def build_llm(deepseek_api_key: str = "", base_url: str = "https://api.deepseek.com",
              model: str = "deepseek-chat"):
    if deepseek_api_key:
        return DeepSeekLLM(deepseek_api_key, base_url=base_url, model=model)
    return OfflineLLM()