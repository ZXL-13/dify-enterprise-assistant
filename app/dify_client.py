"""Dify API 客户端：对话（chat-messages）、工作流（workflows/run）、知识库检索（datasets/{id}/retrieve）。

官方文档：https://docs.dify.ai  （Base URL 形如 https://api.dify.ai/v1 或自部署的 http(s)://host/v1）
未配置 DIFY_API_KEY 时抛 DifyNotConfigured，由上层自动回退到本地工作流引擎。
"""
from __future__ import annotations

from typing import Any

import httpx

from .config import Settings


class DifyNotConfigured(RuntimeError):
    pass


class DifyAPIError(RuntimeError):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(f"Dify API 错误 {status_code}: {message}")
        self.status_code = status_code


class DifyClient:
    def __init__(self, api_key: str | None = None, base_url: str | None = None,
                 dataset_id: str | None = None, timeout: float = 30.0,
                 transport: httpx.BaseTransport | None = None, client: httpx.Client | None = None) -> None:
        settings = Settings.from_env()
        self.api_key = api_key if api_key is not None else settings.dify_api_key
        self.base_url = (base_url or settings.dify_base_url).rstrip("/")
        self.dataset_id = dataset_id if dataset_id is not None else settings.dify_dataset_id
        self._client = client or httpx.Client(
            base_url=self.base_url, timeout=timeout, transport=transport,
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"})

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    def _post(self, path: str, payload: dict) -> dict:
        if not self.configured:
            raise DifyNotConfigured("未配置 DIFY_API_KEY，请在 .env 中填写后重试")
        try:
            resp = self._client.post(path, json=payload)
        except httpx.HTTPError as exc:
            raise DifyAPIError(0, f"网络异常：{exc}") from exc
        if resp.status_code >= 400:
            raise DifyAPIError(resp.status_code, resp.text[:300])
        try:
            return resp.json()
        except ValueError as exc:
            raise DifyAPIError(resp.status_code, "响应不是合法 JSON") from exc

    # ---------- 对话 API（Agent / Chatflow 应用） ----------
    def chat_message(self, query: str, user: str, conversation_id: str = "",
                     inputs: dict | None = None) -> dict[str, Any]:
        data = self._post("/chat-messages", {
            "inputs": inputs or {}, "query": query, "response_mode": "blocking",
            "conversation_id": conversation_id or "", "user": user,
        })
        return {
            "answer": data.get("answer", ""),
            "conversation_id": data.get("conversation_id", conversation_id),
            "message_id": data.get("message_id", ""),
            "total_tokens": (data.get("metadata") or {}).get("usage", {}).get("total_tokens", 0),
            "provider": "dify",
        }

    # ---------- 工作流 API（Workflow 应用） ----------
    def run_workflow(self, inputs: dict, user: str, workflow_id: str | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"inputs": inputs, "response_mode": "blocking", "user": user}
        if workflow_id:
            payload["workflow_id"] = workflow_id
        data = self._post("/workflows/run", payload)
        body = data.get("data") or {}
        return {
            "workflow_run_id": body.get("workflow_run_id", ""),
            "status": body.get("status", ""),
            "outputs": body.get("outputs") or {},
            "total_tokens": body.get("total_tokens", 0),
            "elapsed_time": body.get("elapsed_time", 0),
            "error": body.get("error"),
            "provider": "dify",
        }

    # ---------- 知识库检索 API ----------
    def retrieve(self, query: str, dataset_id: str | None = None, top_k: int = 3) -> list[dict]:
        ds = dataset_id or self.dataset_id
        if not ds:
            raise DifyNotConfigured("未配置 DIFY_DATASET_ID（知识库 ID）")
        data = self._post(f"/datasets/{ds}/retrieve", {
            "query": {"query": query},
            "retrieval_model": {"search_method": "semantic_search", "reranking_enable": False,
                                "top_k": top_k, "score_threshold_enabled": False},
        })
        records = data.get("records") or []
        return [{"doc": ((r.get("segment") or {}).get("document") or {}).get("name", ""),
                 "content": (r.get("segment") or {}).get("content", ""),
                 "score": r.get("score", 0.0)} for r in records]

    def close(self) -> None:
        self._client.close()