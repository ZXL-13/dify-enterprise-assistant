"""会话服务：把会话/消息落到 SQLite，并统一封装「本地工作流引擎」和「Dify API」两种模式。

每条消息都会记录：意图标签、置信度、情感、token 消耗、响应耗时、模式、参考来源、工作流 trace。
这些字段就是界面右上角「服务台数据」和 /api/v1/stats 的数据来源。
"""
from __future__ import annotations

import json
import sqlite3
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from . import sentiment
from .config import Settings
from .dify_client import DifyAPIError, DifyClient, DifyNotConfigured
from .nlu import classify
from .workflow_engine import WorkflowEngine

_SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    title TEXT DEFAULT '新对话',
    external_id TEXT DEFAULT '',
    message_count INTEGER DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    intent TEXT DEFAULT '',
    confidence REAL DEFAULT 0,
    sentiment TEXT DEFAULT 'neutral',
    sentiment_score REAL DEFAULT 0,
    tokens INTEGER DEFAULT 0,
    latency_ms INTEGER DEFAULT 0,
    mode TEXT DEFAULT '',
    provider TEXT DEFAULT '',
    sources TEXT DEFAULT '[]',
    trace TEXT DEFAULT '[]',
    created_at TEXT NOT NULL,
    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id);
CREATE INDEX IF NOT EXISTS idx_conversations_user ON conversations(user_id);
"""


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@dataclass
class ChatReply:
    reply: str
    conversation_id: str
    intent: str = "general"
    intent_name: str = ""
    confidence: float = 0.0
    sentiment: str = "neutral"
    sentiment_score: float = 0.0
    tokens: int = 0
    latency_ms: int = 0
    mode: str = "local-workflow"  # local-workflow / dify-chat
    provider: str = "offline-template"
    sources: list[str] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class ChatService:
    def __init__(self, settings: Settings | None = None, engine: WorkflowEngine | None = None,
                 dify: Any = None, db_path: str | None = None) -> None:
        self.settings = settings or Settings.from_env()
        self.db_path = str(db_path or self.settings.db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_SCHEMA)
        self.engine = engine or WorkflowEngine(self.settings.workflow_path)
        self.dify = dify if dify is not None else DifyClient(
            api_key=self.settings.dify_api_key, base_url=self.settings.dify_base_url,
            dataset_id=self.settings.dify_dataset_id)

    # ==================== 会话 / 消息存储 ====================
    def create_conversation(self, user_id: str, title: str = "新对话") -> str:
        cid = "conv_" + uuid.uuid4().hex[:10]
        now = _now()
        self.conn.execute(
            "INSERT INTO conversations(id, user_id, title, created_at, updated_at) VALUES (?,?,?,?,?)",
            (cid, user_id, (title or "新对话")[:20], now, now))
        self.conn.commit()
        return cid

    def get_conversation(self, conversation_id: str | None) -> dict | None:
        if not conversation_id:
            return None
        row = self.conn.execute("SELECT * FROM conversations WHERE id=?", (conversation_id,)).fetchone()
        return dict(row) if row else None

    def list_conversations(self, user_id: str | None = None) -> list[dict]:
        if user_id:
            rows = self.conn.execute("SELECT * FROM conversations WHERE user_id=? ORDER BY updated_at DESC", (user_id,)).fetchall()
        else:
            rows = self.conn.execute("SELECT * FROM conversations ORDER BY updated_at DESC").fetchall()
        return [dict(r) for r in rows]

    def history(self, conversation_id: str, limit: int = 20) -> list[dict]:
        rows = self.conn.execute(
            "SELECT role, content, created_at FROM messages WHERE conversation_id=? ORDER BY id DESC LIMIT ?",
            (conversation_id, limit)).fetchall()
        return [dict(r) for r in reversed(rows)]

    def messages(self, conversation_id: str) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM messages WHERE conversation_id=? ORDER BY id", (conversation_id,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["sources"] = json.loads(d["sources"] or "[]")
            d["trace"] = json.loads(d["trace"] or "[]")
            out.append(d)
        return out

    def _add_message(self, conversation_id: str, role: str, content: str, **meta: Any) -> None:
        cols = ["conversation_id", "role", "content", "intent", "confidence", "sentiment", "sentiment_score",
                "tokens", "latency_ms", "mode", "provider", "sources", "trace", "created_at"]
        values = [conversation_id, role, content, meta.get("intent", ""), meta.get("confidence", 0.0),
                  meta.get("sentiment", "neutral"), meta.get("sentiment_score", 0.0), meta.get("tokens", 0),
                  meta.get("latency_ms", 0), meta.get("mode", ""), meta.get("provider", ""),
                  json.dumps(meta.get("sources", []), ensure_ascii=False),
                  json.dumps(meta.get("trace", []), ensure_ascii=False, default=str), _now()]
        self.conn.execute(f"INSERT INTO messages({','.join(cols)}) VALUES ({','.join('?' * len(cols))})", values)
        self.conn.execute(
            "UPDATE conversations SET message_count = message_count + 1, updated_at = ? WHERE id = ?",
            (_now(), conversation_id))
        self.conn.commit()

    def _set_external_id(self, conversation_id: str, external_id: str) -> None:
        self.conn.execute("UPDATE conversations SET external_id=? WHERE id=?", (external_id, conversation_id))
        self.conn.commit()

    # ==================== 核心：发一条消息 ====================
    def send(self, user_id: str, message: str, conversation_id: str | None = None, mode: str = "auto") -> ChatReply:
        """mode: auto（有 Dify Key 用 Dify，否则本地工作流）/ local / dify。"""
        message = (message or "").strip()
        if not message:
            raise ValueError("消息不能为空")

        conv = self.get_conversation(conversation_id)
        if conv is None:
            conversation_id = self.create_conversation(user_id, title=message[:18])
            conv = self.get_conversation(conversation_id)
        elif conv["user_id"] != user_id:
            raise PermissionError("该会话不属于当前用户")
        assert conversation_id is not None

        sent_label, sent_score = sentiment.analyze(message)
        t0 = time.perf_counter()
        trace: list[dict] = []
        sources: list[str] = []
        reply_text: str | None = None
        tokens, provider, used_mode = 0, "", "local-workflow"
        cls = classify(message)
        intent, intent_name, confidence = cls["category"], cls["category_name"], cls["confidence"]

        # ---- 1) 优先尝试 Dify（已配置且模式允许）----
        want_dify = mode in ("auto", "dify") and getattr(self.dify, "configured", False)
        if want_dify:
            try:
                resp = self.dify.chat_message(message, user_id, conversation_id=conv.get("external_id") or "")
                reply_text = resp.get("answer") or ""
                tokens = int(resp.get("total_tokens", 0) or 0)
                provider = "dify"
                used_mode = "dify-chat"
                if resp.get("conversation_id"):
                    self._set_external_id(conversation_id, resp["conversation_id"])
                trace.append({"node_id": "dify", "title": "Dify 应用（POST /chat-messages）", "type": "dify",
                              "output": {"conversation_id": resp.get("conversation_id", ""), "tokens": tokens},
                              "elapsed_ms": 0})
            except (DifyAPIError, DifyNotConfigured, Exception) as exc:  # noqa: BLE001 - 任何 Dify 异常都回退本地
                if isinstance(exc, (ValueError, TypeError, KeyError)):
                    raise
                trace.append({"node_id": "dify", "title": "Dify 调用失败 → 回退本地工作流", "type": "fallback",
                              "output": {"error": str(exc)[:160]}, "elapsed_ms": 0})

        # ---- 2) 本地工作流引擎 ----
        if reply_text is None:
            res = self.engine.run(message, user_id)
            reply_text = res.answer
            tokens, provider, used_mode = res.tokens, res.provider, "local-workflow"
            intent, intent_name, confidence = res.category, res.category_name, res.confidence
            sources = res.sources
            trace += res.trace

        latency_ms = int((time.perf_counter() - t0) * 1000)

        self._add_message(conversation_id, "user", message, intent=intent, confidence=confidence,
                          sentiment=sent_label, sentiment_score=sent_score, mode=used_mode, created_at=_now())
        self._add_message(conversation_id, "assistant", reply_text, intent=intent, confidence=confidence,
                          sentiment=sent_label, sentiment_score=sent_score, tokens=tokens, latency_ms=latency_ms,
                          mode=used_mode, provider=provider, sources=sources, trace=trace)

        return ChatReply(reply=reply_text, conversation_id=conversation_id, intent=intent,
                         intent_name=intent_name, confidence=confidence, sentiment=sent_label,
                         sentiment_score=sent_score, tokens=tokens, latency_ms=latency_ms, mode=used_mode,
                         provider=provider, sources=sources, trace=trace)

    # ==================== 服务台统计 ====================
    def stats(self) -> dict:
        total_conv = self.conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
        row = self.conn.execute(
            "SELECT COUNT(*) AS msgs, COALESCE(SUM(tokens),0) AS tokens, COALESCE(AVG(latency_ms),0) AS avg_lat, "
            "COALESCE(SUM(CASE WHEN mode='dify-chat' THEN 1 ELSE 0 END),0) AS dify_msgs FROM messages").fetchone()
        intents = {r["intent"]: r["n"] for r in self.conn.execute(
            "SELECT intent, COUNT(*) AS n FROM messages WHERE role='assistant' GROUP BY intent")}
        sentiments = {r["sentiment"]: r["n"] for r in self.conn.execute(
            "SELECT sentiment, COUNT(*) AS n FROM messages WHERE role='user' GROUP BY sentiment")}
        return {"conversations": total_conv, "messages": row["msgs"], "total_tokens": row["tokens"],
                "avg_latency_ms": round(row["avg_lat"], 1), "dify_messages": row["dify_msgs"],
                "intent_distribution": intents, "sentiment_distribution": sentiments}

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:  # noqa: BLE001
            pass
        if hasattr(self.dify, "close"):
            self.dify.close()