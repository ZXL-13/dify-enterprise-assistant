"""FastAPI 接口层：把 ChatService 暴露成 REST API。

启动：uvicorn app.api:app --reload --port 8000    文档：http://localhost:8000/docs
接口：
  POST /api/v1/chat/send
  GET  /api/v1/conversations?user_id=
  GET  /api/v1/conversations/{conversation_id}/messages
  GET  /api/v1/knowledge/search?q=&category=&top_k=
  GET  /api/v1/stats
  GET  /healthz
"""
from __future__ import annotations

from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from .chat_service import ChatService


class ChatRequest(BaseModel):
    user_id: str = Field("u001", description="员工工号/用户 ID")
    message: str = Field(..., min_length=1, max_length=2000, description="员工提问")
    conversation_id: Optional[str] = Field(None, description="会话 ID；不传则自动新建会话")
    mode: str = Field("auto", description="auto / local / dify")


def create_app(service: ChatService | None = None) -> FastAPI:
    app = FastAPI(title="企业智能体助手 API", version="0.1.0",
                  description="Dify 工作流 + 本地工作流引擎双模式的企业智能体助手")
    app.state.service = service or ChatService()

    def svc() -> ChatService:
        return app.state.service

    @app.get("/healthz")
    def healthz() -> dict:
        s = svc()
        return {"status": "ok", "dify_configured": bool(getattr(s.dify, "configured", False)),
                "llm_provider": getattr(s.engine.llm, "provider", "offline-template"),
                "kb": s.engine.kb.stats()}

    @app.post("/api/v1/chat/send")
    def chat_send(req: ChatRequest) -> dict:
        s = svc()
        try:
            reply = s.send(req.user_id, req.message, conversation_id=req.conversation_id, mode=req.mode)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return reply.to_dict()

    @app.get("/api/v1/conversations")
    def conversations(user_id: Optional[str] = None) -> dict:
        return {"items": svc().list_conversations(user_id)}

    @app.get("/api/v1/conversations/{conversation_id}/messages")
    def conversation_messages(conversation_id: str) -> dict:
        s = svc()
        if not s.get_conversation(conversation_id):
            raise HTTPException(status_code=404, detail="会话不存在")
        return {"conversation_id": conversation_id, "items": s.messages(conversation_id)}

    @app.get("/api/v1/knowledge/search")
    def knowledge_search(q: str = Query(..., min_length=1), category: Optional[str] = None,
                         top_k: int = Query(3, ge=1, le=10)) -> dict:
        hits = svc().engine.kb.search(q, category=category, top_k=top_k, min_score=0.0)
        return {"query": q, "items": [{"id": h["chunk"].id, "doc": h["chunk"].doc, "section": h["chunk"].section,
                                       "category": h["chunk"].category, "score": h["score"],
                                       "text": h["chunk"].text} for h in hits]}

    @app.get("/api/v1/stats")
    def stats() -> dict:
        return svc().stats()

    return app


app = create_app()