"""会话服务 + API 层测试。"""
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from app.chat_service import ChatService
from app.config import Settings
from app.dify_client import DifyAPIError

ROOT = Path(__file__).resolve().parents[1]


class FakeDify:
    def __init__(self, configured=True, fail=False):
        self.configured = configured
        self.fail = fail
        self.calls: list[tuple] = []

    def chat_message(self, query, user, conversation_id=""):
        self.calls.append((query, user, conversation_id))
        if self.fail:
            raise DifyAPIError(500, "boom")
        return {"answer": "【来自 Dify】年假满 1 年 5 天", "conversation_id": "dify-conv-1",
                "message_id": "m1", "total_tokens": 42, "provider": "dify"}


def make_service(tmp_path: Path, dify=None) -> ChatService:
    settings = Settings(db_path=str(tmp_path / "assistant.db"),
                        workflow_path=str(ROOT / "workflows" / "enterprise_assistant.yml"))
    return ChatService(settings=settings, dify=dify or FakeDify(configured=False))


# ---------------- 会话服务 ----------------
def test_send_creates_conversation_and_messages(tmp_path):
    svc = make_service(tmp_path)
    r = svc.send("u001", "年假有几天？")
    assert r.mode == "local-workflow" and r.intent == "hr" and "5 天" in r.reply
    assert r.conversation_id.startswith("conv_")
    assert r.tokens > 0 and r.sources and r.trace
    conv = svc.get_conversation(r.conversation_id)
    assert conv["message_count"] == 2 and conv["title"].startswith("年假")
    msgs = svc.messages(r.conversation_id)
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert msgs[1]["latency_ms"] == r.latency_ms


def test_multi_turn_same_conversation(tmp_path):
    svc = make_service(tmp_path)
    r1 = svc.send("u001", "年假有几天")
    r2 = svc.send("u001", "那病假呢", conversation_id=r1.conversation_id)
    assert r2.conversation_id == r1.conversation_id
    assert r2.intent == "hr"
    assert len(svc.history(r1.conversation_id)) == 4
    assert len(svc.list_conversations("u001")) == 1


def test_ownership_and_empty_message(tmp_path):
    svc = make_service(tmp_path)
    r = svc.send("u001", "年假有几天")
    with pytest.raises(PermissionError):
        svc.send("u002", "我想看别人的会话", conversation_id=r.conversation_id)
    with pytest.raises(ValueError):
        svc.send("u001", "   ")


def test_stats(tmp_path):
    svc = make_service(tmp_path)
    svc.send("u001", "年假有几天")
    svc.send("u001", "VPN 连不上，太差了")
    s = svc.stats()
    assert s["conversations"] == 2 and s["messages"] == 4
    assert s["intent_distribution"].get("hr") == 1 and s["intent_distribution"].get("it") == 1
    assert s["sentiment_distribution"].get("negative") == 1
    assert s["avg_latency_ms"] >= 0 and s["total_tokens"] > 0


def test_dify_mode_uses_dify(tmp_path):
    fake = FakeDify(configured=True)
    svc = make_service(tmp_path, dify=fake)
    r = svc.send("u001", "年假有几天", mode="auto")
    assert r.mode == "dify-chat" and r.provider == "dify" and r.tokens == 42
    assert "来自 Dify" in r.reply
    assert fake.calls == [("年假有几天", "u001", "")]
    assert svc.get_conversation(r.conversation_id)["external_id"] == "dify-conv-1"
    # 第二轮把 external_id 传回去，保持 Dify 侧上下文连续
    svc.send("u001", "没休完能结转吗", conversation_id=r.conversation_id, mode="auto")
    assert fake.calls[-1][2] == "dify-conv-1"


def test_dify_failure_falls_back_to_local(tmp_path):
    svc = make_service(tmp_path, dify=FakeDify(configured=True, fail=True))
    r = svc.send("u001", "年假有几天", mode="auto")
    assert r.mode == "local-workflow" and "5 天" in r.reply
    assert any(t["type"] == "fallback" for t in r.trace)


def test_mode_local_never_calls_dify(tmp_path):
    fake = FakeDify(configured=True)
    svc = make_service(tmp_path, dify=fake)
    r = svc.send("u001", "年假有几天", mode="local")
    assert r.mode == "local-workflow" and fake.calls == []


# ---------------- FastAPI ----------------
@pytest.fixture()
def client(tmp_path):
    svc = make_service(tmp_path)
    return TestClient(create_app(svc))


def test_api_healthz_and_chat_flow(client):
    h = client.get("/healthz").json()
    assert h["status"] == "ok" and h["dify_configured"] is False and h["kb"]["chunks"] == 19

    res = client.post("/api/v1/chat/send", json={"user_id": "u001", "message": "VPN 连不上怎么办"})
    assert res.status_code == 200
    data = res.json()
    assert data["intent"] == "it" and "EasyConnect" in data["reply"]
    cid = data["conversation_id"]

    convs = client.get("/api/v1/conversations", params={"user_id": "u001"}).json()["items"]
    assert len(convs) == 1 and convs[0]["id"] == cid

    msgs = client.get(f"/api/v1/conversations/{cid}/messages").json()["items"]
    assert len(msgs) == 2 and msgs[1]["role"] == "assistant"

    stats = client.get("/api/v1/stats").json()
    assert stats["messages"] == 2


def test_api_errors_and_knowledge_search(client):
    assert client.post("/api/v1/chat/send", json={"user_id": "u001", "message": " "}).status_code == 422
    assert client.get("/api/v1/conversations/conv_not_exist/messages").status_code == 404
    r = client.get("/api/v1/knowledge/search", params={"q": "报销流程", "category": "finance"}).json()
    assert r["items"][0]["doc"] == "财务报销与差旅标准" and r["items"][0]["section"] == "报销流程"