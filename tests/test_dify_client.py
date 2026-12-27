"""Dify API 客户端测试：用 httpx.MockTransport 拦截请求，验证路径 / 鉴权头 / 请求体 / 响应解析 / 异常。"""
import json

import httpx
import pytest

from app.dify_client import DifyAPIError, DifyClient, DifyNotConfigured


def make_client(handler, api_key="app-test-key", dataset_id="ds-1") -> DifyClient:
    return DifyClient(api_key=api_key, base_url="https://dify.test/v1", dataset_id=dataset_id,
                      transport=httpx.MockTransport(handler))


def test_chat_message_request_and_parse():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={
            "answer": "年假 5 天", "conversation_id": "conv-dify-1", "message_id": "msg-1",
            "metadata": {"usage": {"total_tokens": 42}}})

    c = make_client(handler)
    res = c.chat_message("年假有几天", user="u001")
    assert seen["path"] == "/v1/chat-messages"
    assert seen["auth"] == "Bearer app-test-key"
    assert seen["body"]["query"] == "年假有几天" and seen["body"]["user"] == "u001"
    assert seen["body"]["response_mode"] == "blocking"
    assert res == {"answer": "年假 5 天", "conversation_id": "conv-dify-1", "message_id": "msg-1",
                   "total_tokens": 42, "provider": "dify"}


def test_run_workflow_parse():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/workflows/run"
        return httpx.Response(200, json={"data": {"workflow_run_id": "wr-1", "status": "succeeded",
                                                  "outputs": {"answer": "ok"}, "total_tokens": 18, "elapsed_time": 1.2}})

    res = make_client(handler).run_workflow({"query": "hi"}, user="u001")
    assert res["status"] == "succeeded" and res["outputs"] == {"answer": "ok"} and res["total_tokens"] == 18


def test_retrieve_parse():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/datasets/ds-1/retrieve"
        body = json.loads(request.content)
        assert body["query"]["query"] == "年假" and body["retrieval_model"]["top_k"] == 2
        return httpx.Response(200, json={"records": [{"segment": {"content": "满一年 5 天", "document": {"name": "hr.md"}}, "score": 0.91}]})

    res = make_client(handler).retrieve("年假", top_k=2)
    assert res == [{"doc": "hr.md", "content": "满一年 5 天", "score": 0.91}]


def test_http_error_raises_dify_api_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"code": "unauthorized", "message": "invalid api key"})

    with pytest.raises(DifyAPIError) as exc:
        make_client(handler).chat_message("hi", user="u001")
    assert exc.value.status_code == 401 and "unauthorized" in str(exc.value)


def test_network_error_wrapped():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("timeout")

    with pytest.raises(DifyAPIError) as exc:
        make_client(handler).chat_message("hi", user="u001")
    assert exc.value.status_code == 0 and "网络异常" in str(exc.value)


def test_not_configured():
    client = DifyClient(api_key="", base_url="https://dify.test/v1")
    assert client.configured is False
    with pytest.raises(DifyNotConfigured):
        client.chat_message("hi", user="u001")


def test_retrieve_requires_dataset_id():
    client = make_client(lambda r: httpx.Response(200, json={}), dataset_id="")
    with pytest.raises(DifyNotConfigured):
        client.retrieve("年假")